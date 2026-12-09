"""Generate aggregate drift and outcome-performance monitoring reports."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = ROOT / "monitoring" / "predictions_log.jsonl"
DEFAULT_REPORTS = ROOT / "monitoring" / "reports"
DEFAULT_MODEL = ROOT / "models" / "best_xgboost.joblib"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_prediction_log(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
            except json.JSONDecodeError:
                print(f"Warning: skipped malformed log line {line_number}.", file=sys.stderr)
    return rows


def population_stability_index(reference: np.ndarray, current: np.ndarray) -> float | None:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if reference.size == 0 or current.size == 0:
        return None

    unique_values = np.unique(reference)
    if unique_values.size <= 10:
        categories = np.union1d(unique_values, np.unique(current))
        ref_counts = np.array([(reference == value).sum() for value in categories], dtype=float)
        cur_counts = np.array([(current == value).sum() for value in categories], dtype=float)
    else:
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))
        if edges.size < 2:
            ref_counts = np.array([reference.size], dtype=float)
            cur_counts = np.array([current.size], dtype=float)
        else:
            ref_counts, _ = np.histogram(reference, bins=edges)
            cur_counts, _ = np.histogram(current, bins=edges)
            ref_counts, cur_counts = ref_counts.astype(float), cur_counts.astype(float)
            ref_counts[0] += np.sum(reference < edges[0])
            ref_counts[-1] += np.sum(reference > edges[-1])
            cur_counts[0] += np.sum(current < edges[0])
            cur_counts[-1] += np.sum(current > edges[-1])

    epsilon = 1e-6
    ref_share = np.clip(ref_counts / ref_counts.sum(), epsilon, None)
    cur_share = np.clip(cur_counts / cur_counts.sum(), epsilon, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def make_report(args: argparse.Namespace) -> tuple[dict[str, Any], bool]:
    model_path = args.model.resolve()
    reference_path = args.reference_data.resolve()
    artifact = joblib.load(model_path)
    model = artifact["model"]
    features = artifact["features"]
    metadata = artifact.get("training_metadata", {})
    model_version = artifact.get("model_version") or f"artifact-sha256:{sha256_file(model_path)}"

    reference_df = pd.read_csv(reference_path)
    missing = [feature for feature in features if feature not in reference_df.columns]
    if missing:
        raise ValueError(f"Reference data is missing model feature columns: {missing[:5]}")
    reference = reference_df[features]
    baseline_scores = model.predict_proba(reference)[:, 1]

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=args.days)
    all_rows = read_prediction_log(args.log)
    recent = []
    for row in all_rows:
        try:
            timestamp = datetime.fromisoformat(row["ts"].replace("Z", "+00:00"))
            if timestamp.tzinfo is None:
                timestamp = timestamp.replace(tzinfo=timezone.utc)
            if timestamp >= cutoff and row.get("features") and row.get("model_version") == model_version:
                recent.append(row)
        except (KeyError, TypeError, ValueError):
            continue

    alerts: list[dict[str, Any]] = []
    feature_drift: dict[str, float] = {}
    score_psi: float | None = None
    current_scores = np.array([float(row["score"]) for row in recent if "score" in row])
    if len(recent) < args.min_predictions:
        alerts.append({"severity": "warning", "metric": "prediction_volume",
                       "value": len(recent), "threshold": args.min_predictions,
                       "message": "Too few recent predictions for a stable drift check."})

    # PSI is not statistically useful on tiny samples. Keep the values absent
    # until the configured volume threshold is met, and emit only the low-volume
    # warning so operators do not mistake unstable estimates for actual drift.
    drift_ready = len(recent) >= args.min_predictions
    if current_scores.size and drift_ready:
        score_psi = population_stability_index(baseline_scores, current_scores)
        if score_psi is not None and score_psi >= args.psi_alert:
            alerts.append({"severity": "warning", "metric": "risk_score_psi",
                           "value": score_psi, "threshold": args.psi_alert,
                           "message": "Predicted-score distribution changed; review recent inputs and case mix."})
        for feature in features:
            values = [row.get("features", {}).get(feature) for row in recent]
            current = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy()
            psi = population_stability_index(reference[feature].to_numpy(), current)
            if psi is not None:
                feature_drift[feature] = psi
        for feature, psi in sorted(feature_drift.items(), key=lambda item: item[1], reverse=True):
            if psi >= args.psi_alert:
                alerts.append({"severity": "warning", "metric": "feature_psi",
                               "feature": feature, "value": psi, "threshold": args.psi_alert,
                               "message": "Feature distribution changed from the reference dataset."})

    performance: dict[str, Any] = {"status": "awaiting_outcomes", "labelled_predictions": 0}
    if args.outcomes:
        outcomes = pd.read_csv(args.outcomes)
        required = {"prediction_id", "readmitted"}
        if not required.issubset(outcomes.columns):
            raise ValueError("Outcome CSV must contain prediction_id and readmitted columns.")
        outcomes = outcomes.drop_duplicates("prediction_id", keep="last")
        outcome_cutoff = now - timedelta(days=args.outcome_days)
        records = []
        for row in all_rows:
            try:
                timestamp = datetime.fromisoformat(row["ts"].replace("Z", "+00:00"))
                if timestamp.tzinfo is None:
                    timestamp = timestamp.replace(tzinfo=timezone.utc)
                if (timestamp >= outcome_cutoff and timestamp < cutoff
                        and row.get("prediction_id") and row.get("model_version") == model_version):
                    records.append(row)
            except (KeyError, TypeError, ValueError):
                continue
        predictions = pd.DataFrame(records)
        if not predictions.empty:
            joined = predictions.merge(outcomes[["prediction_id", "readmitted"]],
                                       on="prediction_id", how="inner", validate="one_to_one")
        else:
            joined = pd.DataFrame()
        count = len(joined)
        performance["labelled_predictions"] = count
        if count >= args.min_labelled:
            y_true = pd.to_numeric(joined["readmitted"], errors="raise").astype(int).to_numpy()
            if not set(np.unique(y_true)).issubset({0, 1}):
                raise ValueError("readmitted labels must be 0 or 1.")
            scores = joined["score"].astype(float).to_numpy()
            thresholds = joined["threshold"].astype(float).to_numpy()
            flags = (scores >= thresholds).astype(int)
            pr_auc = float(average_precision_score(y_true, scores))
            recall = float(recall_score(y_true, flags, zero_division=0))
            precision = float(precision_score(y_true, flags, zero_division=0))
            f1 = float(f1_score(y_true, flags, zero_division=0))
            baseline_pr_auc = artifact.get("test_metrics", {}).get("pr_auc")
            drop = None if not baseline_pr_auc else max(0.0, (float(baseline_pr_auc) - pr_auc) / float(baseline_pr_auc))
            performance = {"status": "measured", "labelled_predictions": count,
                           "pr_auc": pr_auc, "baseline_test_pr_auc": baseline_pr_auc,
                           "pr_auc_relative_drop": drop, "precision": precision,
                           "recall": recall, "f1": f1}
            if drop is not None and drop >= args.pr_auc_drop:
                alerts.append({"severity": "critical", "metric": "pr_auc_relative_drop",
                               "value": drop, "threshold": args.pr_auc_drop,
                               "message": "Labeled performance fell below the saved test baseline; review and consider retraining."})
            if recall < args.min_recall:
                alerts.append({"severity": "critical", "metric": "recall",
                               "value": recall, "threshold": args.min_recall,
                               "message": "Observed recall is below the configured target; review threshold and model."})
        else:
            performance["status"] = "insufficient_labels"

    data_hash = sha256_file(reference_path)
    report = {
        "generated_at_utc": now.isoformat(),
        "window_days": args.days,
        "window_start_utc": cutoff.isoformat(),
        "model_version": model_version,
        "model_artifact_sha256": sha256_file(model_path),
        "mlflow_run_id": metadata.get("mlflow_run_id"),
        "training_dataset_version": metadata.get("dataset", {}).get("version"),
        "reference_dataset_version": f"sha256:{data_hash}",
        "recent_prediction_count": len(recent),
        "risk_score_psi": score_psi,
        "top_feature_drift": dict(sorted(feature_drift.items(), key=lambda item: item[1], reverse=True)[:10]),
        "performance": performance,
        "alerts": alerts,
    }
    return report, any(alert["severity"] == "critical" for alert in alerts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--reference-data", type=Path, required=True,
                        help="CSV used as a reference; its target column is ignored")
    parser.add_argument("--outcomes", type=Path,
                        help="Optional CSV with prediction_id,readmitted after outcomes mature")
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--days", type=int, default=30, help="Recent-input drift window (days)")
    parser.add_argument("--outcome-days", type=int, default=365, help="Lookback window for labeled outcomes")
    parser.add_argument("--min-predictions", type=int, default=100)
    parser.add_argument("--min-labelled", type=int, default=100)
    parser.add_argument("--psi-alert", type=float, default=0.20)
    parser.add_argument("--pr-auc-drop", type=float, default=0.15)
    parser.add_argument("--min-recall", type=float, default=0.60)
    args = parser.parse_args()
    args.model = DEFAULT_MODEL

    report, critical = make_report(args)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = args.report_dir / f"monitoring_{stamp}.json"
    markdown_path = args.report_dir / f"monitoring_{stamp}.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    lines = [
        "# Readmission Model Monitoring Report", "",
        f"- Generated: {report['generated_at_utc']}",
        f"- Model version: {report['model_version']}",
        f"- Dataset version: {report['reference_dataset_version']}",
        f"- MLflow run: {report['mlflow_run_id'] or 'not recorded'}",
        f"- Drift window: last {report['window_days']} days; {report['recent_prediction_count']} predictions",
        f"- Risk score PSI: {report['risk_score_psi'] if report['risk_score_psi'] is not None else 'not calculated'} (warning at {args.psi_alert:.2f})",
        f"- Drift status: {'insufficient data; PSI was not calculated' if report['recent_prediction_count'] < args.min_predictions else 'review alerts below'}",
        f"- Outcome check: {report['performance']['status']} ({report['performance']['labelled_predictions']} labels; minimum {args.min_labelled})",
        f"- Outcome window: predictions older than {args.days} days, up to {args.outcome_days} days old",
        "", "PSI guide: below 0.10 usually small change; 0.10–0.20 review; at/above the configured threshold warning.",
        "", "## Top feature PSI", "",
    ]
    lines.extend([f"- `{feature}`: {value:.4f}" for feature, value in report["top_feature_drift"].items()] or ["- No usable feature data in this window."])
    lines.extend(["", "## Alerts", ""])
    lines.extend([f"- **{alert['severity'].upper()}** {alert['metric']}: {alert['value']} (limit {alert['threshold']}) — {alert['message']}" for alert in report["alerts"]] or ["- None."])
    if report["performance"].get("status") == "insufficient_labels":
        lines.extend(["", "Performance was not scored because too few matured labels were matched."])
    if report["performance"].get("status") == "measured":
        lines.extend(["", "## Labeled performance", "",
                      f"- PR-AUC: {report['performance']['pr_auc']:.4f}",
                      f"- Recall: {report['performance']['recall']:.4f}",
                      f"- Precision: {report['performance']['precision']:.4f}",
                      f"- F1: {report['performance']['f1']:.4f}"])
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    print(f"Recent predictions: {report['recent_prediction_count']} (minimum {args.min_predictions})")
    print(f"Performance status: {report['performance']['status']}")
    print(f"Alerts: {len(report['alerts'])}")
    if critical:
        return 2
    return 1 if report["alerts"] else 0


if __name__ == "__main__":
    raise SystemExit(main())




