"""Compare the current API model and a candidate on the same held-out records."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CURRENT = ROOT / "models" / "best_xgboost.joblib"
DEFAULT_DATA = ROOT / "member3_candidate_features.csv"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score_artifact(name: str, path: Path, data: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    artifact = joblib.load(path)
    features = artifact["features"]
    if list(data.columns) != list(features):
        raise ValueError(f"{name} model features do not match the dataset columns and order.")
    model = artifact["model"]
    scores = model.predict_proba(data)[:, 1]
    threshold = float(artifact["threshold_max_f1"])
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    metadata = artifact.get("training_metadata", {})
    return {
        "model_label": name,
        "artifact_path": str(path),
        "artifact_sha256": sha256_file(path),
        "model_version": artifact.get("model_version") or f"artifact-sha256:{sha256_file(path)}",
        "mlflow_run_id": metadata.get("mlflow_run_id"),
        "threshold": threshold,
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "accuracy": float(accuracy_score(y, predicted)),
        "brier": float(brier_score_loss(y, scores)),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, type=Path, help="Candidate joblib artifact to review")
    parser.add_argument("--current", type=Path, default=DEFAULT_CURRENT, help="Current API model artifact")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Prepared CSV used to recreate the held-out test split")
    parser.add_argument("--seed", type=int, default=42, help="Must match the training split seed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "model-comparisons")
    args = parser.parse_args()

    for path in (args.candidate, args.current, args.data):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    frame = pd.read_csv(args.data)
    if "readmitted" not in frame:
        parser.error("Dataset must contain a readmitted target column.")
    X = frame.drop(columns=["readmitted"])
    y = frame["readmitted"].astype(int)
    X_train, X_hold, y_train, y_hold = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=args.seed,
    )
    _, X_test, _, y_test = train_test_split(
        X_hold, y_hold, test_size=0.50, stratify=y_hold, random_state=args.seed,
    )
    del X_train, y_train

    results = [
        score_artifact("current_api", args.current.resolve(), X_test, y_test),
        score_artifact("candidate", args.candidate.resolve(), X_test, y_test),
    ]
    data_hash = sha256_file(args.data)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_dataset_sha256": data_hash,
        "evaluation_rows": int(len(X_test)),
        "target": "readmitted",
        "split": {"train": 0.60, "validation": 0.20, "test": 0.20, "stratified": True, "seed": args.seed},
        "note": "Both artifacts were scored on the same held-out rows. Candidate threshold values come from candidate metadata; current model thresholds come from the deployed artifact.",
        "models": results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = args.output_dir / f"comparison_{stamp}.json"
    csv_path = args.output_dir / f"comparison_{stamp}.csv"
    md_path = args.output_dir / f"comparison_{stamp}.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    pd.DataFrame(results).to_csv(csv_path, index=False)

    metric_names = ["threshold", "pr_auc", "roc_auc", "recall", "precision", "f1", "balanced_accuracy", "accuracy", "brier", "TP", "FP", "FN", "TN"]
    lines = [
        "# Model Comparison", "",
        f"- Evaluation rows: {report['evaluation_rows']}",
        f"- Evaluation dataset SHA-256: `{data_hash}`",
        f"- Split: stratified 60/20/20, seed {args.seed}",
        "- Both models were evaluated on the same held-out rows.",
        "- This report supports review; it does not automatically approve or deploy a candidate.", "",
        "| Model | Version | MLflow run | " + " | ".join(metric_names) + " |",
        "|---|---|---|" + "---:|" * len(metric_names),
    ]
    for row in results:
        values = [f"{row[key]:.4f}" if isinstance(row[key], float) else str(row[key]) for key in metric_names]
        lines.append("| " + " | ".join([row["model_label"], row["model_version"], row["mlflow_run_id"] or "not recorded", *values]) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Markdown comparison: {md_path}")
    print(f"CSV comparison: {csv_path}")
    print(f"JSON comparison: {json_path}")
    print("Review PR-AUC, recall, precision, calibration proxy (Brier), and confusion counts with the model owner before promotion.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
