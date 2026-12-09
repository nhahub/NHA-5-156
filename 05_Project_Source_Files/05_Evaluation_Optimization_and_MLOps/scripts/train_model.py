"""Reproducible training entry point for the readmission XGBoost model.

Example:
    python scripts/train_model.py --data "..\\..\\DEPI Final Project\\cleaned_diabetes_data.csv"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = 42
RECALL_TARGET = 0.60

PARAM_DISTRIBUTIONS = {
    "n_estimators": [200, 300, 400, 600],
    "learning_rate": [0.02, 0.05, 0.08],
    "max_depth": [3, 4, 5, 6],
    "min_child_weight": [1, 5, 10, 20],
    "subsample": [0.7, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [1.0, 5.0, 10.0],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def default_data_path() -> Path:
    candidates = [
        REPO_ROOT / "data" / "cleaned_diabetes_data.csv",
        REPO_ROOT.parents[1] / "DEPI Final Project" / "cleaned_diabetes_data.csv",
        REPO_ROOT.parent / "cleaned_diabetes_data.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def select_threshold(y_true: pd.Series, scores: np.ndarray, min_recall: float | None = None) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]
    if thresholds.size == 0:
        return 0.5
    if min_recall is not None:
        eligible = recall >= min_recall
        if not eligible.any():
            return float(thresholds[int(np.argmax(recall))])
        best_precision = np.max(precision[eligible])
        candidates = np.flatnonzero(eligible & (precision == best_precision))
        return float(thresholds[candidates[0]])
    f1 = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros_like(precision), where=(precision + recall) > 0,
    )
    return float(thresholds[int(np.argmax(f1))])


def evaluate(y_true: pd.Series, scores: np.ndarray, threshold: float) -> dict[str, float | int]:
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "balanced_acc": float(balanced_accuracy_score(y_true, predicted)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "brier": float(brier_score_loss(y_true, scores)),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "flagged_pct": float(predicted.mean() * 100),
    }


def _train_with_active_mlflow(
    data_path: Path,
    output_path: Path | None,
    seed: int,
    n_iter: int,
    registered_model_name: str | None,
) -> dict[str, Any]:
    data_path = data_path.resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    if n_iter < 1:
        raise ValueError("n_iter must be at least 1")

    np.random.seed(seed)
    frame = pd.read_csv(data_path)
    if "readmitted" not in frame.columns:
        raise ValueError("Dataset must contain the target column 'readmitted'.")
    if frame.isna().any().any():
        raise ValueError("Dataset contains missing values; apply the documented preprocessing first.")

    X = frame.drop(columns=["readmitted"])
    y = frame["readmitted"].astype(int)
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target 'readmitted' must contain only 0 and 1.")
    features = list(X.columns)

    # Preserve the notebook's stratified 60/20/20 split and fixed seed.
    X_train, X_hold, y_train, y_hold = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=seed,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_hold, y_hold, test_size=0.50, stratify=y_hold, random_state=seed,
    )

    class_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    base_model = XGBClassifier(
        objective="binary:logistic", eval_metric="aucpr", tree_method="hist",
        importance_type="gain", scale_pos_weight=class_weight,
        n_jobs=4, random_state=seed,
    )
    search = RandomizedSearchCV(
        base_model, PARAM_DISTRIBUTIONS, n_iter=n_iter, scoring="average_precision",
        cv=StratifiedKFold(3, shuffle=True, random_state=seed),
        n_jobs=2, random_state=seed, verbose=0, refit=True,
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_

    val_scores = model.predict_proba(X_val)[:, 1]
    threshold_f1 = select_threshold(y_val, val_scores)
    threshold_recall = select_threshold(y_val, val_scores, min_recall=RECALL_TARGET)
    test_scores = model.predict_proba(X_test)[:, 1]
    test_metrics = evaluate(y_test, test_scores, threshold_f1)

    dataset_sha256 = sha256_file(data_path)
    model_bytes = bytes(model.get_booster().save_raw(raw_format="ubj"))
    model_sha256 = hashlib.sha256(model_bytes).hexdigest()
    model_version = f"xgb-sha256:{model_sha256}"
    active_run = mlflow.active_run()
    if active_run is None:
        raise RuntimeError("Training must run inside an active MLflow run.")
    if output_path is None:
        output_path = REPO_ROOT / "models" / "versions" / model_sha256[:16] / active_run.info.run_id / "readmission_xgboost.joblib"
    output_path = output_path.resolve()
    if output_path.exists() or output_path.with_suffix(output_path.suffix + ".metadata.json").exists():
        raise FileExistsError(f"Refusing to overwrite an existing model version: {output_path}")

    script_path = Path(__file__).resolve()
    metadata = {
        "artifact_format_version": 1,
        "model_name": "readmission_xgboost",
        "model_version": model_version,
        "model_sha256": model_sha256,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": seed,
        "dataset": {
            "filename": data_path.name,
            "sha256": dataset_sha256,
            "version": f"sha256:{dataset_sha256}",
            "rows": int(len(frame)),
            "columns": int(len(frame.columns)),
            "target": "readmitted",
        },
        "training_code_sha256": sha256_file(script_path),
        "git_revision": git_revision(),
        "split": {"train": 0.60, "validation": 0.20, "test": 0.20, "stratified": True},
        "search": {
            "method": "RandomizedSearchCV",
            "n_iter": n_iter,
            "scoring": "average_precision",
            "cv_folds": 3,
            "best_cv_pr_auc": float(search.best_score_),
            "best_params": search.best_params_,
        },
        "thresholds": {"max_f1": threshold_f1, "recall60": threshold_recall},
        "test_metrics": test_metrics,
        "versions": {
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__, "joblib": joblib.__version__,
        },
        "feature_names": features,
    }
    metadata["mlflow_run_id"] = active_run.info.run_id
    artifact = {
        "model": model,
        "features": features,
        "threshold_max_f1": threshold_f1,
        "threshold_recall60": threshold_recall,
        "train_prevalence": float(y_train.mean()),
        "test_metrics": test_metrics,
        "random_state": seed,
        "model_version": model_version,
        "training_metadata": metadata,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output_path)
    metadata_path = output_path.with_suffix(output_path.suffix + ".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    mlflow.log_params({
        "random_state": seed,
        "search_method": "RandomizedSearchCV",
        "search_n_iter": n_iter,
        "cv_folds": 3,
        "scoring": "average_precision",
        "dataset_sha256": metadata["dataset"]["sha256"],
        "dataset_version": metadata["dataset"]["version"],
        "model_version": model_version,
        "dataset_rows": len(frame),
        "dataset_columns": len(frame.columns),
        "train_fraction": 0.60,
        "validation_fraction": 0.20,
        "test_fraction": 0.20,
        **{f"best_{key}": value for key, value in search.best_params_.items()},
    })
    mlflow.log_metrics({
        "best_cv_pr_auc": float(search.best_score_),
        "validation_threshold_max_f1": threshold_f1,
        "validation_threshold_recall60": threshold_recall,
        **{f"test_{key}": float(value) for key, value in test_metrics.items()},
    })
    mlflow.set_tags({
        "model_name": "readmission_xgboost",
        "model_version": model_version,
        "model_sha256": model_sha256,
        "dataset_filename": data_path.name,
        "dataset_sha256": metadata["dataset"]["sha256"],
        "dataset_version": metadata["dataset"]["version"],
        "training_code_sha256": metadata["training_code_sha256"],
        "git_revision": metadata["git_revision"] or "unavailable",
        "random_state": str(seed),
    })
    mlflow.xgboost.log_model(
        xgb_model=model,
        name="xgboost_model",
        registered_model_name=registered_model_name,
    )
    mlflow.log_artifact(str(output_path), artifact_path="candidate_joblib")
    mlflow.log_artifact(str(metadata_path), artifact_path="metadata")
    print(f"MLflow run: {active_run.info.run_id}")
    print(f"Saved model: {output_path}")
    print(f"Saved metadata: {metadata_path}")
    print(f"Dataset SHA-256: {metadata['dataset']['sha256']}")
    print(f"Best CV PR-AUC: {search.best_score_:.4f}")
    print(f"Test PR-AUC: {test_metrics['pr_auc']:.4f}")
    print(f"Validation thresholds: max-F1={threshold_f1:.4f}, recall60={threshold_recall:.4f}")
    return metadata


def train(
    data_path: Path,
    output_path: Path | None,
    seed: int = SEED,
    n_iter: int = 12,
    tracking_uri: str | None = None,
    registered_model_name: str | None = None,
) -> dict[str, Any]:
    """Train within a named MLflow experiment and log the run and model."""
    default_tracking_uri = f"sqlite:///{(REPO_ROOT / 'mlflow_tracking.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri or default_tracking_uri)
    mlflow.set_experiment("readmission-risk-xgboost")
    with mlflow.start_run(run_name="readmission-xgboost-training"):
        return _train_with_active_mlflow(
            data_path, output_path, seed, n_iter, registered_model_name,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=default_data_path(), help="Prepared CSV dataset")
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Optional output path; by default saves under models/versions/<model-hash>/<mlflow-run-id>/",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed (default: 42)")
    parser.add_argument("--n-iter", type=int, default=12, help="Randomized search candidates (default: 12)")
    parser.add_argument("--tracking-uri", default=None,
                        help="MLflow tracking URI (defaults to local ./mlflow_tracking.db SQLite store)")
    parser.add_argument("--registered-model-name", default=None,
                        help="Optional MLflow Registry name; requires a database-backed registry store")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args.data, args.output, seed=args.seed, n_iter=args.n_iter,
          tracking_uri=args.tracking_uri, registered_model_name=args.registered_model_name)











