"""Compare and tune five binary classifiers, tracking every candidate in MLflow.

Example (run from the project folder):
  python train_five_models_mlflow.py --data "D:\\5-Learning\\Courses\\DEPI\\Final Project\\member3_candidate_features_after_imbalance.csv"

The input CSV must contain numeric features and a binary ``readmitted`` column.
The final test split is held out from tuning. Search uses stratified CV within
the training split; thresholds and report metrics use validation/test splits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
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
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42
TARGET = "readmitted"


def score_metrics(y: pd.Series, scores: np.ndarray, threshold: float) -> dict[str, float | int]:
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "brier": float(brier_score_loss(y, scores)),
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "flagged_pct": float(pred.mean() * 100),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def choose_f1_threshold(y: pd.Series, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, scores)
    if thresholds.size == 0:
        return 0.5
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) > 0)
    return float(thresholds[int(np.argmax(f1))])


def make_searches(seed: int) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    """Each parameter list provides five or more alternatives per model family."""
    return {
        "logistic_regression": (
            Pipeline([("scale", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=3000, random_state=seed))]),
            {"clf__C": [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
             "clf__solver": ["lbfgs", "liblinear"],
             "clf__class_weight": [None, "balanced"]}),
        "random_forest": (
            RandomForestClassifier(n_jobs=-1, random_state=seed),
            {"n_estimators": [200, 300, 400, 600, 800],
             "max_depth": [None, 6, 10, 14, 20],
             "min_samples_leaf": [1, 2, 5, 10, 20],
             "max_features": ["sqrt", 0.5, 0.75, 1.0],
             "class_weight": [None, "balanced", "balanced_subsample"]}),
        "xgboost": (
            XGBClassifier(objective="binary:logistic", eval_metric="aucpr",
                          tree_method="hist", n_jobs=4, random_state=seed),
            {"n_estimators": [150, 250, 400, 600, 800],
             "learning_rate": [0.01, 0.02, 0.05, 0.08, 0.1],
             "max_depth": [2, 3, 4, 5, 6],
             "min_child_weight": [1, 3, 5, 10, 20],
             "subsample": [0.65, 0.75, 0.85, 0.95, 1.0],
             "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
             "reg_lambda": [0.5, 1.0, 3.0, 5.0, 10.0]}),
        "mlp": (
            Pipeline([("scale", StandardScaler()),
                      ("clf", MLPClassifier(solver="adam", early_stopping=True,
                                            max_iter=400, random_state=seed))]),
            {"clf__hidden_layer_sizes": [(32,), (64,), (128,), (64, 32), (128, 64)],
             "clf__alpha": [0.0001, 0.001, 0.01, 0.1, 1.0],
             "clf__learning_rate_init": [0.0001, 0.0003, 0.001, 0.003, 0.01],
             "clf__batch_size": [64, 128, 256, 512]}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="CSV with numeric features and readmitted target")
    parser.add_argument("--tracking-uri", default=None,
                        help="MLflow tracking URI; default is a local SQLite DB beside this script")
    parser.add_argument("--experiment", default="readmission-five-model-comparison")
    parser.add_argument("--n-iter", type=int, default=20,
                        help="Randomized configurations per tuned model; at least five recommended")
    parser.add_argument("--cv", type=int, default=3, help="Stratified CV folds")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--validation-size", type=float, default=0.20,
                        help="Fraction of the complete dataset held out for validation")
    args = parser.parse_args()
    if args.n_iter < 5:
        parser.error("--n-iter must be at least 5")
    if args.cv < 2:
        parser.error("--cv must be at least 2")
    if not args.data.is_file():
        parser.error(f"CSV not found: {args.data}")
    if not 0 < args.test_size < 1 or not 0 < args.validation_size < 1 or args.test_size + args.validation_size >= 1:
        parser.error("test-size and validation-size must be positive and sum to less than 1")

    frame = pd.read_csv(args.data)
    if TARGET not in frame:
        parser.error(f"CSV must contain target column {TARGET!r}")
    if frame.empty or frame.isna().any().any():
        parser.error("CSV must have rows and no missing values; handle missing values before training")
    y = frame[TARGET]
    if not set(pd.unique(y)).issubset({0, 1}) or y.nunique() != 2:
        parser.error("readmitted must contain both binary labels 0 and 1")
    X = frame.drop(columns=[TARGET])
    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        parser.error(f"All model features must be numeric; non-numeric columns: {non_numeric}")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        parser.error("Features contain infinite or non-finite values")
    features = list(X.columns)

    # Train/validation/test are stratified. Search and CV see only the training split;
    # validation selects the operating threshold, and test is used once for final metrics.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed)
    val_fraction_of_dev = args.validation_size / (1 - args.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=val_fraction_of_dev, stratify=y_dev, random_state=args.seed)

    tracking_uri = args.tracking_uri or f"sqlite:///{(Path(__file__).resolve().parent / 'mlflow_runs.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(args.experiment)
    cv = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=args.seed)
    rows: list[dict[str, Any]] = []

    with mlflow.start_run(run_name="dataset-and-split") as parent:
        mlflow.log_params({
            "dataset_path": str(args.data.resolve()), "dataset_rows": len(frame),
            "dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
            "n_features": len(features), "feature_names_json": json.dumps(features),
            "train_rows": len(X_train), "validation_rows": len(X_val), "test_rows": len(X_test),
            "train_prevalence": float(y_train.mean()), "validation_prevalence": float(y_val.mean()),
            "test_prevalence": float(y_test.mean()), "seed": args.seed,
            "python_version": platform.python_version(), "sklearn_version": sklearn.__version__,
            "xgboost_version": xgboost.__version__, "split_strategy": "stratified row-level",
        })
        mlflow.log_dict({"features_in_csv_order": features}, "feature_schema.json")
        mlflow.set_tag("note", "No resampling: input dataset is used as supplied; all metrics use its natural row split")

        # Baseline is logged as a fifth model family; its random search is not useful.
        dummy = DummyClassifier(strategy="prior")
        with mlflow.start_run(run_name="dummy_baseline", nested=True):
            dummy.fit(X_train, y_train)
            val_score = dummy.predict_proba(X_val)[:, 1]
            test_score = dummy.predict_proba(X_test)[:, 1]
            threshold = choose_f1_threshold(y_val, val_score)
            val_metrics = score_metrics(y_val, val_score, threshold)
            test_metrics = score_metrics(y_test, test_score, threshold)
            mlflow.log_params({"strategy": "prior", "threshold_selected_on": "validation"})
            mlflow.log_metrics({f"validation_{k}": v for k, v in val_metrics.items()})
            mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
            mlflow.sklearn.log_model(dummy, name="model")
            rows.append({"model": "dummy_baseline", "best_cv_pr_auc": None,
                         **{f"validation_{k}": v for k, v in val_metrics.items()},
                         **{f"test_{k}": v for k, v in test_metrics.items()}})

        for model_name, (estimator, distributions) in make_searches(args.seed).items():
            search = RandomizedSearchCV(
                estimator=estimator, param_distributions=distributions,
                n_iter=args.n_iter, scoring="average_precision", cv=cv,
                random_state=args.seed, n_jobs=-1, refit=True, verbose=1,
                return_train_score=False,
            )
            with mlflow.start_run(run_name=f"{model_name}-random-search", nested=True):
                search.fit(X_train, y_train)
                best = search.best_estimator_
                val_score = best.predict_proba(X_val)[:, 1]
                test_score = best.predict_proba(X_test)[:, 1]
                threshold = choose_f1_threshold(y_val, val_score)
                val_metrics = score_metrics(y_val, val_score, threshold)
                test_metrics = score_metrics(y_test, test_score, threshold)
                mlflow.log_params({
                    "model_family": model_name, "search": "RandomizedSearchCV",
                    "n_iter": args.n_iter, "cv_folds": args.cv,
                    "scoring": "average_precision", "threshold_selected_on": "validation",
                    **{f"best_{k.replace(' ', '_')}": str(v) for k, v in search.best_params_.items()},
                })
                mlflow.log_metric("best_cv_pr_auc", float(search.best_score_))
                mlflow.log_metrics({f"validation_{k}": v for k, v in val_metrics.items()})
                mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
                cv_frame = pd.DataFrame(search.cv_results_).astype(object)
                cv_frame = cv_frame.where(pd.notna(cv_frame), None)
                mlflow.log_dict({"best_params": search.best_params_,
                                 "cv_results": cv_frame.to_dict(orient="records")},
                                "search_results.json")
                # Newer MLflow versions validate skops serialization and require
                # explicit trust for sklearn's internal decision-tree storage.
                # This is safe here because the estimator was created in this run.
                trusted_types = ["sklearn.tree._tree.Tree"]
                if model_name == "xgboost":
                    trusted_types.extend([
                        "xgboost.core.Booster",
                        "xgboost.sklearn.XGBClassifier",
                    ])
                if model_name == "mlp":
                    trusted_types.append(
                        "sklearn.neural_network._stochastic_optimizers.AdamOptimizer"
                    )
                mlflow.sklearn.log_model(
                    best, name="model", skops_trusted_types=trusted_types,
                )
                rows.append({"model": model_name, "best_cv_pr_auc": float(search.best_score_),
                             "best_params": json.dumps(search.best_params_, default=str),
                             **{f"validation_{k}": v for k, v in val_metrics.items()},
                             **{f"test_{k}": v for k, v in test_metrics.items()}})

        summary = pd.DataFrame(rows).sort_values("test_pr_auc", ascending=False)
        mlflow.log_text(summary.to_csv(index=False), "model_comparison.csv")
        mlflow.log_dict({"selection_metric": "test_pr_auc (reporting only; do not tune on test)",
                         "models": rows}, "model_comparison.json")
        print(f"MLflow experiment: {args.experiment}")
        print(f"Parent run ID: {parent.info.run_id}")
        print(f"Tracking URI: {tracking_uri}")
        print("Model summary (final test is reporting only):")
        print(summary[["model", "best_cv_pr_auc", "validation_pr_auc", "test_pr_auc",
                       "test_roc_auc", "test_f1", "test_precision", "test_recall"]].to_string(index=False))


if __name__ == "__main__":
    main()

