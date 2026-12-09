"""Compare default and fixed tuned configurations on real imbalanced data."""
from __future__ import annotations
import hashlib, json, platform
from datetime import datetime, timezone
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
import xgboost
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
    balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
TRAIN_DATA = ROOT / "member3_candidate_features_after_imbalance.csv"
TEST_DATA = ROOT / "member3_candidate_features.csv"
OUT = ROOT / "reports" / "balanced_train_imbalanced_test"
SEED = 42
TARGET = "readmitted"


def evaluate(y, scores, threshold):
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(threshold),
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "brier": float(brier_score_loss(y, scores)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "flagged_pct": float(pred.mean() * 100),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def best_f1_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    if thresholds.size == 0:
        return 0.5
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) > 0)
    return float(thresholds[int(np.argmax(f1))])


def fixed_models():
    return {
      "dummy_prior": DummyClassifier(strategy="prior"),
      "logistic_regression": Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=10.0, solver="liblinear", class_weight=None,
                                    max_iter=3000, random_state=SEED))]),
      "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=1,
        max_features=0.5, max_depth=6, class_weight="balanced_subsample",
        n_jobs=-1, random_state=SEED),
      "xgboost": XGBClassifier(objective="binary:logistic", eval_metric="aucpr",
        tree_method="hist", n_estimators=800, min_child_weight=3, max_depth=3,
        learning_rate=0.01, subsample=0.65, colsample_bytree=0.6,
        reg_lambda=3.0, n_jobs=4, random_state=SEED),   
      "mlp": Pipeline([
        ("scale", StandardScaler()),
        ("clf", MLPClassifier(hidden_layer_sizes=(128, 64), batch_size=128,
          alpha=0.1, learning_rate_init=0.003, solver="adam", early_stopping=True,
          max_iter=400, random_state=SEED))]),
    }


def basic_models():
    """Reasonable default estimator settings, fixed for repeatability."""
    return {
      "logistic_regression": Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=3000, random_state=SEED))]),
      "random_forest": RandomForestClassifier(n_jobs=-1, random_state=SEED),
      "xgboost": XGBClassifier(objective="binary:logistic", eval_metric="aucpr",
        tree_method="hist", n_jobs=4, random_state=SEED),
      "mlp": Pipeline([
        ("scale", StandardScaler()),
        ("clf", MLPClassifier(solver="adam", max_iter=200, random_state=SEED))]),
    }


def main():
    if not TRAIN_DATA.is_file() or not TEST_DATA.is_file():
        raise FileNotFoundError("Both balanced training and imbalanced test CSVs must be in the API project folder")
    train_df = pd.read_csv(TRAIN_DATA)
    test_df = pd.read_csv(TEST_DATA)
    for label, frame in (("balanced training", train_df), ("imbalanced test", test_df)):
        if TARGET not in frame or frame.isna().any().any():
            raise ValueError(f"{label} CSV must include readmitted and have no missing values")
        if set(frame[TARGET].unique()) != {0, 1}:
            raise ValueError(f"{label} target must contain both 0 and 1")
    # Feature selection was performed independently in the two sources. Use only
    # shared columns, preserving training CSV order; never fill absent columns with 0.
    feature_names = [c for c in train_df.columns if c != TARGET and c in test_df.columns]
    dropped_train = [c for c in train_df.columns if c != TARGET and c not in feature_names]
    dropped_test = [c for c in test_df.columns if c != TARGET and c not in feature_names]
    if not all(pd.api.types.is_numeric_dtype(train_df[c].dtype) and
               pd.api.types.is_numeric_dtype(test_df[c].dtype) for c in feature_names):
        raise ValueError("All feature columns must be numeric")
    X_train = train_df[feature_names]
    y_train = train_df[TARGET].astype(int)
    # Fit on the complete balanced training file. Thresholds are fixed at 0.5;
    # the separate imbalanced file is never used for training or tuning.
    X_test = test_df[feature_names]
    y_test = test_df[TARGET].astype(int)
    models = fixed_models()
    basics = basic_models()
    params = {
      "dummy_prior": {"strategy": "prior"},
      "logistic_regression": {"C": 10.0, "solver": "liblinear", "class_weight": "None"},
      "random_forest": {"n_estimators": 300, "min_samples_leaf": 1,
        "max_features": 0.5, "max_depth": 6, "class_weight": "balanced_subsample"},
      "xgboost": {"n_estimators": 800, "min_child_weight": 3, "max_depth": 3,
        "learning_rate": 0.01, "subsample": 0.65, "colsample_bytree": 0.6,
        "reg_lambda": 3.0},
      "mlp": {"hidden_layer_sizes": "(128, 64)", "batch_size": 128,
        "alpha": 0.1, "learning_rate_init": 0.003},
    }
    rows = []
    tracking = f"sqlite:///{(ROOT / 'mlflow_runs.db').as_posix()}"
    mlflow.set_tracking_uri(tracking)
    mlflow.set_experiment("balanced-train-imbalanced-test")
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with mlflow.start_run(run_name="balanced-train-imbalanced-test") as parent:
        mlflow.log_params({"training_dataset": TRAIN_DATA.name,
          "training_sha256": hashlib.sha256(TRAIN_DATA.read_bytes()).hexdigest(),
          "test_dataset": TEST_DATA.name, "test_sha256": hashlib.sha256(TEST_DATA.read_bytes()).hexdigest(),
          "train_rows": len(X_train), "test_rows": len(X_test), "n_common_features": len(feature_names),
          "train_prevalence": float(y_train.mean()), "test_prevalence": float(y_test.mean()),
          "seed": SEED, "split": "fit on full balanced file; entire imbalanced file test-only",
          "search_performed": False,
          "threshold_policy": "fixed threshold 0.5; test data not used for threshold selection"})
        mlflow.log_dict({"features_used": feature_names, "dropped_from_train": dropped_train,
                         "dropped_from_test": dropped_test,
                         "train_class_counts": y_train.value_counts().to_dict(),
                         "test_class_counts": y_test.value_counts().to_dict()}, "dataset_schema.json")
        dummy = models["dummy_prior"]
        with mlflow.start_run(run_name="dummy_prior_reference", nested=True):
            dummy.fit(X_train, y_train)
            scores = dummy.predict_proba(X_test)[:, 1]
            metrics = evaluate(y_test, scores, 0.5)
            mlflow.log_params(params["dummy_prior"])
            mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
            rows.append({"model": "dummy_prior", "setting": "basic/reference",
                         **{f"test_{k}": v for k,v in metrics.items()}})

        for name in ("logistic_regression", "random_forest", "xgboost", "mlp"):
            for setting, model in (("basic", basics[name]), ("fixed_tuned", models[name])):
                with mlflow.start_run(run_name=f"{setting}__{name}", nested=True):
                    model.fit(X_train, y_train)
                    model_params = ({"configuration": "estimator defaults"} if setting == "basic"
                                    else params[name])
                    mlflow.log_params({"model_family": name, "setting": setting, **model_params})
                    trusted = []
                    if name == "random_forest": trusted.append("sklearn.tree._tree.Tree")
                    if name == "xgboost": trusted.extend(["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"])
                    if name == "mlp": trusted.append("sklearn.neural_network._stochastic_optimizers.AdamOptimizer")
                    mlflow.sklearn.log_model(model, name="model", skops_trusted_types=trusted)
                    threshold = 0.5
                    scores = model.predict_proba(X_test)[:, 1]
                    metrics = evaluate(y_test, scores, threshold)
                    mlflow.log_metric("validation_selected_max_f1_threshold", threshold)
                    mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
                    rows.append({"model": name, "setting": setting, **model_params,
                                 **{f"test_{k}": v for k,v in metrics.items()}})

        result = pd.DataFrame(rows).sort_values("test_pr_auc", ascending=False)
        csv_path = OUT / f"comparison_{stamp}.csv"
        matrix_path = OUT / f"model_matrix_{stamp}.csv"
        json_path = OUT / f"comparison_{stamp}.json"
        result.to_csv(csv_path, index=False)
        metric_cols = ["test_pr_auc", "test_roc_auc", "test_precision", "test_recall",
                       "test_f1", "test_brier", "test_flagged_pct"]
        matrix = result.pivot(index="model", columns="setting", values=metric_cols)
        matrix.columns = [f"{setting}_{metric}" for metric, setting in matrix.columns]
        matrix.to_csv(matrix_path)
        chart_rows = result[result["setting"].isin(["basic", "fixed_tuned"])]
        chart_data = chart_rows.pivot(index="model", columns="setting", values="test_pr_auc")
        chart_data = chart_data.reindex(["logistic_regression", "random_forest", "xgboost", "mlp"])
        ax = chart_data[["basic", "fixed_tuned"]].plot(kind="bar", figsize=(9, 5),
            color=["#8aa6c1", "#2364aa"], width=0.75)
        ax.axhline(float(y_test.mean()), color="#d1495b", linestyle="--",
                   label=f"No-skill baseline ({y_test.mean():.3f})")
        ax.set_title("Basic vs fixed tuned models on imbalanced test data")
        ax.set_ylabel("PR-AUC (Average Precision)")
        ax.set_xlabel("")
        ax.set_xticklabels(["Logistic Regression", "Random Forest", "XGBoost", "MLP"], rotation=15, ha="right")
        ax.legend(title="Configuration")
        ax.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        chart_path = OUT / f"pr_auc_comparison_{stamp}.png"
        plt.savefig(chart_path, dpi=160)
        plt.close()
        json_path.write_text(json.dumps({"training_dataset": str(TRAIN_DATA),
            "training_sha256": hashlib.sha256(TRAIN_DATA.read_bytes()).hexdigest(),
            "test_dataset": str(TEST_DATA), "test_sha256": hashlib.sha256(TEST_DATA.read_bytes()).hexdigest(),
            "train_prevalence": float(y_train.mean()), "test_prevalence": float(y_test.mean()),
            "features_used": feature_names, "dropped_from_train": dropped_train,
            "dropped_from_test": dropped_test, "split_seed": SEED,
            "threshold_note": "Fixed threshold 0.5; entire imbalanced CSV reserved exclusively for testing",
            "results": rows}, indent=2, default=str), encoding="utf-8")
        mlflow.log_artifact(str(csv_path), artifact_path="comparison")
        mlflow.log_artifact(str(matrix_path), artifact_path="comparison")
        mlflow.log_artifact(str(chart_path), artifact_path="comparison")
        mlflow.log_artifact(str(json_path), artifact_path="comparison")
        print("Training prevalence:", f"{y_train.mean():.2%}")
        print("Test prevalence:", f"{y_test.mean():.2%}")
        print("Parent MLflow run:", parent.info.run_id)
        print("MLflow UI database:", tracking)
        print("CSV results:", csv_path)
        print("Basic-vs-tuned matrix:", matrix_path)
        print("PR-AUC graph:", chart_path)
        print(result[["model", "setting", "test_pr_auc", "test_roc_auc", "test_precision", "test_recall", "test_f1", "test_brier"]].to_string(index=False))

if __name__ == "__main__":
    main()
