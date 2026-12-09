"""Train ten XGBoost configurations on balanced data and test on real data."""
from __future__ import annotations
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
    balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "member3_candidate_features_after_imbalance.csv"
TEST = ROOT / "member3_candidate_features.csv"
OUT = ROOT / "reports" / "xgboost_10_settings_balanced_train_real_test"
SEED = 42
TARGET = "readmitted"

# Ten deliberately varied settings; no search or test-driven selection.
SETTINGS = [
    {"n_estimators": 200, "learning_rate": .05, "max_depth": 2, "min_child_weight": 5, "subsample": .8, "colsample_bytree": .8, "reg_lambda": 1.0},
    {"n_estimators": 300, "learning_rate": .05, "max_depth": 3, "min_child_weight": 3, "subsample": .8, "colsample_bytree": .8, "reg_lambda": 1.0},
    {"n_estimators": 400, "learning_rate": .03, "max_depth": 3, "min_child_weight": 5, "subsample": .8, "colsample_bytree": .8, "reg_lambda": 3.0},
    {"n_estimators": 600, "learning_rate": .02, "max_depth": 3, "min_child_weight": 5, "subsample": .8, "colsample_bytree": .8, "reg_lambda": 5.0},
    {"n_estimators": 800, "learning_rate": .01, "max_depth": 3, "min_child_weight": 3, "subsample": .65, "colsample_bytree": .6, "reg_lambda": 3.0},
    {"n_estimators": 400, "learning_rate": .05, "max_depth": 4, "min_child_weight": 5, "subsample": .75, "colsample_bytree": .7, "reg_lambda": 5.0},
    {"n_estimators": 600, "learning_rate": .03, "max_depth": 4, "min_child_weight": 10, "subsample": .8, "colsample_bytree": .8, "reg_lambda": 10.0},
    {"n_estimators": 300, "learning_rate": .08, "max_depth": 5, "min_child_weight": 10, "subsample": .8, "colsample_bytree": .8, "reg_lambda": 5.0},
    {"n_estimators": 800, "learning_rate": .02, "max_depth": 2, "min_child_weight": 10, "subsample": .9, "colsample_bytree": .9, "reg_lambda": 10.0},
    {"n_estimators": 600, "learning_rate": .05, "max_depth": 5, "min_child_weight": 3, "subsample": .7, "colsample_bytree": .7, "reg_lambda": 1.0},
]

def metrics(y, scores):
    pred = (scores >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": .5, "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)), "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)), "accuracy": float(accuracy_score(y, pred)),
        "brier": float(brier_score_loss(y, scores)), "flagged_pct": float(pred.mean()*100),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

def main():
    if not TRAIN.is_file() or not TEST.is_file():
        raise FileNotFoundError("Expected both balanced training and real test CSVs in this project folder")
    train, test = pd.read_csv(TRAIN), pd.read_csv(TEST)
    for label, df in (("training", train), ("test", test)):
        if TARGET not in df or df.isna().any().any():
            raise ValueError(f"{label} CSV requires readmitted and no missing values")
    features = [c for c in train.columns if c != TARGET and c in test.columns]
    dropped_train = [c for c in train.columns if c != TARGET and c not in features]
    dropped_test = [c for c in test.columns if c != TARGET and c not in features]
    X_train, y_train = train[features], train[TARGET].astype(int)
    X_test, y_test = test[features], test[TARGET].astype(int)
    if not all(pd.api.types.is_numeric_dtype(X_train[c]) and pd.api.types.is_numeric_dtype(X_test[c]) for c in features):
        raise ValueError("All common features must be numeric")

    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tracking = f"sqlite:///{(ROOT / 'mlflow_runs.db').as_posix()}"
    mlflow.set_tracking_uri(tracking)
    mlflow.set_experiment("xgboost-10-settings-balanced-train-real-test")
    rows = []
    with mlflow.start_run(run_name="ten-xgboost-configurations") as parent:
        mlflow.log_params({"training_file": TRAIN.name, "training_sha256": hashlib.sha256(TRAIN.read_bytes()).hexdigest(),
            "test_file": TEST.name, "test_sha256": hashlib.sha256(TEST.read_bytes()).hexdigest(),
            "train_rows": len(train), "test_rows": len(test), "train_prevalence": float(y_train.mean()),
            "test_prevalence": float(y_test.mean()), "features_used": len(features),
            "threshold": .5, "threshold_policy": "fixed; test data is test-only", "settings_count": len(SETTINGS)})
        mlflow.log_dict({"features_used": features, "dropped_from_balanced_training": dropped_train,
            "dropped_from_real_test": dropped_test}, "feature_schema.json")
        for i, params in enumerate(SETTINGS, start=1):
            model = XGBClassifier(objective="binary:logistic", eval_metric="aucpr", tree_method="hist",
                n_jobs=4, random_state=SEED, **params)
            with mlflow.start_run(run_name=f"xgb_setting_{i:02d}", nested=True):
                model.fit(X_train, y_train)
                result = metrics(y_test, model.predict_proba(X_test)[:, 1])
                mlflow.log_params({**{k: str(v) for k,v in params.items()}, "setting_number": i,
                                   "training_source": "balanced full CSV", "test_source": "real imbalanced full CSV"})
                mlflow.log_metrics({f"test_{k}": v for k,v in result.items()})
                mlflow.xgboost.log_model(model, name="model")
                rows.append({"setting": i, **params, **{f"test_{k}":v for k,v in result.items()}})
                print(f"Completed setting {i}/10: PR-AUC={result['pr_auc']:.4f}, ROC-AUC={result['roc_auc']:.4f}", flush=True)
        table = pd.DataFrame(rows).sort_values("test_pr_auc", ascending=False)
        csv_path = OUT / f"xgboost_10_settings_{stamp}.csv"
        table.to_csv(csv_path, index=False)
        mlflow.log_artifact(str(csv_path), artifact_path="comparison")
        mlflow.log_dict({"ranked_by": "test_pr_auc", "caution": "All settings were run once on this held-out test file; use results as comparison, not further tuning guidance.", "results": rows}, "comparison.json")
        print("Parent MLflow run:", parent.info.run_id)
        print("Results CSV:", csv_path)
        print(table[["setting", "test_pr_auc", "test_roc_auc", "test_precision", "test_recall", "test_f1"]].to_string(index=False))

if __name__ == "__main__":
    main()
