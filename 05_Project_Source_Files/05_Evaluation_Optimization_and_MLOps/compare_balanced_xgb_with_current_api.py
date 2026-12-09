"""Train balanced-data XGBoost and compare with incumbent on the same real CSV."""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import joblib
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
CURRENT = ROOT / "models" / "best_xgboost.joblib"
OUT = ROOT / "reports" / "balanced_xgb_vs_current_api"
SEED = 42

# Selected by the preceding balanced-data validation sweeps, not the test CSV.
SELECTED = {"n_estimators": 1000, "min_child_weight": 10, "max_depth": 6,
    "learning_rate": 0.01, "subsample": 0.6, "colsample_bytree": 0.6,
    "reg_lambda": 3.0}

def evaluate(y, scores, threshold):
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(threshold),
      "pr_auc": float(average_precision_score(y, scores)),
      "roc_auc": float(roc_auc_score(y, scores)),
      "precision": float(precision_score(y, pred, zero_division=0)),
      "recall": float(recall_score(y, pred, zero_division=0)),
      "f1": float(f1_score(y, pred, zero_division=0)),
      "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
      "accuracy": float(accuracy_score(y, pred)),
      "brier": float(brier_score_loss(y, scores)),
      "flagged_pct": float(pred.mean()*100), "tn": int(tn), "fp": int(fp),
      "fn": int(fn), "tp": int(tp)}

def main():
    for path in (TRAIN, TEST, CURRENT):
        if not path.is_file(): raise FileNotFoundError(path)
    train, test = pd.read_csv(TRAIN), pd.read_csv(TEST)
    if train.isna().any().any() or test.isna().any().any():
        raise ValueError("Input CSVs must not contain missing values")
    y_train, y_test = train["readmitted"].astype(int), test["readmitted"].astype(int)
    features = [c for c in train.columns if c != "readmitted" and c in test.columns]
    if set(y_train.unique()) != {0, 1} or set(y_test.unique()) != {0, 1}:
        raise ValueError("Both targets must contain both labels 0 and 1")
    new_model = XGBClassifier(objective="binary:logistic", eval_metric="aucpr",
        tree_method="hist", n_jobs=4, random_state=SEED, **SELECTED)
    new_model.fit(train[features], y_train)
    new_scores = new_model.predict_proba(test[features])[:, 1]

    current_artifact = joblib.load(CURRENT)
    current_features = current_artifact["features"]
    missing = sorted(set(current_features) - set(test.columns))
    if missing: raise ValueError(f"Current API model features missing from test CSV: {missing}")
    current_scores = current_artifact["model"].predict_proba(test[current_features])[:, 1]
    rows = []
    for name, scores, threshold, schema_size in (
        ("balanced_data_selected_xgboost", new_scores, 0.5, len(features)),
        ("current_api_model_saved_threshold", current_scores,
         float(current_artifact["threshold_max_f1"]), len(current_features)),
        ("current_api_model_threshold_0_5", current_scores, 0.5, len(current_features)),
    ):
        rows.append({"model": name, "n_features": schema_size,
                     **{f"test_{k}": v for k,v in evaluate(y_test, scores, threshold).items()}})
    result = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = OUT / f"same_test_comparison_{stamp}.csv"
    json_path = OUT / f"same_test_comparison_{stamp}.json"
    result.to_csv(csv_path, index=False)
    report = {"training_file": str(TRAIN),
      "training_sha256": hashlib.sha256(TRAIN.read_bytes()).hexdigest(),
      "test_file": str(TEST), "test_sha256": hashlib.sha256(TEST.read_bytes()).hexdigest(),
      "training_prevalence": float(y_train.mean()), "test_prevalence": float(y_test.mean()),
      "test_rows": len(test), "selected_parameters": SELECTED,
      "new_model_features": features, "current_model_features": current_features,
      "note": "Both models are scored on every row of the same imbalanced CSV. Ranking metrics are directly comparable. Threshold metrics use 0.5 for the new model; the incumbent is shown at its stored threshold and also at 0.5. Feature schemas differ.",
      "results": rows}
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    tracking = f"sqlite:///{(ROOT / 'mlflow_runs.db').as_posix()}"
    mlflow.set_tracking_uri(tracking)
    mlflow.set_experiment("balanced-train-vs-current-api-same-test")
    with mlflow.start_run(run_name="balanced-xgb-vs-current-api") as run:
        mlflow.log_params({"train_file": TRAIN.name, "train_sha256": report["training_sha256"],
          "test_file": TEST.name, "test_sha256": report["test_sha256"],
          "train_rows": len(train), "test_rows": len(test),
          "train_prevalence": float(y_train.mean()), "test_prevalence": float(y_test.mean()),
          "new_model_common_features": len(features), "current_api_features": len(current_features),
          **{f"selected_{k}": v for k,v in SELECTED.items()}})
        mlflow.log_metrics({f"new_xgb_{k}": v for k,v in rows[0].items() if k.startswith("test_")})
        mlflow.log_metrics({f"current_stored_threshold_{k.removeprefix('test_')}": v for k,v in rows[1].items() if k.startswith("test_")})
        mlflow.log_metrics({f"current_threshold_0_5_{k.removeprefix('test_')}": v for k,v in rows[2].items() if k.startswith("test_")})
        mlflow.xgboost.log_model(new_model, name="balanced_trained_xgboost")
        mlflow.log_artifact(str(csv_path), artifact_path="comparison")
        mlflow.log_artifact(str(json_path), artifact_path="comparison")
        print("Parent MLflow run:", run.info.run_id)
    print("Training prevalence:", f"{y_train.mean():.2%}")
    print("Test prevalence:", f"{y_test.mean():.2%}")
    print("Results:", csv_path)
    print(result[["model", "test_pr_auc", "test_roc_auc", "test_precision", "test_recall", "test_f1"]].to_string(index=False))

if __name__ == "__main__": main()
