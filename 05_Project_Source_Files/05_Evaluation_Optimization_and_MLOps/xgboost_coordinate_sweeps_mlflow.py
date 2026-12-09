"""Run 10-value one-variable-at-a-time XGBoost sweeps with MLflow tracking.

Training and validation use only the balanced CSV. The separate imbalanced CSV
is reserved for one final evaluation after all seven parameter sweeps.
"""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, roc_auc_score,
    precision_recall_curve, precision_score, recall_score, f1_score,
    confusion_matrix, balanced_accuracy_score, accuracy_score, brier_score_loss)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
TRAIN_FILE = ROOT / "member3_candidate_features_after_imbalance.csv"
TEST_FILE = ROOT / "member3_candidate_features.csv"
OUT = ROOT / "reports" / "xgboost_coordinate_sweeps"
SEED = 42
TARGET = "readmitted"
BASE = {"n_estimators": 800, "min_child_weight": 3, "max_depth": 3,
        "learning_rate": 0.01, "subsample": 0.65,
        "colsample_bytree": 0.6, "reg_lambda": 3.0}
# Ten meaningful candidates per parameter; grids span conservative to stronger settings.
GRIDS = {
  "n_estimators": [100, 150, 200, 300, 400, 500, 600, 700, 800, 1000],
  "min_child_weight": [1, 2, 3, 4, 5, 7, 10, 15, 20, 30],
  "max_depth": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
  "learning_rate": [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1, 0.15],
  "subsample": [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0],
  "colsample_bytree": [0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 0.95, 1.0],
  "reg_lambda": [0.0, 0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0],
}

def make_model(params):
    return XGBClassifier(objective="binary:logistic", eval_metric="aucpr",
        tree_method="hist", n_jobs=4, random_state=SEED, **params)

def ranking_metrics(y, scores):
    return {"pr_auc": float(average_precision_score(y, scores)),
            "roc_auc": float(roc_auc_score(y, scores))}

def threshold_metrics(y, scores, threshold=0.5):
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": threshold,
      "precision": float(precision_score(y, pred, zero_division=0)),
      "recall": float(recall_score(y, pred, zero_division=0)),
      "f1": float(f1_score(y, pred, zero_division=0)),
      "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
      "accuracy": float(accuracy_score(y, pred)),
      "brier": float(brier_score_loss(y, scores)),
      "flagged_pct": float(pred.mean()*100), "tn": int(tn), "fp": int(fp),
      "fn": int(fn), "tp": int(tp)}

def main():
    for p in (TRAIN_FILE, TEST_FILE):
        if not p.is_file(): raise FileNotFoundError(p)
    train_df, test_df = pd.read_csv(TRAIN_FILE), pd.read_csv(TEST_FILE)
    features = [c for c in train_df.columns if c != TARGET and c in test_df.columns]
    if TARGET not in train_df or TARGET not in test_df:
        raise ValueError("Both CSV files must contain readmitted")
    if train_df.isna().any().any() or test_df.isna().any().any():
        raise ValueError("Handle missing values before running sweeps")
    dropped_train = [c for c in train_df.columns if c != TARGET and c not in features]
    dropped_test = [c for c in test_df.columns if c != TARGET and c not in features]
    X = train_df[features]
    y = train_df[TARGET].astype(int)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_test, y_test = test_df[features], test_df[TARGET].astype(int)
    if set(y.unique()) != {0, 1} or set(y_test.unique()) != {0, 1}:
        raise ValueError("Both targets must contain labels 0 and 1")

    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tracking = f"sqlite:///{(ROOT / 'mlflow_runs.db').as_posix()}"
    mlflow.set_tracking_uri(tracking)
    mlflow.set_experiment("xgboost-one-variable-at-a-time-sweeps")
    current = dict(BASE)
    records = []
    with mlflow.start_run(run_name="seven-parameter-sweeps") as parent:
        mlflow.log_params({"train_file": TRAIN_FILE.name,
          "train_sha256": hashlib.sha256(TRAIN_FILE.read_bytes()).hexdigest(),
          "test_file": TEST_FILE.name,
          "test_sha256": hashlib.sha256(TEST_FILE.read_bytes()).hexdigest(),
          "train_rows": len(X), "fit_rows": len(X_fit), "validation_rows": len(X_val),
          "test_rows": len(X_test), "train_prevalence": float(y.mean()),
          "test_prevalence": float(y_test.mean()), "common_features": len(features),
          "parameters_swept": len(GRIDS), "values_per_parameter": 10,
          "selection_metric": "validation PR-AUC", "test_usage": "final combined config only",
          "sweep_strategy": "sequential coordinate descent; update best value after each parameter"})
        mlflow.log_dict({"features": features, "dropped_from_train": dropped_train,
                         "dropped_from_test": dropped_test, "initial_parameters": BASE,
                         "grids": GRIDS}, "sweep_plan.json")

        for parameter, candidates in GRIDS.items():
            parameter_records = []
            for index, value in enumerate(candidates, 1):
                params = dict(current)
                params[parameter] = value
                with mlflow.start_run(run_name=f"{parameter}__{index:02d}__{value}", nested=True):
                    model = make_model(params)
                    model.fit(X_fit, y_fit)
                    val_scores = model.predict_proba(X_val)[:, 1]
                    m = ranking_metrics(y_val, val_scores)
                    mlflow.log_params({"swept_parameter": parameter, "candidate_value": value,
                                       "selection_metric": "validation_pr_auc",
                                       **{f"config_{k}": v for k,v in params.items()}})
                    mlflow.log_metrics({f"validation_{k}": v for k,v in m.items()})
                    record = {"parameter": parameter, "value": value,
                              "validation_pr_auc": m["pr_auc"], "validation_roc_auc": m["roc_auc"],
                              **params}
                    parameter_records.append(record)
                    records.append(record)
                print(f"{parameter}: {index}/10 complete (val PR-AUC={m['pr_auc']:.4f})", flush=True)
            winner = max(parameter_records, key=lambda item: item["validation_pr_auc"])
            current[parameter] = winner[parameter]
            mlflow.log_metric(f"best_validation_pr_auc_after_{parameter}", winner["validation_pr_auc"])
            mlflow.log_param(f"selected_{parameter}", str(current[parameter]))

        final_model = make_model(current)
        final_model.fit(X, y)
        final_scores = final_model.predict_proba(X_test)[:, 1]
        final = {**ranking_metrics(y_test, final_scores),
                 **threshold_metrics(y_test, final_scores, 0.5)}
        with mlflow.start_run(run_name="final_selected_configuration", nested=True):
            mlflow.log_params({f"selected_{k}": v for k,v in current.items()})
            mlflow.log_metrics({f"test_{k}": v for k,v in final.items()})
            mlflow.xgboost.log_model(final_model, name="model")
        sweep_csv = OUT / f"all_sweep_validation_results_{stamp}.csv"
        selected_json = OUT / f"selected_config_final_test_{stamp}.json"
        pd.DataFrame(records).to_csv(sweep_csv, index=False)
        selected_json.write_text(json.dumps({"selected_parameters": current,
            "final_imbalanced_test_metrics": final, "train_file": str(TRAIN_FILE),
            "test_file": str(TEST_FILE), "features_used": features,
            "dropped_from_train": dropped_train, "dropped_from_test": dropped_test,
            "note": "Per-value selection used balanced-file validation PR-AUC; imbalanced test used only once on the final combined configuration."}, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(sweep_csv), artifact_path="sweeps")
        mlflow.log_artifact(str(selected_json), artifact_path="final_evaluation")
        mlflow.log_dict({"selected_parameters": current, "final_test_metrics": final}, "final_summary.json")
        print("SELECTED:", current)
        print("FINAL IMBALANCED TEST:", final)
        print("MLflow experiment: xgboost-one-variable-at-a-time-sweeps")
        print("Parent run:", parent.info.run_id)
        print("Validation sweep CSV:", sweep_csv)
        print("Final report:", selected_json)

if __name__ == "__main__": main()
