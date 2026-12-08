"""Loads the saved model and turns patient inputs into a model score."""
import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
_configured_model_path = os.environ.get("READMISSION_MODEL_PATH")
if _configured_model_path:
    MODEL_PATH = Path(_configured_model_path).expanduser().resolve()
else:
    MODEL_PATH = (ROOT / "models" / "readmission_xgboost.joblib").resolve()
if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Model artifact not found: {MODEL_PATH}. Set READMISSION_MODEL_PATH to a compatible "
        "readmission_xgboost.joblib artifact."
    )
LOG_PATH = ROOT / "monitoring" / "predictions_log.jsonl"

_artifact = joblib.load(MODEL_PATH)
_metadata = _artifact.get("training_metadata", {})
MODEL_ARTIFACT_SHA256 = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
MODEL_VERSION = _artifact.get("model_version") or f"artifact-sha256:{MODEL_ARTIFACT_SHA256}"
DATASET_VERSION = _metadata.get("dataset", {}).get("version")
MLFLOW_RUN_ID = _metadata.get("mlflow_run_id")
TRAINING_CODE_SHA256 = _metadata.get("training_code_sha256")
GIT_REVISION = _metadata.get("git_revision")
MODEL = _artifact["model"]
FEATURES: list[str] = _artifact["features"]  # Exact feature order stored with the artifact.
EXPECTED_FEATURES = {
    "number_diagnoses", "discharge_disposition_id_2", "discharge_disposition_id_1",
    "number_inpatient", "time_in_hospital", "any_prior_inpatient", "service_utilization",
    "age", "medications_per_hospital_day", "num_medications", "number_emergency",
    "number_outpatient", "diabetesMed", "any_prior_emergency", "discharge_disposition_id_28",
    "insulin", "diag_1_Respiratory", "numchange", "num_lab_procedures",
    "discharge_disposition_id_10", "any_prior_outpatient", "diag_1_Injury",
    "diag_1_Circulatory", "change", "repaglinide", "num_procedures",
}
if set(FEATURES) != EXPECTED_FEATURES or len(FEATURES) != len(EXPECTED_FEATURES):
    raise ValueError(
        "The selected model artifact does not match this API's 26-feature schema. "
        "Set READMISSION_MODEL_PATH to the supplied compatible artifact."
    )
THRESHOLDS = {
    "recall60": float(_artifact["threshold_recall60"]),
    "max_f1": float(_artifact["threshold_max_f1"]),
}
TEST_METRICS = _artifact["test_metrics"]
TRAIN_PREVALENCE = float(_artifact["train_prevalence"])

# --- categorical API fields and their model indicator columns --------------------------
ONE_HOT = {
    "primary_diagnosis": ("diag_1_", ["Circulatory", "Diabetes", "Digestive", "Genitourinary",
                                      "Injury", "Musculoskeletal", "Neoplasms", "Other",
                                      "Respiratory"]),
    "discharge_disposition_id": ("discharge_disposition_id_", [1, 2, 7, 10, 18, 27, 28]),
}

MEDICATIONS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
    "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "troglitazone", "tolazamide", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone",
]
MODEL_MEDICATIONS = [name for name in MEDICATIONS if name in FEATURES]

# Used when a GUI field is left empty (training-data median / most common value).
DEFAULTS = {
    "num_lab_procedures": 44, "num_procedures": 1, "num_medications": 14,
    "number_outpatient": 0, "number_emergency": 0, "number_diagnoses": 8, "numchange": 0,
    "change": 0, "diabetes_med": 1,
    "primary_diagnosis": "Circulatory", "discharge_disposition_id": 1,
}

# Fixed score bands (approximate observed readmission rate in the data: <0.40 ~4%,
# 0.40-0.60 ~8-12%, >0.60 ~16-28%). Scores are NOT probabilities.
def risk_band(score: float) -> str:
    if score < 0.40:
        return "Low"
    if score < 0.60:
        return "Medium"
    return "High"


def build_row(p: dict) -> pd.DataFrame:
    """p = validated patient fields (see schemas). Returns a 1-row DataFrame, model order."""
    row = dict.fromkeys(FEATURES, 0)

    for col in ["age", "time_in_hospital", "num_lab_procedures", "num_procedures",
                "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
                "number_diagnoses", "numchange", "change"]:
        if col in row:
            row[col] = p[col]
    if "diabetesMed" in row:
        row["diabetesMed"] = p["diabetes_med"]

    # Derived features used by the supplied 26-feature artifact.
    derived = {
        "service_utilization": p["number_outpatient"] + p["number_emergency"] + p["number_inpatient"],
        "any_prior_inpatient": int(p["number_inpatient"] > 0),
        "any_prior_emergency": int(p["number_emergency"] > 0),
        "any_prior_outpatient": int(p["number_outpatient"] > 0),
        "medications_per_hospital_day": p["num_medications"] / p["time_in_hospital"],
    }
    for col, value in derived.items():
        if col in row:
            row[col] = value

    for field, (prefix, _allowed) in ONE_HOT.items():
        col = f"{prefix}{p[field]}"
        if col in row:
            row[col] = 1
    for med in p["medications"]:
        if med in row:
            row[med] = 1

    return pd.DataFrame([row], columns=FEATURES)


def score_row(row: pd.DataFrame) -> float:
    return float(MODEL.predict_proba(row)[0, 1])


def resolve_threshold(choice) -> tuple[float, str]:
    if isinstance(choice, str):
        return THRESHOLDS[choice], choice
    return float(choice), "custom"


def log_prediction(row: pd.DataFrame, score: float, threshold: float, prediction_id: str) -> None:
    """Append every prediction to a JSONL file - the input data for drift monitoring."""
    try:
        LOG_PATH.parent.mkdir(exist_ok=True)
        rec = {"ts": datetime.now(timezone.utc).isoformat(), "prediction_id": prediction_id,
               "model_version": MODEL_VERSION, "score": score, "threshold": threshold,
               "features": row.iloc[0].to_dict()}
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError:
        pass  # logging must never break a prediction



