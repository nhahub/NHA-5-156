"""FastAPI service for the 30-day readmission model.  Run:  uvicorn app.main:app --reload"""
from typing import Literal
import uuid

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from . import predictor as P

DISCLAIMER = ("Risk ranking tool, not a diagnosis. The score is not a probability of "
              "readmission. Use it to prioritise patients, together with clinical judgment.")

app = FastAPI(title="Hospital Readmission Risk API", version="1.0.0",
              description="Predicts 30-day readmission risk for diabetic patients (XGBoost).")

# lets the GUI (any origin while developing) call the API from the browser
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Patient(BaseModel):
    # --- required: the inputs that matter most ---
    age: int = Field(..., ge=1, le=10, description="Age bracket by decade: 1=0-9 ... 8=70-79 ... 10=90-99")
    time_in_hospital: int = Field(..., ge=1, le=14, description="Days in hospital")
    number_inpatient: int = Field(..., ge=0, le=12, description="Prior inpatient visits")
    discharge_disposition_id: Literal[1, 2, 7, 10, 18, 27, 28] = Field(
        ..., description="Discharge category; the model has separate indicators for 1, 2, 10 and 28")

    # --- optional: filled with typical values when missing ---
    number_outpatient: int = Field(P.DEFAULTS["number_outpatient"], ge=0, le=42)
    number_emergency: int = Field(P.DEFAULTS["number_emergency"], ge=0, le=42)
    num_lab_procedures: int = Field(P.DEFAULTS["num_lab_procedures"], ge=1, le=132)
    num_procedures: int = Field(P.DEFAULTS["num_procedures"], ge=0, le=6)
    num_medications: int = Field(P.DEFAULTS["num_medications"], ge=1, le=81)
    number_diagnoses: int = Field(P.DEFAULTS["number_diagnoses"], ge=3, le=16)
    numchange: int = Field(P.DEFAULTS["numchange"], ge=0, le=4, description="Medications whose dose changed")
    change: Literal[0, 1] = Field(P.DEFAULTS["change"], description="Medication change during stay")
    diabetes_med: Literal[0, 1] = Field(P.DEFAULTS["diabetes_med"], description="Any diabetes medication prescribed")
    primary_diagnosis: Literal["Circulatory", "Diabetes", "Digestive", "Genitourinary", "Injury",
                               "Musculoskeletal", "Neoplasms", "Other", "Respiratory"] = Field(
                                   P.DEFAULTS["primary_diagnosis"],
                                   description="The model has separate indicators for Circulatory, Injury and Respiratory")
    medications: list[str] = Field(default_factory=list,
                                   description="Model-supported medication indicators: insulin and repaglinide")
    threshold: Literal["recall60", "max_f1"] | float = Field(
        "recall60", description="'recall60' (default, catches more), 'max_f1', or a number between 0 and 1")

    @field_validator("medications")
    @classmethod
    def _known_meds(cls, v):
        bad = [m for m in v if m not in P.MODEL_MEDICATIONS]
        if bad:
            raise ValueError(f"unknown or unsupported medication(s): {bad}. Allowed: {P.MODEL_MEDICATIONS}")
        return sorted(set(v))

    @field_validator("threshold")
    @classmethod
    def _thr_range(cls, v):
        if not isinstance(v, str) and not 0 < v < 1:
            raise ValueError("custom threshold must be between 0 and 1")
        return v


class Prediction(BaseModel):
    prediction_id: str
    model_version: str
    risk_score: float
    flagged: bool
    risk_band: Literal["Low", "Medium", "High"]
    threshold_used: float
    threshold_name: str
    disclaimer: str


@app.get("/health")
def health():
    return {"status": "ok", "n_features": len(P.FEATURES)}


@app.get("/model-info")
def model_info():
    return {"model": "XGBoost 30-day readmission", "model_version": P.MODEL_VERSION,
            "model_artifact_sha256": P.MODEL_ARTIFACT_SHA256, "dataset_version": P.DATASET_VERSION,
            "mlflow_run_id": P.MLFLOW_RUN_ID, "training_code_sha256": P.TRAINING_CODE_SHA256,
            "git_revision": P.GIT_REVISION, "thresholds": P.THRESHOLDS,
            "train_prevalence": P.TRAIN_PREVALENCE, "test_metrics": P.TEST_METRICS,
            "disclaimer": DISCLAIMER}


@app.get("/schema")
def schema():
    """Dropdown options and defaults, so the GUI can build its form without hard-coding."""
    return {"dropdowns": {k: v[1] for k, v in P.ONE_HOT.items()},
            "medications": P.MODEL_MEDICATIONS, "defaults": P.DEFAULTS,
            "thresholds": P.THRESHOLDS, "request_schema": "see /docs"}


@app.post("/predict", response_model=Prediction)
def predict(patient: Patient):
    p = patient.model_dump()
    row = P.build_row(p)
    score = P.score_row(row)
    thr, name = P.resolve_threshold(p["threshold"])
    prediction_id = str(uuid.uuid4())
    P.log_prediction(row, score, thr, prediction_id)
    return Prediction(prediction_id=prediction_id, model_version=P.MODEL_VERSION,
                      risk_score=round(score, 4), flagged=score >= thr,
                      risk_band=P.risk_band(score), threshold_used=round(thr, 4),
                      threshold_name=name, disclaimer=DISCLAIMER)




