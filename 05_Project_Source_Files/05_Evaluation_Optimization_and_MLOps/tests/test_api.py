"""Run:  pytest -q      (set DATA_CSV=path/to/member3_candidate_features.csv for the full check)"""
import os
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import predictor as P
from app.main import app

client = TestClient(app)
CSV = Path(os.environ.get("DATA_CSV", Path(__file__).resolve().parents[1] / "member3_candidate_features.csv"))


def row_to_payload(r: pd.Series) -> dict:
    """Rebuild the friendly API payload from one encoded training row."""
    pl = {c: int(r[c]) for c in ["age", "time_in_hospital", "num_lab_procedures", "num_procedures",
                                 "num_medications", "number_outpatient", "number_emergency",
                                 "number_inpatient", "number_diagnoses", "numchange", "change"]}
    pl["diabetes_med"] = int(r["diabetesMed"])
    for field, (prefix, allowed) in P.ONE_HOT.items():
        available = [v for v in allowed if f"{prefix}{v}" in P.FEATURES]
        pl[field] = next((v for v in available if r[f"{prefix}{v}"] == 1), next((v for v in allowed if v not in available), available[0]))
    pl["medications"] = [m for m in P.MODEL_MEDICATIONS if r[m] == 1]
    return pl


def test_health_and_schema():
    assert client.get("/health").json() == {"status": "ok", "n_features": 24}
    assert "discharge_disposition_id" in client.get("/schema").json()["dropdowns"]
    assert client.get("/model-info").json()["thresholds"]["recall60"] == pytest.approx(0.5, abs=1e-6)


def test_minimal_payload_works():
    r = client.post("/predict", json={"age": 8, "time_in_hospital": 6, "number_inpatient": 2,
                                      "discharge_disposition_id": 2})
    assert r.status_code == 200
    body = r.json()
    assert 0 < body["risk_score"] < 1 and body["threshold_name"] == "recall60"


def test_threshold_options():
    base = {"age": 8, "time_in_hospital": 6, "number_inpatient": 2, "discharge_disposition_id": 2}
    assert client.post("/predict", json={**base, "threshold": "max_f1"}).json()["threshold_used"] == pytest.approx(0.5, abs=1e-6)
    assert client.post("/predict", json={**base, "threshold": 0.9}).json()["flagged"] is False


@pytest.mark.parametrize("bad", [
    {"age": 11}, {"time_in_hospital": 0}, {"discharge_disposition_id": 3},
    {"medications": ["aspirin"]}, {"threshold": 1.5}, {"primary_diagnosis": "Martian"},
])
def test_bad_input_rejected(bad):
    ok = {"age": 8, "time_in_hospital": 6, "number_inpatient": 2, "discharge_disposition_id": 2}
    assert client.post("/predict", json={**ok, **bad}).status_code == 422


def test_missing_required_field():
    assert client.post("/predict", json={"age": 8}).status_code == 422


@pytest.mark.skipif(not CSV.exists(), reason="set DATA_CSV to run the full equivalence check")
def test_api_matches_direct_model_on_real_rows():
    df = pd.read_csv(CSV).sample(300, random_state=1)
    for _, r in df.iterrows():
        direct = float(P.MODEL.predict_proba(r[P.FEATURES].to_frame().T.astype(float))[0, 1])
        via_api = client.post("/predict", json=row_to_payload(r)).json()["risk_score"]
        assert via_api == pytest.approx(direct, abs=1e-4)
