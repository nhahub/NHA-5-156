# Hospital Readmission Risk Project: Beginner Guide

This guide explains the project from the beginning: the healthcare question, the data and model, how to try the API, and how model tracking and monitoring fit together. You do not need a machine-learning background to follow it.

## 1. What problem does it explore?

The project explores whether information from a hospital encounter can help rank diabetic patients by their chance of being readmitted within 30 days. A clinician or researcher could use a risk ranking to decide which cases may deserve closer review.

This is an educational prototype. It is not a diagnosis, a treatment recommendation, or a validated clinical decision system. The model score is not a calibrated probability. Real-world use would need clinical, privacy, security, fairness, and regulatory review.

## 2. What data does it use?

The active model was trained from member3_candidate_features_after_imbalance.csv and evaluated on member3_candidate_features.csv. Both files are in the project folder. The target column is readmitted: 1 means readmitted within 30 days and 0 means later or not readmitted. The model expects 24 numeric input features in a fixed order.

The notebooks show data analysis and model experiments. Data is split into training, validation, and test groups so the model can be trained, have its decision threshold selected, and then be evaluated on data kept aside from training.

## 3. What is the model?

The API loads a saved XGBoost classifier from models/best_xgboost.joblib. XGBoost is a machine-learning method that combines many small decision trees to produce a score. The notebook compared several approaches and selected XGBoost for this API.

The model gives a numeric risk_score. Because training used balanced data, that number should not be described as "the patient has an X% chance." The API also returns a risk band and whether the score crosses a selected threshold. The current model uses a threshold of 0.5. Both API threshold labels resolve to 0.5 in this artifact. The Low/Medium/High bands are rough project suggestions and are not clinically approved cutoffs.

## 4. How to try the API

Open PowerShell in the readmission-api project folder:

    D:\5-Learning\Courses\DEPI\Final Project\readmission-api\readmission-api

Activate the project environment and start the service:

    .\venv\Scripts\Activate.ps1
    uvicorn app.main:app --reload

Open http://127.0.0.1:8000/docs. Expand POST /predict, click Try it out, and submit an encounter. Swagger's example "string" values are placeholders; for medications, use an allowed name such as "insulin" or an empty list [].

A minimal valid example is:

    {
      "age": 9,
      "time_in_hospital": 1,
      "number_inpatient": 6,
      "discharge_disposition_id": 1,
      "medications": [],
      "threshold": "recall60"
    }

POST /predict is a POST endpoint, so opening it as a normal browser link does not submit patient data. Use /docs to send the request. A successful result includes a prediction_id, the loaded model version, score, risk band, threshold decision, and a reminder that the result is not a diagnosis.

Other useful endpoints:

- GET /health confirms the API is responding.
- GET /schema lists form choices and defaults.
- GET /model-info shows model details, thresholds, test metrics, and version identifiers.

## 5. What happens behind the scenes?

1. FastAPI checks that request fields are valid, such as age bracket and allowed medication names.
2. The API turns the form fields into the same 24 numeric features used during training.
3. The saved model calculates a score. The API applies the requested threshold and assigns a rough risk band.
4. The API returns the result and appends a local monitoring record with a random prediction ID, timestamp, model version, score, threshold, and encoded features.

The local prediction log contains health-related feature data. Treat it as sensitive: restrict access, do not commit it to Git, and follow an approved retention policy. Keep any mapping from prediction IDs to people in an authorized clinical system, not in this project log.

## 6. What does MLOps mean here?

MLOps is a set of habits and tools that helps a team train, identify, serve, and watch machine-learning models reliably.

- Repeatable training: scripts/train_model.py follows the notebook's split and XGBoost search with a fixed random seed.
- Experiment tracking: MLflow stores a record for each training run: its settings, metrics, and model artifact. The experiment is named readmission-risk-xgboost.
- Dataset identity: the training script calculates a SHA-256 fingerprint for the exact CSV bytes. If the CSV changes, its fingerprint changes.
- Model identity: each candidate receives a fingerprint based on the saved XGBoost model data and is placed under models/versions/ in a run-specific folder.
- API traceability: /model-info says which artifact is loaded and, for newly trained artifacts, the dataset fingerprint and MLflow run ID.

The active artifact includes its training and evaluation file fingerprints, selected parameters, and saved test metrics. Its MLflow run ID is not recorded in the artifact.

## 7. How does monitoring work?

Run scripts/monitor_model.py to create a timestamped JSON and Markdown report under monitoring/reports/. It compares recent score and feature distributions with a reference CSV. If outcome labels become available, a CSV with prediction_id and readmitted columns lets the monitor calculate PR-AUC, recall, precision, and F1 for predictions whose 30-day outcome window has matured.

The initial rules warn when Population Stability Index (PSI) reaches 0.20 or when there are fewer than 100 recent predictions. With at least 100 matched outcomes, the monitor raises a critical alert if PR-AUC has fallen by 15% or more from the saved test baseline, or recall is below 0.60. These are starting engineering rules, not medically validated thresholds. An alert asks people to investigate; it does not automatically retrain or replace the model.

See docs-monitoring.md for commands, report fields, outcome-file format, and privacy guidance.

## 8. Project file map

| Path | What it is for |
|---|---|
| app/main.py | API endpoints, request validation, and response format |
| app/predictor.py | Loads the artifact, builds model features, scores requests, and logs events |
| models/best_xgboost.joblib | The only model used by the API |
| scripts/train_model.py | Historical MLflow experiments; output is not used by the API |
| scripts/monitor_model.py | Drift/performance calculations and report generation |
| monitoring/predictions_log.jsonl | Local prediction events; treat as sensitive data |
| monitoring/reports/ | Generated aggregate monitoring reports |
| tests/test_api.py | Existing API behavior checks |
| requirements.txt | API dependencies |
| requirements-training.txt | Training and monitoring dependencies |
| docs-reproducible-training.md | Training and MLflow instructions |
| docs-monitoring.md | Monitoring operations and thresholds |

## 9. Training, tests, and current status

For historical MLflow experiments, see docs-reproducible-training.md. Those outputs are not loaded by the API, which always uses models/best_xgboost.joblib.

The API checks were updated for the new model, but were not rerun after the switch. Outcome-based performance monitoring still needs matured labels.

The project is currently a local API, not a cloud-hosted service. The project changes are local; they have not been committed or pushed to GitHub.


