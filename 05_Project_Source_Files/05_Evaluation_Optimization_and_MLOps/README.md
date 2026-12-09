# Hospital Readmission Risk API

A FastAPI demonstration that serves an XGBoost model for ranking 30-day readmission risk. This is an educational prototype, not a diagnosis or a clinically validated decision tool. The returned score is not a calibrated probability.

## Run the API locally

From the project root:

```powershell
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Expand **POST `/predict`**, choose **Try it out**, enter patient data, and click **Execute**.

The active API model is `models/best_xgboost.joblib`. It expects 24 features and is loaded directly when the API starts. The project does not switch serving models through an environment variable.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Check that the API is responding |
| GET | `/schema` | See accepted choices and default values |
| GET | `/model-info` | See the loaded model version, thresholds, and saved test metrics |
| POST | `/predict` | Submit encounter data and receive a risk ranking |

Example request:

```json
{
  "age": 8,
  "time_in_hospital": 6,
  "number_inpatient": 2,
  "discharge_disposition_id": 2,
  "primary_diagnosis": "Circulatory",
  "medications": ["insulin"],
  "threshold": "recall60"
}
```

The `age` value is the dataset's age bracket from 1 to 10, not age in years. `medications` must contain supported medication names, or be an empty list. See `/schema` for accepted values.

The response includes a `risk_score`, `risk_band`, `flagged` result, threshold information, `prediction_id`, and `model_version`. Because the model was trained on balanced data, **do not describe `risk_score` as the patient's percentage chance of readmission**. Use it only as a model score for this demonstration.

## Tests

Run the API checks with:

```powershell
python -m pytest -q
```

The full equivalence check uses 300 rows from the prepared dataset. To run that check, provide the dataset path:

```powershell
$env:DATA_CSV = "member3_candidate_features.csv"
python -m pytest -q
```

The test sends dataset rows through the API. Use only an approved dataset and keep generated prediction logs out of Git.

## Training and MLflow

Training requires the prepared CSV, which is not included in this repository. Follow [the reproducible training guide](docs-reproducible-training.md) to install training dependencies, run training, and view tracked experiments.

The training script is for experiments and does not replace the active 24-feature model. A future candidate must use the same 24-feature schema and be deliberately incorporated into this project before it can serve predictions.

## Current model

The API and monitoring command use `models/best_xgboost.joblib`. Experimental training runs are kept separate and do not change the model served by the API.

## Monitoring

The API writes prediction events to a local log. The log contains health-related feature data; protect it and do not commit it.

Create a monitoring report using the prepared dataset as the reference:

```powershell
python scripts/monitor_model.py --reference-data "member3_candidate_features.csv"
```

For instructions on drift checks, outcomes, alert thresholds, and report handling, see [the monitoring guide](docs-monitoring.md). Actual ongoing performance checks require authorized, matured outcome labels; synthetic examples are not clinical evidence.

## Project guides

- [Beginner project guide](PROJECT_GUIDE_FOR_BEGINNERS.md)
- [Reproducible training and MLflow](docs-reproducible-training.md)
- [Monitoring operations](docs-monitoring.md)
- [Deployment checklist](docs-deployment-checklist.md)
- [Final MLOps report template](docs-final-mlops-report-template.md)
- [Milestone 4 status report](reports/MLOPS_STATUS_REPORT.md)

## Data and repository notes

The project CSVs are local training/evaluation data. Do not commit patient data, prediction logs, outcome labels, local MLflow stores or databases, virtual environments, or experimental candidate artifacts.

Keep `models/best_xgboost.joblib` available locally before starting the API. Model use in real clinical workflows would require appropriate validation and review; this project is an educational demonstration.
