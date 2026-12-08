# Hospital Readmission Risk API

A FastAPI demonstration that serves an XGBoost model for ranking 30-day readmission risk. This is an educational prototype, not a diagnosis or a clinically validated decision tool. The returned score is not a calibrated probability.

## Run the API locally

From the project root:

```powershell
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Expand **POST `/predict`**, choose **Try it out**, enter patient data, and click **Execute**.

## Run the Streamlit interface

Install the GUI dependency, then start the API and the interface in two terminals:

```powershell
python -m pip install -r requirements-gui.txt
uvicorn app.main:app --reload
```

In a second terminal:

```powershell
streamlit run app/gui.py
```

The interface calls the local API at `http://127.0.0.1:8000` by default. To use another API address, set `READMISSION_API_URL` before starting Streamlit.

## Deploy the website to the cloud

The API and Streamlit interface are separate services. Deploy the API on Vercel and the interface on Streamlit Community Cloud so the site does not depend on a local computer.

### API on Vercel

Import this repository in Vercel. Keep the root directory as `/` and select the **FastAPI** preset. Deploy, then verify that `https://YOUR-VERCEL-API-URL/health` returns `{"status":"ok","n_features":26}`.

### Streamlit interface on Community Cloud

Create an app from this repository, use branch `main`, and set the app file to `app/gui.py`. In the app's Secrets settings, add:

```toml
READMISSION_API_URL = "https://YOUR-VERCEL-API-URL"
```

The interface reads this setting and sends prediction requests to the Vercel API. The app dependencies are declared in `app/requirements.txt`.

This educational demo has no login or patient-data access controls. Use synthetic data only; do not submit real patient information.

The supplied 26-feature artifact is stored at `models/readmission_xgboost.joblib` and loads by default. To select another compatible artifact, set `READMISSION_MODEL_PATH` before starting Uvicorn:

```powershell
$env:READMISSION_MODEL_PATH = "D:\5-Learning\Courses\DEPI\Final Project\DEPI Final Project\readmission_xgboost.joblib"
uvicorn app.main:app --reload
```

The dataset is not required to run predictions. The API builds the artifact's 26 inputs from the request. Engineered features such as prior-visit flags, service utilization, and medications per hospital day are calculated automatically. The model only uses insulin and repaglinide among medication indicators; other medication names are rejected.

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

The response includes a `risk_score`, `risk_band`, `flagged` result, threshold information, `prediction_id`, and `model_version`. Because the model was trained with class weighting, **do not describe `risk_score` as the patient's percentage chance of readmission**. Use it only as a model score for this demonstration.

## Tests

Run the API checks with:

```powershell
python -m pytest -q
```

The full equivalence check uses 300 rows from the prepared dataset. To run that check, provide the dataset path:

```powershell
$env:DATA_CSV = "path\to\cleaned_diabetes_data.csv"
python -m pytest -q
```

The test sends dataset rows through the API. Use only an approved dataset and keep generated prediction logs out of Git.

## Training and MLflow

Training requires the prepared CSV, which is not included in this repository. Follow [the reproducible training guide](docs-reproducible-training.md) to install training dependencies, run training, and view tracked experiments.

The training script saves a versioned candidate model. It does not replace the model currently served by the API.

## Compare and select a candidate

Use [the deployment checklist](docs-deployment-checklist.md) to review a candidate before selecting it. The comparison script evaluates the current and candidate models on the same held-out records:

```powershell
python scripts/compare_models.py --candidate "models\versions\<model-hash>\<mlflow-run-id>\readmission_xgboost.joblib" --data "path\to\cleaned_diabetes_data.csv"
```

After the candidate has been reviewed and approved, you can launch it locally:

```powershell
.\scripts\run_selected_model.ps1 -ArtifactPath "models\versions\<model-hash>\<mlflow-run-id>\readmission_xgboost.joblib" -Reviewed
```

Check `/model-info` to confirm which model the API loaded.

## Monitoring

The API writes prediction events to a local log. The log contains health-related feature data; protect it and do not commit it.

Create a monitoring report using the prepared dataset as the reference:

```powershell
python scripts/monitor_model.py --reference-data "path\to\cleaned_diabetes_data.csv"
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

The training dataset is not included. Do not commit patient data, prediction logs, outcome labels, local MLflow stores or databases, virtual environments, or versioned candidate artifacts.

Keep a compatible model artifact available locally before starting the API. Versioned candidates are ignored by Git, so they must be supplied separately when setting up a fresh checkout. Model use in real clinical workflows would require appropriate validation and review; this project is an educational demonstration.
