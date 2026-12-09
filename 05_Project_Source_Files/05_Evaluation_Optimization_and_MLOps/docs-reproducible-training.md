# Historical training experiments

The API serves only `models/best_xgboost.joblib`, trained from the balanced feature CSV and evaluated on `member3_candidate_features.csv`. The artifact uses 24 inputs, threshold 0.5, and its recorded test metrics are available from `/model-info`.

The older `scripts/train_model.py` pipeline remains for reproducible MLflow experiments using the earlier cleaned dataset. It produces a different feature schema; its candidate artifacts are not compatible with the active API and this guide does not provide a deployment path for them.

## Run an experiment

From the project directory, activate the environment and run:

```powershell
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements-training.txt
python scripts/train_model.py --data "path\to\cleaned_diabetes_data.csv"
```

The script saves versioned experimental artifacts and logs run parameters and metrics to MLflow. It does not change the model served by the API.

View tracked runs with:

```powershell
mlflow ui --backend-store-uri sqlite:///./mlflow_tracking.db --host 127.0.0.1 --port 5000
```

To compare a future candidate with the active model, first make sure it has the same 24 feature names and preprocessing as `best_xgboost.joblib`; otherwise scores are not directly comparable and the API must not load it.