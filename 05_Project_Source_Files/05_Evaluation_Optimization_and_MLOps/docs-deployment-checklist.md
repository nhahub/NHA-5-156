# Active model verification checklist

The API is configured to serve only `models/best_xgboost.joblib`, which uses the 24-feature schema defined by `app/predictor.py`.

- [ ] Confirm `models/best_xgboost.joblib` and its metadata sidecar are present.
- [ ] Start the service with `uvicorn app.main:app --reload` or `scripts/run_selected_model.ps1`.
- [ ] Confirm `/health` reports 24 model features.
- [ ] Confirm `/model-info` shows the expected version, artifact checksum, dataset details, and saved metrics.
- [ ] Submit a non-sensitive demonstration request to `POST /predict` through `/docs` and confirm the returned model version matches `/model-info`.
- [ ] Stop the service and record the verification date.

Experimental models do not become active automatically. Any future model change must update the artifact and compatible API feature builder together.