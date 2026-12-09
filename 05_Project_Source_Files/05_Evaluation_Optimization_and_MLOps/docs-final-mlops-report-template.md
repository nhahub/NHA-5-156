# Final MLOps Report Template

Replace each bracketed prompt with project evidence. Keep missing items marked as incomplete; do not claim a cloud deployment or ongoing accuracy measurement unless those were actually completed.

## Project and purpose

- Project: Hospital readmission risk prediction
- Intended use: [Describe the intended user and workflow]
- Limitations: Educational prototype; score is not a calibrated probability or diagnosis.

## Data and model

- Training dataset filename and SHA-256: [value]
- Dataset preparation/source: [value]
- Model algorithm and selected version: [value]
- Model artifact checksum: [value]
- Training-code Git revision/checksum: [value]
- Feature schema and input handling: [value]

## Experiment and reproducibility

- MLflow experiment and run ID: [value]
- Training command, seed, split, search space, and dependency versions: [value]
- Cross-validation metric: [value]
- Validation thresholds and selection policy: [value]
- Test metrics: PR-AUC [value], ROC-AUC [value], recall [value], precision [value], F1 [value], Brier [value]
- Candidate/current comparison report path: [value]
- Model review decision and reviewer/date: [value]

## Deployment

- API framework and endpoint: FastAPI, [host/URL]
- Deployment type: [local / hosted; name the platform]
- Loaded model version and MLflow run ID: [value]
- Verification evidence: `/health`, `/model-info`, sample prediction, test result [references]
- Access/security/data protections: [value]

## Monitoring and performance reporting

- Prediction log location and fields: [value]
- Reporting schedule/owner: [value]
- Reference data version: [value]
- Drift window and thresholds: [value]
- Outcome source and label-matching method: [value]
- Number of mature, matched outcomes: [value]
- Latest observed PR-AUC/recall/precision/F1: [value or awaiting labels]
- Alerts raised and action taken: [value]
- Retraining/review criteria and approval process: [value]

## Status and limitations

- Completed: [evidence-backed list]
- Still outstanding: [evidence-backed list]
- Clinical validation, privacy, fairness, security, and regulatory review: [status]
