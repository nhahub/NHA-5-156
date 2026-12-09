# Monitoring and operating guide

## What is monitored

The API appends one local JSONL event per prediction. Each new event contains a random `prediction_id`, timestamp, model version, score, decision threshold, and encoded feature vector. The API returns the same prediction ID and model version, so an authorized outcome feed can later provide the label without putting patient names or direct identifiers into the monitoring file.

Feature and score drift compares the last 30 days of events for the selected model version against a reference CSV. The reference dataset is used only to calculate the baseline distribution. Reports contain aggregate metrics and top drifting feature names, not individual rows.

When 30-day readmission outcomes are available, provide a CSV with exactly these required columns:

```csv
prediction_id,readmitted
<id returned by the API>,0
<another id returned by the API>,1
```

The outcome report joins labels to matching prediction IDs from the prior 365 days, excluding predictions in the most recent 30 days so their outcome window can mature. It reports PR-AUC, recall, precision, and F1. A minimum of 100 labeled predictions is required by default before performance alerts are evaluated.

## Run a report

From the API project directory, install the pinned training/monitoring dependencies if they are not already installed:

```powershell
python -m pip install -r requirements-training.txt
```

Run a drift report against the same prepared dataset used as the reference:

```powershell
python scripts/monitor_model.py --reference-data "member3_candidate_features.csv"
```

Include matured outcomes when available:

```powershell
python scripts/monitor_model.py --reference-data "member3_candidate_features.csv" --outcomes monitoring\outcomes.csv
```

The monitor always reads `models/best_xgboost.joblib`, matching the API. It filters prediction events by that artifact's model version.

Each run writes timestamped JSON and Markdown reports under `monitoring/reports/`. Exit codes are `0` for no alerts, `1` for warnings, and `2` for critical performance alerts. Windows Task Scheduler can run the command weekly; review the generated report and task exit code. The report command does not send external notifications or retrain models automatically.

## Initial alert rules

- **Drift warning:** score PSI or any feature PSI is at least 0.20.
- **Low-volume warning:** fewer than 100 predictions are available in the drift window.
- PSI values and drift warnings are suppressed until at least 100 matching predictions are available; small samples produce unstable PSI estimates.
- **Performance critical alert:** after at least 100 matched outcomes, PR-AUC has fallen at least 15% relative to the model's saved test PR-AUC, or recall is below 0.60.

These are initial engineering thresholds for review, not clinically validated cutoffs. A warning prompts investigation of inputs and case mix. A critical alert prompts review by the model owner and clinical stakeholders, followed by a retraining/evaluation decision. Do not automatically replace the deployed model based only on an alert.

## Data handling

The JSONL prediction log includes encoded patient features and should be treated as sensitive health data even though it has no names. Restrict file access, keep it out of Git, use an approved retention period, and protect or delete report/log backups according to the project’s data-handling rules. Do not put direct patient identifiers in the outcome file; keep the ID-to-patient mapping in the authorized clinical system.

## Verification and lifecycle checklist

1. Install API dependencies with `python -m pip install -r requirements.txt`.
2. Run the existing API checks: `pytest -q` (set `DATA_CSV` to the prepared CSV to include the larger real-row equivalence check).
3. Start the API and confirm `/health`, `/model-info`, and one `POST /predict` response. Save the returned `prediction_id` and `model_version` for the authorized outcome workflow.
4. Run the monitor command above against `models/best_xgboost.joblib`. Confirm that it creates JSON and Markdown reports, names the model and reference dataset versions, and reports a warning when the log window has too few predictions.
5. When matured labels exist, rerun with `--outcomes`; confirm the report says `measured` after the minimum label count is met. For fewer labels, it should say `insufficient_labels`.
6. Compare experimental runs in MLflow and review monitoring alerts. The API and monitor continue to use `models/best_xgboost.joblib`.


## Reading the generated report

The report labels the reference dataset fingerprint separately from the training dataset fingerprint. It displays recent prediction volume, risk-score PSI, top feature PSI values, outcome-label status, and any alerts. PSI below 0.10 is often treated as a small shift, 0.10–0.20 as a review range, and values at/above the configured alert threshold (0.20 by default) produce a warning here. These are heuristics; sample size, changing patient mix, and data collection changes matter. A low-volume warning means drift estimates are not stable, not that the model necessarily became worse.

The report command returns status 0 when there are no alerts, 1 when warnings exist, and 2 for critical outcome-performance alerts. Keep the report with the corresponding model version, reference-data checksum, and reporting date. The report itself is a snapshot; use an agreed schedule and assign someone to review it.

