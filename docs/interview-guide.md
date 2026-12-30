# OpsPulse AI — Interview guide

## 30-second pitch
"I built OpsPulse AI, a cloud reliability early-warning system that uses recent telemetry to estimate whether an incident will occur within 15 minutes. I implemented the data generator, time-aware features, a calibrated gradient boosting model, a logistic baseline, threshold selection, event-level evaluation, and a self-contained dashboard with an inference API. The evaluation uses synthetic data, and I can explain where the model helps and where it fails."

Do not say it is deployed, uses production data, achieves 75% accuracy, or guarantees outage prevention.

## Live demo (3 minutes)
1. Open offline HTML → Monitor → select service → step through time. Explain the probability, signal changes, and why active incidents are not treated as predictions.
2. Evaluation → discuss imbalance (2.25% positives). Show AP, Brier, operational event recall, false alerts and the fact that logistic regression has stronger ranking.
3. Inference Lab → choose rising latency or normal → edit telemetry → predict → copy JSON. Explain browser/API scorer parity.
4. Open code → show the chronological split and unit tests. Finish with planned real-data validation.

## Questions to prepare
- Why predict ahead rather than classify existing failures? Forecast gives operators time to investigate.
- What is the target? A new incident onset within the following 1–3 samples, excluding current active incidents.
- How did you prevent leakage? Only trailing features; no timestamps/identity/labels as predictors; separate train, calibration, policy and final test days.
- Why is accuracy misleading? 97.75% of eligible test windows are negative; predicting all negative would be almost 98% accurate but useless.
- Why AP and Brier? AP evaluates ranking in imbalanced data, Brier evaluates squared probability error. ROC-AUC alone is not enough.
- Why F2? In an early-warning use case missing incidents is costly, but the alert cap limits noisy alerts.
- Why would you choose logistic regression instead? It has stronger test ranking and lower complexity. Compare calibrated probabilities, alert budget, and business costs on real data before shipping either model.
- What exactly does 75.5% mean? 37 of 49 simulated incident events received at least one warning 5–15 minutes before the onset. It is not window-level accuracy.
- Why explain using median substitution? Easy to reproduce in Python/JavaScript, but it measures model sensitivity, not causation. Use more robust methods on real data.
- What are the failure modes? Abrupt incidents without precursors, harmless telemetry spikes, drift, false alarms, missing samples and service-specific patterns.
- How do you support deployment? FastAPI, portable JSON ensemble, input validation, batch scoring, Dockerfile, health endpoint, and tests.
- Next step? Real independently labeled service data, production alert-budget validation, calibration/retraining after drift, and an observation-based monitoring integration.

## Extend before applying
1. Obtain an appropriate open or authorized operational telemetry dataset with incident labels.
2. Add a real-data ingestion adapter and rerun the train/calibration/policy/test protocol.
3. Compare tree model, logistic and other models using validation only; publish test metrics once.
4. Build an alert budget curve and show false alerts per service-day at each policy.
5. Add continuous integration, versioned experiments, and a hosted demo if desired.

## Resume bullet (use only after running and understanding the project)
- Built an end-to-end incident forecasting prototype with 18 time-aware telemetry features, calibrated ML inference, chronological evaluation, a local dashboard, and FastAPI; detected 37/49 held-out simulated incidents with a 10-minute median warning among detected incidents, with alert precision/false-alert trade-offs measured.
