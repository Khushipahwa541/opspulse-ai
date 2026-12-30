# OpsPulse AI

> **Local setup** — Serialized model files are excluded. After installing dependencies, run `python -m opspulse.train` from the project root before starting the Python application.
### Predictive incident intelligence for cloud-service telemetry

An end-to-end machine learning portfolio project that estimates whether a currently healthy service will experience an incident in the next **15 minutes** from its latest three 5-minute telemetry samples.

**Scope:** This is a fully runnable, synthetic-data demonstration, not a deployed production monitoring product. The faults and service names are simulated. No real outage data, company partnership, or production accuracy is claimed.

## Quick start

Open `web/OpsPulse-AI.html` in a desktop browser (or use `run_dashboard.cmd` on Windows). It is self-contained, works offline, and embeds the actual trained model and held-out replay data. No server, GPU, subscription or API key required.

1. **Monitor:** choose a service and play the held-out incident replay; examine probability, telemetry, and early warnings.
2. **Model evaluation:** compare models, inspect the precision–recall curve, confusion matrix and per-service performance.
3. **Inference lab:** edit three consecutive samples, run the model, and copy a matching REST API request.

## Why this project matters

Reactive monitoring flags problems after metrics exceed a limit. OpsPulse demonstrates a more useful **forecasting** approach: combine multiple signals and their recent trends, estimate incident risk, select an alerting operating point before final evaluation, and explain what affected the prediction.

## Architecture

```text
Synthetic telemetry generator ──→ trailing feature engineering ──→ time split
                                                                  │
                                  train: gradient boosting + logistic baseline
                                                                  │
                                  independent score calibration + policy split
                                                                  │
                                  untouched shifted test + event-level metrics
                                                                  │
                                   versioned model.json + model.joblib
                                            ┌─────────────────────┴─────────────┐
                               Offline HTML UI                        FastAPI /predict
                                                                      CSV batch scoring
```

### Input and target

Each service produces a sample every 5 minutes. Six metrics are used:

| Input | Units | Meaning |
|---|---|---|
| latency_ms | ms | Request latency |
| error_pct | % | Request error rate |
| cpu_pct | % | CPU utilization |
| memory_pct | % | Memory utilization |
| queue_depth | requests | Pending request count |
| req_per_s | requests/s | Incoming request throughput |

Features: six current values, six trailing three-sample means, six changes over the last 10 minutes = **18 features**. Time, service name, labels and fault causes are excluded. Labels identify an incident onset 5–15 minutes **in the future**. Current active incidents are excluded from evaluation. In the demo UI, recorded active incidents override the forecast. The API assumes the caller has already filtered active incidents.

A 24-day, six-service simulator generates 41,472 raw observations. It creates different service baselines, autocorrelated noise, traffic patterns, benign look-alike disruptions, multiple fault types, and some abrupt faults. The final four days receive a simulated distribution shift.

### Model development

| Partition | Days (1-based) | Eligible windows | Purpose |
|---|---:|---:|---|
| Train | 1–16 | See metrics.json | Fit gradient boosting and logistic regression |
| Calibration | 17–18 | See metrics.json | Fit sigmoid calibration |
| Policy | 19–20 | See metrics.json | Select each ML alert threshold |
| Test | 21–24 | 6,546 | Hold-out evaluation, not threshold tuning |

Gradient Boosting (100 trees, depth 3), Logistic Regression and a fixed 200 ms latency rule are compared. A separate sigmoid calibration maps the ensemble's raw decision score to a probability. The policy set selects the best F2 threshold among candidates flagging at most 7% of windows in that set. F2 gives recall more weight than precision. The 7% cap is not guaranteed after distribution shift.

## Measured results (held-out simulated test)

| Metric | Gradient boosting | Logistic regression |
|---|---:|---:|
| Average precision (AP) | 0.2273 | **0.2462** |
| ROC-AUC | 0.8659 | **0.8849** |
| Brier score (lower is better) | **0.01933** | 0.02014 |
| Precision at selected threshold | **21.30%** | 19.10% |
| Recall at selected threshold | 64.63% | **66.67%** |
| F1 | **0.3204** | 0.2970 |

Test positive prevalence: 2.25% (147 of 6,546 eligible windows). AP is average precision, not trapezoidal PR-curve area.
The deployed demonstration ensemble's selected threshold is approximately 7.88%. It is not an accuracy claim.

**Event-level performance for ensemble:** 37/49 incident onsets detected (75.51%), median lead time 10 minutes among detected incidents, 209 deduplicated alerts including 172 false alerts (7.17 false alerts per service-day).

**Important trade-off:** The simpler logistic regression ranks alerts better on this holdout; the ensemble has better calibration score and precision/F1 at its chosen threshold. Many warnings are false positives. This is a useful research result and a reason to test both approaches on real data before a deployment decision. The project intentionally retains those limitations rather than hiding behind accuracy.

## Run local Python stack

Recommended Python 3.12. No GPU required. Commands from repository root:

```bash
python -m venv .venv
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
# Ubuntu/macOS:
# source .venv/bin/activate
python -m pip install -r requirements.txt

# reproduce the raw/feature CSV
python -m opspulse.generate_csv --output telemetry.csv

# train, calibrate, evaluate, export model and dashboard data
python -m opspulse.train
python build_dashboard.py

# service (http://127.0.0.1:8000/docs provides Swagger UI)
uvicorn opspulse.api:app --host 127.0.0.1 --port 8000

# batch inference from bundled CSV
python -m opspulse.batch artifacts/sample_telemetry.csv scored.csv

# verification
python -m unittest discover -s tests -v
node tests/test_dashboard.cjs
```

REST API body, exactly three 5-minute samples oldest first:

```json
{
  "window": [
    {"latency_ms":110,"error_pct":0.3,"cpu_pct":43,"memory_pct":54,"queue_depth":8,"req_per_s":160},
    {"latency_ms":140,"error_pct":0.45,"cpu_pct":47,"memory_pct":56,"queue_depth":20,"req_per_s":177},
    {"latency_ms":210,"error_pct":0.95,"cpu_pct":58,"memory_pct":59,"queue_depth":43,"req_per_s":190}
  ]
}
```

POST this body to `/predict` in Swagger or via your own client. The response includes calibrated risk, selected threshold, boolean alert, grouped risk sensitivities and out-of-range metrics. `GET /health` identifies the model version. The example returns about **24.7% risk**.

**Docker** (optional, Docker must be installed):

```bash
docker build -t opspulse-ai .
docker run --rm -p 8000:8000 opspulse-ai
```

Batch input requires timestamp, service and the six metrics; labels in the example CSV are ignored. Duplicate timestamps within a service are rejected and non-consecutive windows skipped. Make sure you exclude active incidents from operational scoring or suppress forecasts during an active incident.

## Repository map

- `opspulse/data.py`: seeded telemetry and causal-in-time feature construction
- `opspulse/train.py`: independent partitions, models, calibration, metrics, export
- `opspulse/inference.py`: portable tree scoring, validation, grouped sensitivity
- `opspulse/api.py`: FastAPI health and prediction endpoints
- `opspulse/batch.py`: chronological CSV scoring
- `artifacts/`: trained Python model, portable JSON, actual metrics, replay and sample CSV
- `web/`: offline dashboard template and generated file
- `tests/`: Python model/feature tests and Node DOM-mock dashboard smoke test
- `docs/`: model card, interview guide and production upgrade plan
- `Dockerfile`: container configuration; verify Docker build on your machine

## Project limitations and next steps

- Synthetic data with designed signal patterns cannot establish performance on real cloud workloads.
- Selected replay examples are illustrative, not randomized evidence. Full holdout metrics are separate.
- Grouped counterfactual sensitivity is non-additive and not a causal explanation. Replacing features with medians may create unrealistic combinations.
- Range warnings reflect training quantiles, not a comprehensive drift detector; confidence is not guaranteed outside the training distribution.
- False alerts are substantial; investigate alert budget and incident-level tuning on independent data.
- For real deployment, ingest timestamped metrics from OpenTelemetry or Prometheus with independently verified incident onsets, ensure no label leakage, recalibrate, and monitor alert precision and drift. See docs/model-card.md.

This project is designed as a starting point for a strong ML engineering interview. Run and understand the pipeline, extend it with your own real dataset and experiments, and present only the measurements you actually reproduce.

