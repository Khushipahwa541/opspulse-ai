# Model card — OpsPulse AI v1.0

## Intended use
Demonstration of early-warning incident forecasting for services that are not currently experiencing an incident. Decision support rather than an autonomous remediation system. Forecast horizon is 15 minutes; sampling is every 5 minutes.

## Training
Seed 42 deterministic synthetic data generator; six named simulated service types; 24 days. Input 18 numeric features using current and trailing 10 minutes of telemetry. GradientBoostingClassifier (100 estimators, depth 3, learning rate 0.075, min samples per leaf 18). Logistic sigmoid calibration fit on a later partition. Event labels are obtained from simulator onset markers; incident windows are excluded from eligible observations.

## Evaluation protocol
Days 1–16 fit; days 17–18 calibrate; days 19–20 choose operating threshold by F2 under a 7% policy-window alert cap; days 21–24 held out with an additive drift. Logistic regression and fixed latency rule compared. AP, ROC-AUC, Brier, precision/recall/F1, confusion matrix, per-service metrics and event performance are in artifacts/metrics.json. Event recall counts a recorded onset detected by a deduplicated preceding alert within 15 minutes. Lead time is the earliest preceding warning among detected events. Dedup suppresses alerts for 15 minutes per service.

## Limitations
Model does not consistently outperform logistic regression. Ensemble AP=0.227 vs logistic AP=0.246. There are only 49 simulated test events; performance uncertainty is substantial. At the selected threshold there are 172 false early warnings for 37 correctly warned events; use of this policy for paging would be problematic. Replay examples were selected to demonstrate behavior and are not a replacement for the complete test set.

Input feature effects are evaluated by median substitution in a group of three features associated with each metric. Positive sensitivity means the observed group raises predicted risk relative to the median substitution. Negative means it lowers predicted risk. Group sensitivities do not sum to the probability, and they are not causal root causes.

## Deployment recommendations
Do not deploy to production without real data and a registered model validation protocol. Build an incident labeling process; preserve chronological and service-level separation; compare strong baselines; recalibrate and select thresholds against cost budgets; test impact of incomplete telemetry; implement secure API authentication, rate limits, logging without leaking sensitive telemetry, versioning, and human-in-the-loop incident review. The provided API and Dockerfile are educational implementation, not hardened infrastructure.

## Data and privacy
All bundled records are synthetic and identify no real systems or individuals. Do not commit private production logs or credentials. Never load untrusted joblib files; use the portable JSON for scoring.
