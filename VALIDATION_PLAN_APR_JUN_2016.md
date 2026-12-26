# Validation plan for April-June 2016 (written before any of these outcomes were opened)

**Why a second unseen period:** January-March 2016 was scored once under `VALIDATION_PLAN_2016.md`. Later ideas were then compared on it, so
it can no longer confirm them. April-June 2016 has not been used for any model, feature, threshold or design choice.

**Task:** will a flight leave 15 or more minutes late, predicted two hours before scheduled departure? Cancelled flights have no
departure delay and are excluded. Diverted flights that departed are kept.

**Frozen:** every model was trained on January-September 2015 (final Transformer and classifiers) and every threshold and fusion weight was fixed on
2015 data. Nothing is refitted, recalibrated or re-thresholded on 2016. All models are scored in one run and every result is reported.

**Main model:** FlightFormer-Fusion, equal weights in log-odds, seed 42.

**Main measure:** average precision (AP). Secondary: F1, precision, recall, ROC-AUC, accuracy, log loss and Brier score.

**Smallest gain treated as useful:** 0.5 AP points. A smaller gain is reported as "no practical difference", whatever its p-value.

**Planned comparisons (Holm-adjusted together, AP and F1 separately):**
1. Fusion vs XGBoost (main question)
2. Fusion vs LightGBM
3. Fusion vs XGBoost with sequence columns
4. Fusion vs Transformer alone
5. Fusion vs FlightFormer-GA
6. Fusion vs Fusion without temporal attention
7. Adaptive fusion (logistic gate) vs Fusion
8. Seven-model average (3 XGBoost, 3 Transformers, 1 LightGBM) vs Fusion
9. Fusion without aircraft inputs vs XGBoost without aircraft inputs

**Decision rule:** the adaptive gate or the seven-model average replaces the simple Fusion only if it gains at least 0.5 AP points here.

**Uncertainty:** paired moving-block bootstrap, blocks of seven days, 5,000 draws, the same draws for every model.

**Known limits:** the data holds the aircraft that flew, not the planned one. Flights whose recorded aircraft could not have been planned have every
aircraft input hidden (`src/clean_aircraft.py`). The no-aircraft models show what is left if the aircraft is not known at all. History
features keep updating with 2016 flights once their outcomes would have been known, as they would in use.

**Amendment, 26 December 2026, before any April-June 2016 file was opened:** two alternatives from `src/fusion_modes.py` join the test, each in the single version
chosen on October 2015.

- Adaptive fusion is the small network chosen in the full gate search, instead of the logistic gate (comparison 7).
- Feature-level fusion: XGBoost trained on its usual inputs plus the Transformer's last hidden layer. Added as comparison 10, feature-level fusion vs Fusion.

The decision rule also covers feature-level fusion: it replaces the simple Fusion only if it gains at least 0.5 AP points here. Holm's method now covers ten comparisons.
