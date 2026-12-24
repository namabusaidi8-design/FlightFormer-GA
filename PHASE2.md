# Phase 2 feature table v1

Built December 21, 2026 for the 2015 flight cohort. The [manifest](results/metrics/features_v1.json) lists the exact ordered schema, feature types and hashes. Run from the repository root with the pinned Windows environment and Java setup in the README.

```powershell
.\.venv\Scripts\python.exe -m src.features
.\.venv\Scripts\python.exe -m src.features.sanity
.\.venv\Scripts\python.exe -m pytest -q
```

Run Phase 1 first. The builder checks the source, lookup, processed and split hashes. It writes intermediate data including restricted outcomes to the ignored data/processed/phase2_work folder. Only data/processed/features_v1.parquet is the model table. Rebuilding replaces that version. Bump the YAML version before changing definitions and keep previous manifests. Each sanity run saves separate predictions and appends a metrics row. The team snapshot includes the original sanity predictions.

## Schema and scope

All 5,729,195 processed rows retain FLIGHT_ID, SPLIT and IS_DELAYED in their original order. Keep these three fields out of every model. Select the explicit FEATURES list from src/features/pipeline.py. There are 12 categorical and 31 numeric predictors. The table stores category values, no learned encodings. The internal group index only locates historical counts.

- Categories include airline, airports, directional route, airline-route pair, flight number, month, weekday, departure hour, part of day, season and distance band. Part of day uses six-hour intervals from midnight. Winter starts in December, spring in March, summer in June and fall in September. Distance cuts are 500 and 1,500 miles.
- Numeric schedule fields include day, scheduled departure and arrival HHMM, elapsed minutes and distance. Additional fields cover arrival hour, Saturday/Sunday, US federal observed holidays plus July 4, ordinal day and departure-hour sine and cosine. A single missing duration is left for training-only imputation.
- Local Spark grouped the full schedule by departure airport, day and hour and used a daily window. Peak means at least 30 departures per airport-hour. Polars counted destination arrivals by local day and hour across month boundaries. All 5,819,079 schedule rows count, including subsequent cancellations. The archive is a proxy for the advance timetable. Revisions and flights outside the year cannot be reconstructed.
- Arrival dates use the nearest day consistent with scheduled clocks and duration, adjusting Guam-Honolulu for the date line and treating 2400 as midnight. Missing duration uses the nearest clock day. This inference is approximate. No actual arrival information is used.

## Outcome availability and historical features

For origin-local departure date D, forecast at noon UTC D-1. Only service dates through D-2 are eligible. Publication times are unavailable. For this simulation, compute scheduled time plus signed departure delay, assume UTC-11 for every origin (the latest clock offset in the dataset), then add one hour for reporting. An outcome enters at the first eligible noon cutoff. This defers 17,027 outcomes beyond their normal D-2 entry. The simulation cannot establish real-world publication times.

Polars aggregates by entity, service day and first eligible day. NumPy adds those events to daily cumulative totals and removes expired observations according to service day. For each of airline, origin, destination and route, store expanding rate, expanding signed mean delay in minutes and 7/30-day rates. The seven-day window is D-8 through D-2 inclusive. The 30-day window is D-31 through D-2. Same rules in every partition. Earlier available outcomes can update later flights, including within the evaluation period. No model fitting uses evaluation labels.

Each statistic uses (local sum + 20 times the corresponding available global mean) divided by (local count + 20). Unseen groups inherit the global mean. Empty global windows use expanding history. Before any history exists, use zero. No full-year target average is used.

## Sanity result

The seed-42 XGBoost check fit 100,000 July-August flights and evaluated 20,000 September flights (2,537 delayed). Category IDs and the duration median were fit on sampled training rows only. Unknown categories use zero. XGBoost treats the IDs as categorical. Future models must refit preprocessing on their own training periods.

AP 0.171447 versus prevalence 0.126850, ROC-AUC 0.607531. At the diagnostic 0.5 threshold only 226 flights were flagged, including 44 true positives. Recall was 0.017343. This is an early pipeline check. Phase 3 must choose thresholds on October and reserve November-December for final evaluation. The recorded process memory covers the sanity run only.

## Verification on December 21

Two complete builds produced identical Parquet SHA-256 hashes. All 47 tests passed. The local PyTorch pin changed from 2.16.0 to 2.14.1 because Windows blocked the former native extension. CPU tensor execution and pip check passed. Windows security settings were unchanged.
