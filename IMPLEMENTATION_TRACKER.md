# FlightFormer-GA Implementation and Audit Tracker

This tracker expands the project plan in [FlightFormer-GA Implementation Plan.pdf](./FlightFormer-GA%20Implementation%20Plan.pdf) into phase-by-phase tasks, evidence, and completion gates. Keep it in the repository and update it as work is verified.

**Last reviewed:** 2026-12-20  
**Project state:** Phases 0 and 1 remain open pending approvals and team review. Airport normalization is verified. Phases 2-8 have not started.

## How to use this tracker

- `[ ]` means not done or not yet verified. `[x]` means completed and supported by reproducible evidence.
- Do not check an item just because code exists. Run it on the intended data, inspect outputs, and record the result below.
- A phase is **Complete** only when every required task is checked and its gate passes. Optional work is explicitly labeled optional and does not block the gate.
- When finishing a phase, update its status, completion date, evidence paths, test/command, and any remaining caveats. Then start the next phase.
- Keep raw data and large generated datasets out of Git unless the course permits and the team explicitly chooses otherwise.
- Record every experiment's config, seed, data period/size, metrics, resource use, and prediction-file path.

## Progress overview

| Phase | Name | Status | Gate / main blocker |
|---|---|---|---|
| 0 | Setup, roles, and ground rules | In progress | Confirm approvals, ownership, runtime and team reproduction |
| 1 | Data acquisition, audit, and splits | In progress | Team review, provenance and formal split freeze |
| 2 | Feature engineering | Not started | Confirm forecast timestamp and freeze partitions |
| 3 | Baselines and evaluation harness | Not started | Versioned feature table |
| 4 | TabTransformer and embeddings | Not started | Feature table and working supported PyTorch environment |
| 5 | Core hybrid and genetic algorithm | Not started | Saved embeddings |
| 6 | Scalability experiments | Not started | End-to-end hybrid |
| 7 | Sensitivity, SHAP, ablation, and significance | Not started | Predictions from all main models |
| 8 | Report, code package, and poster | Not started | Results and analyses from preceding phases |

## Decisions to confirm and freeze

Changing these after experiments begin can invalidate comparisons. Record confirmations and dates in [DECISION_LOG.md](./DECISION_LOG.md).

| Decision | Current proposal | Status / evidence |
|---|---|---|
| Submission deadline and late-submission eligibility | Ask the instructor; the brief's stated deadline may be inconsistent or passed | [ ] Confirmed in writing |
| Instructor approval | Get written approval for dataset, TabTransformer, hybrid method, and evaluation approach | [ ] Received and saved |
| Dataset | Kaggle "2015 Flight Delays and Cancellations" | [ ] Approved; local files present |
| Target | Exclude cancelled flights and missing departure delay; `IS_DELAYED = 1` for delay >= 15 minutes | [ ] Approved and implemented |
| Prediction cutoff | Day-ahead schedule plus completed outcome history through the previous day | [ ] Approved and leakage-tested |
| Primary metric | Average precision; also report F1, recall, precision, ROC-AUC, and accuracy | [ ] Approved |
| Main contribution | TabTransformer embeddings -> XGBoost as the complete core hybrid; GA as an extension | [ ] Approved |

## Phase 0 — Setup, roles, and ground rules

**Goal:** A new collaborator can set up the project and run a reproducible small end-to-end job.  
**Status:** In progress. The 10,000-row smoke now trains a logistic-regression baseline and saves test predictions. PyTorch imports successfully as CPU-only; CUDA is unavailable. SHAP import is blocked by Windows Application Control through a scikit-learn native DLL. Written approvals, team reproduction and roles remain open.

### Tasks

- [x] Create the repository layout: `data/` (raw/processed/embeddings), `src/` (data/features/models/optimization/evaluation/utils), `configs/`, `experiments/` (ablation/sensitivity/scalability/significance), `results/` (figures/tables/metrics/predictions), `notebooks/`, and `tests/`.
- [x] Add a dependency manifest with exact versions for Python ML, data, plotting, and test packages.
- [x] Verify a clean environment install from the manifest, not just the current pre-existing virtual environment.
- [x] Verify PyTorch imports locally; this is a CPU-only build and CUDA is unavailable. Use a supported Colab/Kaggle GPU environment for TabTransformer training unless the team confirms another option.
- [x] Record current hardware/runtime facts: Windows 11, Python 3.14.3, 16 logical CPUs, about 23 GB RAM, no local CUDA; XGBoost/GA/data preparation planned for CPU.
- [ ] Confirm and document the final cloud runtime and its exact GPU/hardware/package details before training.
- [ ] Confirm the instructor's deadline and approvals listed under "Decisions to confirm and freeze."
- [ ] Assign owners for data engineering, feature engineering/EDA, classical models/harness, TabTransformer, GA/hybrid, and validation; agree how work is reviewed.
- [ ] Agree on branches, pull requests, code review, and a second-person notebook run before merge.
- [x] Create a shared metric log at `results/metrics/`.
- [x] Enforce the run rules in the smoke run: it loads YAML, records the seed, and saves test predictions. Apply the same rule to every later experiment.
- [x] Ensure smoke metrics are computed by an actual baseline model and that the run writes predictions and a complete metrics row; use real train/evaluation code rather than a synthetic score-only placeholder.
- [x] Verify the documented smoke command on a fresh clone/environment with no manual code edits.
- [ ] Keep this decision log current with date, decision, rationale, and approval status.

### Phase 0 evidence and gate

- Current command: `.venv\Scripts\python.exe -m src.run_smoke`
- Existing test command: `.venv\Scripts\python.exe -m pytest -q tests/test_env.py tests/test_smoke.py`
- [x] A 10,000-row smoke command trained logistic regression, saved test predictions to `results/predictions/phase0_smoke.csv`, and appended a complete metric row to `results/metrics/runs.csv`.
- Original real-data smoke result: first 10,000 eligible raw flights, seed 42, AP 0.271634 vs 0.186 evaluation prevalence (0.1759 over the full January 1 sample), ROC-AUC 0.628294, F1 0 at the fixed 0.5 threshold, training 4.755 seconds, process peak working set 31.609 MB; 2,000 test predictions saved. Interpret as a pipeline smoke check, not a tuned model result.
- Full suite: `31 passed, 1 skipped`; the explicit SHAP check skips because Windows Application Control blocks the native scikit-learn DLL SHAP imports.
- Local fresh clone at 671493c on Windows, Python 3.14.3, clean requirements-lock.txt install and pip check passed. With the raw files supplied, rerunning smoke, crosswalk and data reproduced byte-identical predictions and both Parquet files. Both test suites passed 31 with 1 SHAP skip.
- The committed log contains one original smoke run. Repetitions with seed 42 are reproduction checks.
- [x] Fresh-clone gate passes end to end with raw-to-metrics processing and saved predictions.
- [ ] All collaborators can reproduce the run and understand the setup.
- **Gate:** close Phase 0 only after all required items are complete, especially the fresh-clone run and prediction persistence.

**Completion date:**  
**Evidence / notes:**

## Phase 1 — Data acquisition, audit, and chronological splits

**Goal:** Produce the cleaned Parquet data, audit evidence, leakage protection, and frozen chronological split file.  
**Status:** In progress. The 2015 Kaggle files are present locally; Parquet, a row-level split Parquet, source/artifact hashes, and the audit have been regenerated. Every processed row has a stable `FLIGHT_ID`; forbidden outcome columns and `TAIL_NUMBER` are excluded. BTS October airport normalization verified.

### Acquisition and provenance

- [x] Place `flights.csv`, `airlines.csv`, and `airports.csv` in `data/raw/`.
- [ ] Record/verify the actual dataset download date and license/use restrictions; source URL, local timestamps, file sizes, and SHA-256 hashes are in the audit, but the timestamp is not verified as the actual download date and license terms still need review.
- [x] Verify raw headers, encodings, row counts, and lookup-file headers/row counts; the exact file-version match still needs independent confirmation.
- [x] Keep source files excluded from Git and document the source and expected paths.

### Conversion and quality audit

- [x] Read the flights CSV and convert it to Parquet.
- [x] Read the generated Parquet back and verify row count and schema.
- [x] Compute missing counts per raw column.
- [x] Compute cancelled and diverted counts.
- [x] Compute duplicate-row count.
- [x] Compute monthly flight counts.
- [x] Record processed row count and delayed-class rate in `results/metrics/data_audit.md`.
- [ ] Review audit totals against dataset documentation or an independent source and investigate discrepancies.
- [x] Make audit outputs include enough provenance to reproduce which source files and pipeline/config generated them.

### Airport identifier audit — verified

- [x] Inspect airport values by month and identify numeric identifiers in the source.
- [x] Obtain an authoritative BTS airport lookup that maps the numeric airport IDs present in this file version to IATA/airport codes. Preserve the source and citation/date.
- [x] Test the mapping against both `ORIGIN_AIRPORT` and `DESTINATION_AIRPORT`, including months with string IATA values and months with numeric values.
- [x] Report mapped, unmapped, and null counts separately for each identifier format and each airport field.
- [x] List and resolve or explicitly document all unmapped values; do not silently treat numeric IDs as unmapped IATA codes.
- [x] Update the audit to state the final interpretation and mapping results.

### Target and leakage

- [x] Exclude cancelled flights and rows with missing departure delay.
- [x] Derive `IS_DELAYED` at the >= 15-minute threshold.
- [x] Define a code-level leakage blocklist and unit-test rejection of blocked columns in a model feature matrix.
- [x] Verify the full blocklist covers `DEPARTURE_TIME`, `DEPARTURE_DELAY`, `WHEELS_OFF`, `TAXI_OUT`, `AIR_TIME`, `ELAPSED_TIME`, `ARRIVAL_TIME`, `ARRIVAL_DELAY`, `TAXI_IN`, `WHEELS_ON`, all five delay-cause fields, `CANCELLED`, `CANCELLATION_REASON`, and `DIVERTED`.
- [x] Exclude `TAIL_NUMBER` from the persisted modeling table as planned.
- [x] Verify the persisted processed table retains only allowed schedule predictors, target, stable flight ID, and split labels; blocked post-outcome columns are removed.
- [ ] Recompute the delayed-flight rate after all data-quality and airport decisions are finalized.

### Frozen split

- [x] Create and persist a row-level month-based split assignment keyed by stable `FLIGHT_ID`.
- [x] January-June: TabTransformer training period (`train_transformer`).
- [x] July-August: GA candidate fitting period (`ga_fit`).
- [x] September: GA candidate scoring period (`ga_score`).
- [x] October: validation and threshold selection (`validation`).
- [x] November-December: untouched final test (`test`).
- [x] Record generated Parquet and row-level split Parquet size and SHA-256 hashes in the audit.
- [ ] Ensure downstream XGBoost training combines July-September without using October/November/December labels.
- [ ] Freeze the split after the airport mapping and target audit are approved; do not adjust it based on test results.
- [ ] Record and later discuss the single-year seasonal shift between training and winter test months.

### Phase 1 evidence and gate

- Pipeline: `data/processed/flights.parquet`, `data/processed/splits.parquet`, `results/metrics/data_audit.md`. The audit includes raw and generated-artifact hashes.
- Command: `.venv\Scripts\python.exe -m src.data`
- Tests: `.venv\Scripts\python.exe -m pytest -q -rs` including tests/test_real_data.py on the generated dataset.
- Last observed run: 5,819,079 raw rows; 5,729,195 processed rows; 89,884 cancelled; 0 duplicate rows; delayed rate 0.184232. Split assignments cover all 5,729,195 processed flights and are keyed by `FLIGHT_ID`.
- October 2015 BTS archive retrieved 2026-12-20 (see README and src/data/crosswalk.py). All 486,165 numeric origins and 486,165 numeric destinations mapped. 306 unique origin IDs and 307 destination IDs. Both fields retained 5,332,914 existing IATA values each, with zero nulls and zero unresolved values. All 483,711 retained October routes match BTS aggregate counts.
- Current generated artifact SHA-256 values are recorded in the audit: processed flights `6f4c387c98dfed8c9c94886b802be8b895705fddec4dab38cba712df9479dd89`; row-level splits `297ce34368f6a21075c56846f8621242b25f00f9c5522b73fbc2b4234c8ca009`.
- [x] The full-data integration test checks every saved airport, split and flight ID plus BTS route counts. Unit tests use fixtures.
- [ ] Numeric ID mapping and audit are complete and reviewed.
- [ ] Final processed Parquet, audit, leakage tests, and frozen split are accepted by the team and reproducible from the raw CSVs.
- **Gate:** close Phase 1 only when numeric airport identifiers are authoritatively resolved, the final leakage/split review passes, and the audit is reproducible.

**Completion date:**  
**Evidence / notes:**

## Phase 2 — Feature engineering

**Goal:** Create one leakage-safe, versioned feature table shared by every model.  
**Status:** Not started.

### Feature specification

- [ ] Define and document the exact feature schema and data types before computing features.
- [ ] Schedule categorical inputs: airline, origin, destination, flight number, month, day, day of week, scheduled departure, scheduled arrival, scheduled time, and distance, subject to the feature-type treatment below.
- [ ] Add derived time features: departure hour, arrival hour, weekend flag, US holiday flag, season, part of day, day of year, and sine/cosine encodings for cyclical hour.
- [ ] Add route features: origin-destination route, airline-route pair, and distance band.
- [ ] Add schedule-only congestion features: scheduled departures at origin/hour, scheduled arrivals at destination/hour, scheduled daily departures, and peak-hour flag.
- [ ] Add historical features for airline, origin, destination, and route: past delay rate and average past delay.
- [ ] Add rolling seven-day and 30-day delay-rate features.
- [ ] Ensure schedule congestion counts use only schedule information known at the day-ahead prediction cutoff.

### Historical features and leakage controls

- [ ] For a flight on day D, use only completed outcomes from dates strictly before D.
- [ ] Compute histories with shifted, expanding, or rolling windows by entity; never use full-dataset group means.
- [ ] Use smoothed rate `(delayed_count + m * overall_rate) / (flight_count + m)`, starting with `m = 20`; document any tuned value.
- [ ] Use the overall historical rate for unseen/sparse groups and define the fallback for average delay.
- [ ] For validation/test months, update histories only with outcomes observed through the previous day, mirroring deployment.
- [ ] Ensure same-day labels never enter same-day feature values.
- [ ] Fit category vocabularies, encoders, scalers, imputers, and any learned preprocessing on training periods only; reserve unknown-category handling.
- [ ] Build large aggregations using PySpark window/aggregation logic where practical; document any local Polars stages and avoid claiming distribution where none was used.

### Validation and outputs

- [ ] Write the feature table to Parquet with a version or reproducible config/hash.
- [ ] Add a hand-calculated historical-feature test for one flight and compare expected vs pipeline output.
- [ ] Add tests proving feature columns contain no leakage-blocked fields and no same-day/future history.
- [ ] Run a quick XGBoost model on 100,000 rows as an early feature sanity check, after verifying the local native library works.
- [ ] Record first average precision and the delayed-flight prevalence reference.
- **Gate:** one versioned feature table exists, feature/leakage/history checks pass, and the 100,000-row baseline produces a logged AP.

**Completion date:**  
**Evidence / notes:**

## Phase 3 — Baselines and evaluation harness

**Goal:** Implement one consistent, reusable evaluation path, then evaluate the classical baselines under matched chronological conditions.  
**Status:** Not started.

### Evaluation harness

- [ ] Implement a common interface that accepts a model, data partitions, and YAML config.
- [ ] On test predictions, report average precision, ROC-AUC, F1, precision, recall, and accuracy.
- [ ] Measure training time, inference time, predictions per second, and peak RAM with `psutil`.
- [ ] For PyTorch models, record peak GPU memory and clearly report if no GPU is used.
- [ ] Select the F1 decision threshold on October validation data and freeze it before November-December test evaluation.
- [ ] Save test probabilities and stable flight IDs for every model.
- [ ] Save confusion matrix and precision-recall curve for every model.
- [ ] Ensure test labels are accessed only for final evaluation and are never used to tune thresholds/configuration.
- [ ] Record model, config, seed, data size, periods, timings, peak memory, metrics, threshold, and prediction path in the run log.
- [ ] Add focused tests for metric calculations, threshold selection/freezing, prediction alignment, and saved-output schema.

### Baselines

- [ ] Majority-class optional sanity baseline; report why its accuracy is not informative by itself.
- [ ] Logistic Regression with one-hot or train-fit target encoding, scaled numerics, and class-balanced weights.
- [ ] Random Forest with ordinal/frequency categorical encoding; use a documented sample if resource limits require it.
- [ ] XGBoost baseline with ordinal encoding or native categoricals and `scale_pos_weight` based only on training class ratio.
- [ ] Start XGBoost at 300 trees, depth 6, learning rate 0.05, subsample 0.8, column sampling 0.8, histogram tree method.
- [ ] Apply a small, fair tuning budget with the same trial count/budget for every baseline; log every tried config.
- [ ] Train each baseline once on July-September (matched downstream training) and once on January-September (more-data comparison).
- [ ] Use October for validation/threshold selection and November-December as the fixed final test in both configurations.
- [ ] Produce a comparable results table and describe the difficulty of day-ahead prediction without aircraft previous-leg delay.
- **Gate:** results table contains Logistic Regression, Random Forest, and XGBoost for both training windows, with saved predictions and consistent metrics.

**Completion date:**  
**Evidence / notes:**

## Phase 4 — TabTransformer and embedding extraction

**Goal:** Train and evaluate a standalone TabTransformer on January-June, freeze it, and save reproducible embeddings for July-December.  
**Status:** Not started. Local PyTorch is CPU-only and CUDA is unavailable; use the approved Colab/Kaggle GPU environment if TabTransformer training requires GPU acceleration.

### Inputs and architecture

- [ ] Select categorical columns: airline, origin, destination, route, flight number, month, day of week, departure hour, and part of day; resolve any plan variation in categorical count before coding.
- [ ] Select numeric columns: distance, scheduled time, schedule congestion counts, historical rates, and cyclical time terms.
- [ ] Map rare categories (initially fewer than 20 training occurrences) to an unknown/rare token; test unseen categories.
- [ ] Fit category vocabularies and numeric normalization using training data only.
- [ ] Implement or adapt a cited TabTransformer: categorical embeddings of dimension 16, learned column embeddings, transformer encoder with 2 layers, 4 heads, dropout 0.1.
- [ ] Flatten contextual token outputs, concatenate normalized numeric features, and use an MLP probability head.
- [ ] Document final architecture, feature dimensions, parameter count, and any departures from this starting design.

### Training and standalone evaluation (M4)

- [ ] Train only on January-June; reserve the final June slice for early stopping.
- [ ] Start with a 100,000-row sample and verify decreasing loss and AP above the majority reference before scaling.
- [ ] Use class-weighted binary cross entropy, batch size 1,024, learning rate 0.001, maximum 15 epochs, early-stopping patience 3.
- [ ] Set and record seed(s), log epoch losses and validation AP, and retain the best checkpoint.
- [ ] Evaluate standalone TabTransformer predictions with the common harness and October-derived threshold.
- [ ] Save M4 probabilities/predictions, confusion matrix, PR curve, and metrics.

### Freeze and embeddings

- [ ] Load the best checkpoint and set evaluation mode before embedding extraction.
- [ ] Extract the flattened contextual representation immediately before the MLP head for every July-December flight.
- [ ] Save monthly embedding files in float16 under `data/embeddings/`, joined with stable IDs and required numeric features.
- [ ] Verify row counts, ID alignment, finite values, dtype, feature dimension, and reproducibility on reload.
- [ ] Save checkpoint hash, training duration, epochs, peak RAM/GPU memory, parameter count, and config/seed.
- [ ] Produce the loss curve for the report.
- [ ] Optional: PCA-reduced embedding comparison with the same final feature count as GA.
- **Gate:** frozen checkpoint, July-December monthly embeddings, M4 result, and loss curve all exist and are verified.

**Completion date:**  
**Evidence / notes:**

## Phase 5 — Core hybrid, genetic algorithm, and controls

**Goal:** Complete a usable TabTransformer -> XGBoost hybrid (M5) before attempting GA; then evaluate the GA extension and controls.  
**Status:** Not started.

### Step A — Core hybrid M5

- [ ] Join frozen embeddings with permitted numeric features for July-December.
- [ ] Train XGBoost on July-September, choose threshold on October, and test once on November-December.
- [ ] Use the same test flights, evaluation harness, and matching July-September XGBoost baseline from Phase 3.
- [ ] Save M5 predictions, metrics, timing/memory, PR curve, and confusion matrix.
- [ ] Compare M5 with the matched XGBoost baseline to measure whether embeddings help.
- **Checkpoint:** do not begin GA until M5 is a working saved model with test predictions.

### Step B — GA search

- [ ] Define a binary chromosome over candidate features (approximately 140, finalized from actual dimensions).
- [ ] Use fitness `validation AP - lambda * (selected_features / total_features)`; start `lambda = 0.02`.
- [ ] Fit candidates on July-August and score on September; use the planned 100,000-200,000-row sample if required for cost.
- [ ] Use a light fitness XGBoost (starting point: 100 trees, depth 4).
- [ ] Use DEAP or PyGAD with tournament selection, uniform/one-point crossover, bit-flip mutation, and elitism.
- [ ] Starting settings: population 20, 15 generations, crossover 0.8, per-gene mutation 0.02, elitism 2.
- [ ] Cache evaluated masks so duplicate chromosomes incur no repeat training.
- [ ] Benchmark one fitness evaluation, extrapolate population x generations cost, and shrink sample/model/population before launching an excessive search.
- [ ] Log seed, search config, evaluations/cache hits, best mask, selected feature count, best fitness by generation, elapsed time, and hardware.
- [ ] Retrain final XGBoost using all July-September data and only selected features; validate October; test November-December once.
- [ ] Save GA mask and all model predictions/metrics.

### Controls M6-M8

- [ ] M6: GA + XGBoost using original non-embedding features.
- [ ] M7: TabTransformer embeddings + random feature subsets of the same size as GA; run at least 10 random repetitions and report mean/spread.
- [ ] M8: TabTransformer + GA + XGBoost (FlightFormer-GA).
- [ ] Optional PCA control: reduce embeddings to the same size and compare XGBoost.
- [ ] Ensure M5, M6, M7, and M8 use comparable data partitions/classifier/evaluation settings.
- [ ] Note the limitation that individual embedding dimensions may not have independent semantic meaning; optional feature-group selection may be evaluated.
- **Gate:** M5 and M8 have saved test predictions; GA cost and best mask are recorded; controls use fair, documented comparisons.

**Completion date:**  
**Evidence / notes:**

## Phase 6 — Scalability experiments

**Goal:** Measure model quality and computational cost as training size increases while keeping the test set fixed.  
**Status:** Not started.

- [ ] Define nested training samples so every larger sample contains the smaller one.
- [ ] Minimum sizes: 100,000, 1,000,000, and full available training data; optionally add 500,000 and 2,000,000.
- [ ] Preserve chronological boundaries and the exact same November-December test set for all runs.
- [ ] Include at least the best baseline, M5, and M8.
- [ ] At each size, record training time, embedding extraction time, GA search time, peak RAM, peak GPU memory, inference time, predictions/second, selected feature count, AP, and F1.
- [ ] Report M8 end-to-end cost as TabTransformer training + extraction + GA + final XGBoost.
- [ ] Run every size/model at least three seeds; report mean and spread.
- [ ] Record hardware/runtime details for every run.
- [ ] Identify which stages run distributed on PySpark and which are single-machine; do not claim distributed model training unless it was actually run that way.
- [ ] Plot size vs training time, peak memory, AP, predictions/second, and selected feature count vs AP.
- [ ] Write a plain-language interpretation of each trend.
- **Gate:** complete scalability table, five plots, three-seed records, and written interpretation are present.

**Completion date:**  
**Evidence / notes:**

## Phase 7 — Sensitivity, SHAP, ablation, and significance

**Goal:** Provide the validation and statistical evidence needed to assess whether the hybrid helps, why it helps, and at what cost.  
**Status:** Not started. Pre-register/fix the main comparison before inspecting test results.

### Sensitivity

- [ ] Vary one parameter at a time; hold all others fixed and document the baseline configuration.
- [ ] Priority GA mutation rates: 0.01, 0.02, 0.05, 0.10.
- [ ] Priority feature penalties lambda: 0, 0.01, 0.02, 0.05, 0.10.
- [ ] Priority embedding dimensions: 8, 16, 32.
- [ ] Use at least three seeds per setting and report mean and spread.
- [ ] Plot mutation rate vs AP; lambda vs selected feature count and AP; embedding dimension vs F1.
- [ ] If time permits, test population sizes 10, 20, 30, 40 and transformer layers 1, 2, 4; plot population size vs runtime.
- [ ] Explain whether each trend shows a stable plateau, improvement, or degradation.

### SHAP explainability

- [ ] Run TreeSHAP on the plain XGBoost baseline with a manageable sample of a few thousand test flights.
- [ ] Produce a summary plot, global importance bar chart, one or two dependence plots, and one waterfall plot.
- [ ] Run TreeSHAP on final hybrid XGBoost and group embedding dimensions by source column for presentation.
- [ ] Explain that attention mixes information across input columns and embedding-dimension SHAP values are not raw-feature effects.
- [ ] Optional/plan analysis: shuffle one raw input, rerun the full transformer+XGBoost pipeline, and measure AP drop; record the very high computation cost before deciding whether feasible.

### Ablation

- [ ] Report a common metrics table for baseline XGBoost, TabTransformer alone, GA + XGBoost, TabTransformer + XGBoost, TabTransformer + random subset + XGBoost, and FlightFormer-GA.
- [ ] Include AP, F1, recall, selected feature count, and total time for each variant.
- [ ] Run at least 10 random-subset repetitions and report mean and spread.
- [ ] Keep data periods, classifier settings, and test flights consistent across variants.

### Statistical significance

- [ ] Fix the primary comparison as FlightFormer-GA vs matched XGBoost baseline on AP before examining test results.
- [ ] Use the exact same final test flights and saved probabilities for both models.
- [ ] Implement paired block bootstrap by whole day, with at least 1,000 resamples.
- [ ] Report AP difference, 95% confidence interval, p-value, significance level 0.05, effect size, and operational relevance.
- [ ] Report mean and standard deviation across seeds for the main models.
- [ ] Add McNemar test on thresholded predictions as a secondary analysis.
- [ ] Report negative or non-significant results honestly; do not tune against the test set.
- **Gate:** sensitivity, SHAP, ablation, and significance outputs each have a reproducible artifact and concise interpretation.

**Completion date:**  
**Evidence / notes:**

## Phase 8 — Report, code package, and poster

**Goal:** Turn verified experiments into a reproducible report, code release/package, and presentation. Draft sections as their evidence becomes available, not only at the end.  
**Status:** Not started.

### Report draft and content

- [ ] Use the IEEE conference template required by the course.
- [ ] Abstract: FlightFormer-GA problem, method, main measured result, and honest conclusion.
- [ ] Introduction: delay-prediction task, Big Data context, motivation for TabTransformer.
- [ ] Related work: TabTransformer; considered emerging methods (GNN, DeepFM, TFT, SNN, River); XGBoost, Random Forest, Logistic Regression.
- [ ] Proposed method: architecture diagram, GA-over-embeddings rationale, and exact implementation changes.
- [ ] Dataset/preprocessing: source, counts, target, leakage blocklist, chronological split, and final feature set.
- [ ] Implementation: libraries, hardware, runtime, hyperparameters, configs, and seeds.
- [ ] Baselines/metrics: models, imbalance handling, threshold selection, and why AP is primary.
- [ ] Results: main table, PR curves, confusion matrices, and scalability plots.
- [ ] Validation: sensitivity, SHAP, ablation, and significance findings.
- [ ] Discussion: what worked/didn't, cost vs gain, limitations including 2015 data, single-year seasonal shift, and schedule-only prediction cutoff.
- [ ] Conclusion/future work based only on observed results.
- [ ] References: include only papers and sources team members have opened and verified; check TabTransformer (Huang et al., 2020) and tree-vs-deep benchmark (Grinsztajn et al., 2022) before citing.
- [ ] Student contribution statement: agree honestly as a team on AI assistance range and ensure every member can explain the work.
- [ ] Obtain a full end-to-end read from someone who did not write the draft.

### Diagram and reproducible code package

- [ ] Draw: data -> cleaning/features -> chronological split -> TabTransformer -> frozen embeddings -> GA mask -> XGBoost -> probability -> evaluation/SHAP.
- [ ] Include source/dataset acquisition instructions, environment manifest, configs, seeds, and one command for each reproducible phase.
- [ ] Ensure raw data is distributed only if allowed; otherwise document acquisition and expected paths.
- [ ] Add instructions to reproduce the main results table from saved predictions.
- [ ] Test the instructions from a fresh clone without relying on ignored local files or undeclared environment state.
- [ ] Ensure generated model results, configs, predictions, and plots are versioned or archived as appropriate while large/private raw data stays excluded.

### Poster and presentation

- [ ] Include architecture diagram, main results table, ablation result, and one scalability plot.
- [ ] Write a three-sentence takeaway.
- [ ] Rehearse a two-minute explanation that every member can deliver.
- [ ] Prepare for poster week 14 and confirm the course schedule.
- **Gate:** complete report draft reviewed, fresh-clone reproduction succeeds, contribution statement agreed, and poster/presentation materials are ready.

**Completion date:**  
**Evidence / notes:**

## Risks and fallback decisions

| Risk | Early signal | Response |
|---|---|---|
| Deadline passed or near | No instructor response or deadline within two weeks | Confirm late submission; use compressed schedule; protect core hybrid and required validation first |
| Hidden leakage | Suspiciously high metrics | Audit blocklist and recompute histories using strict previous-day shift |
| Modest AP | Baseline only slightly above delayed-class prevalence | Report honestly; schedule-only day-ahead prediction is inherently limited |
| GA too slow | One fitness evaluation takes more than a few minutes | Reduce sample/classifier/population, cache masks; prioritize core hybrid if still too slow |
| Hybrid does not beat XGBoost | M5/M8 AP equal or below matched baseline | Report result; examine ablation, feature reduction, recall, and cost without test-set tuning |
| Memory exhaustion | Embedding/RF job crashes | Float16 monthly embeddings, chunked reads, Parquet/Polars, documented samples |
| Winter test shift | November-December metrics drop | State single-year seasonal limitation; consider second year only if available and approved |
| Unverifiable citations | Missing author/venue or inaccessible source | Drop the citation |
| Team cannot explain code | Member cannot explain a component | Rotate explanation sessions and review AI-assisted code as a team |

**Priority if time becomes constrained:** leakage-free baseline -> complete core hybrid -> four Phase 7 analyses -> GA extras -> complete, honest report.