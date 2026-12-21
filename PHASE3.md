# Phase 3 baseline results

Completed December 22, 2026. The test set contains 934,540 November and December 2015 flights, including 167,544 delayed departures (17.93%). Always predicting the majority class gives 82.07% accuracy, zero delayed-class recall and zero F1. A constant ranking gives AP 0.17928. These comparisons explain why accuracy alone is misleading.

## One fixed test cohort

| Model | Training window | Rows fit | October threshold | AP | ROC-AUC | F1 | Recall | Precision | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Jul-Sep | 1,484,267 | .4214 | .2677 | .6419 | .3352 | .4408 | .2704 | .6865 |
| Random Forest | Jul-Sep | 100,000 | .3589 | .2724 | .6520 | .3617 | .6453 | .2513 | .5916 |
| XGBoost | Jul-Sep | 1,484,267 | .3974 | .2789 | .6571 | .3624 | .6435 | .2522 | .5941 |
| Logistic Regression | Jan-Sep | 4,310,944 | .3936 | .3047 | .6699 | .3645 | .7371 | .2421 | .5393 |
| Random Forest | Jan-Sep | 100,000 | .3520 | .3061 | .6668 | .3629 | .7206 | .2426 | .5465 |
| XGBoost | Jan-Sep | 4,310,944 | .4069 | .3079 | .6722 | .3704 | .6618 | .2572 | .5966 |

See the [full table](results/tables/baselines.csv) for confusion counts, training and inference times, throughput, memory and file paths. [All six precision-recall curves and confusion matrices](results/figures/phase3) use probabilities and decisions from the saved predictions.

**The matched reference for M5 and M8 is July-September XGBoost, AP 0.278900.** Keep this comparator even though extended XGBoost had the highest AP. The primary M8 comparison was recorded in the [frozen registry](results/metrics/phase3/frozen.json) before test scoring. No significance claim is made from these single-seed results.

Extended XGBoost identified 110,884 delays but raised 320,298 false alarms and missed 56,660 delays. The F1 threshold favors recall at the expense of many false alarms. The model has schedule and lagged patterns but lacks real-time weather and previous-leg information. All three extended configurations had higher AP than their matched versions. Differences in seasonal coverage, training size and sampling prevent attributing this solely to more data. Even the strongest AP exceeded extended Random Forest by just 0.00182.

![Extended XGBoost precision-recall curve and confusion matrix](results/figures/phase3/xgboost_extended.png)

## Method and limits

- [Configuration](configs/baselines.yaml) uses seed 42 and the versioned Phase 2 table. Its schedule and publication assumptions still apply. Every model uses the same 43 predictors. Vocabularies and median imputation are fitted separately within each training cohort. Zero is reserved for unknown categories. Class weighting means scores need not be calibrated probabilities.
- Each model and window had two configurations tried on the same 100,000-row uniform sample without replacement within that window. We ranked by AP on all 483,711 October flights, refit the winning configuration, and maximized delayed-class F1 on October, choosing the lowest threshold in a tie. October scores are used for selection. They are not independent performance estimates.
- Logistic Regression uses stochastic optimization of binary log loss with L2 regularization, sparse one-hot categories, scaled numerics, inverse-class-frequency weights, three shuffled epochs and averaged coefficients. Both selected alpha 0.0001.
- Random Forest uses ordinal codes, balanced weights and 100 trees. Both selected depth 14 and minimum leaf size 10. With about 3 GB free during setup, the final forest fit retained the 100,000-row sample. Its runtime and model quality should be interpreted at this smaller size.
- XGBoost uses ordinal codes and training negatives divided by positives as scale_pos_weight. Both windows selected depth 4 over depth 6. Both used 300 histogram rounds, eta 0.05, subsample 0.8 and column sampling 0.8.
- All runs used CPU. Training duration is final estimator fitting. Preprocessing, tuning, and validation durations are separate in the JSON records. Inference includes encoding and prediction, excluding file reads and scoring. RAM is the higher process peak working set across selection/refitting and scoring, in MiB. GPU memory is inapplicable. Flags are probability >= the stored full-precision threshold.
- The first extended logistic run was interrupted before its final record. It was restarted with the same seed and configurations. Only completed records are reported. All six settings and thresholds were frozen before test inference. Each model scored the fixed test cohort once. Use saved predictions for all subsequent analyses.

## Reproduction

From the project root, with the six local test Parquet files present, rebuild and verify the report without loading a model or recomputing predictions.

    .venv\Scripts\python.exe -m src.report_baselines

The prediction files under results/predictions/phase3 and checkpoints under data/phase3 are local and excluded from Git. Preserve those folders with the tracked registry and metrics. Do not load untrusted checkpoints. For a fresh independent reproduction use a separate workspace with the same Phase 1 and 2 inputs, source, configs and environment, and empty Phase 3 output folders. The tracked reference records in results/metrics/phase3 must remain in the original workspace. Use a fresh results/metrics/runs.csv with the original header or create it through the smoke run before generating the report.

    $env:POLARS_MAX_THREADS='4'
    $env:OPENBLAS_NUM_THREADS='1'
    $env:OMP_NUM_THREADS='6'
    foreach ($model in 'xgboost','logistic','forest') {
        foreach ($window in 'matched','extended') {
            .\.venv\Scripts\python.exe -m src.train_baselines $model $window
            if ($LASTEXITCODE) { throw 'Training failed' }
        }
    }
    .\.venv\Scripts\python.exe -m src.evaluate_baseline freeze
    if ($LASTEXITCODE) { throw 'Freeze failed' }
    foreach ($model in 'xgboost','logistic','forest') {
        foreach ($window in 'matched','extended') {
            .\.venv\Scripts\python.exe -m src.evaluate_baseline "${model}_${window}"
            if ($LASTEXITCODE) { throw 'Evaluation failed' }
        }
    }
    .\.venv\Scripts\python.exe -m src.report_baselines
