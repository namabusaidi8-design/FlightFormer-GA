# Corrected two-hour results

**These replace `FINAL_RESULTS.md` and `TWO_HOUR_RESULTS.md`, whose scores were inflated by a leak.**

Main experiment: predicting delays two hours before departure. It became the main experiment on 26 December 2026, after the day-ahead study and earlier
two-hour rounds had been run. The day-ahead study is kept unchanged as the original experiment, and its scores are not comparable with these.

## The leak and the fix

The data records the aircraft that flew, not the one planned. In 2.5% of November-December flights that aircraft could not have been the planned one:
its previous flight was scheduled to end less than 25 minutes before this departure, or after it. 69% of those flights were delayed, against
16.6% of the rest, so a late swap gave the answer away. The corrected models never train on those flights, and their aircraft inputs are hidden when scoring.
Swaps that leave a plausible schedule cannot be detected, so some leakage may remain. The model without aircraft inputs is the lower bound.

## Main result: unseen data, January-March 2016 (1,325,617 flights)

No model, feature or threshold used 2016 data. The plan was written first (`VALIDATION_PLAN_2016.md`, amended three times, each time before the
data was opened), and every model was scored once. 16.1% of these flights were delayed, so always predicting "on time" gives 83.9% accuracy.

| Model | AP | ROC-AUC | Precision | Recall | F1 | Accuracy | AP without suspect flights |
|---|---|---|---|---|---|---|---|
| XGBoost | 61.97% | 82.97% | 53.84% | 57.37% | 55.55% | 85.24% | 61.14% |
| LightGBM | 62.02% | 83.00% | 53.44% | 57.95% | 55.60% | 85.12% | 61.20% |
| XGBoost + GA | 61.55% | 82.72% | 52.35% | 58.30% | 55.17% | 84.77% | 60.76% |
| XGBoost + sequence columns | 62.64% | 83.29% | 54.12% | 58.43% | 56.19% | 85.35% | 61.62% |
| FT-Transformer (temporal attention) | 62.64% | 83.22% | 50.71% | 61.49% | 55.58% | 84.20% | 61.67% |
| Transformer + XGBoost (stacked) | 62.54% | 83.15% | 46.76% | 65.41% | 54.53% | 82.47% | 61.72% |
| FlightFormer-GA (stacked + GA) | 62.18% | 82.85% | 46.14% | 65.39% | 54.10% | 82.16% | 61.39% |
| FlightFormer-GA without temporal attention | 61.67% | 82.68% | 48.22% | 62.67% | 54.50% | 83.18% | 60.93% |
| FlightFormer-GA + Transformer | 62.71% | 83.27% | 49.94% | 62.54% | 55.53% | 83.90% | 61.83% |
| **Fusion: XGBoost + sequences, averaged with Transformer** | 63.12% | 83.55% | 53.79% | 59.44% | 56.48% | 85.27% | 62.09% |
| XGBoost without aircraft inputs | 41.00% | 73.68% | 31.30% | 59.71% | 41.07% | 72.46% | 39.76% |

- **Fusion is the best model**, with 63.12% AP (95% interval 60.8% to 65.2%). It beats both of its parts on AP and F1.
- **Planned primary comparison:** FlightFormer-GA is ahead of XGBoost by 0.20 AP points. This is statistically clear but very small, and its F1 is 1.4 points lower.
- **The order of the main models matches November-December 2015.** Scores are lower partly because fewer 2016 flights were delayed.

| Comparison | AP difference (95% interval) | p | Adjusted p | F1 difference (95% interval) | p | Adjusted p |
|---|---|---|---|---|---|---|
| FlightFormer-GA vs XGBoost | +0.20 (+0.10 to +0.31) | <0.001 | 0.002 | -1.45 (-1.78 to -1.20) | <0.001 | 0.002 |
| FlightFormer-GA vs LightGBM | +0.15 (+0.02 to +0.26) | 0.008 | 0.016 | -1.50 (-1.87 to -1.26) | <0.001 | 0.002 |
| FlightFormer-GA vs XGBoost + GA | +0.63 (+0.50 to +0.78) | <0.001 | 0.002 | -1.07 (-1.35 to -0.77) | <0.001 | 0.002 |
| FlightFormer-GA vs Transformer + XGBoost | -0.36 (-0.49 to -0.27) | <0.001 | 0.002 | -0.43 (-0.66 to -0.28) | <0.001 | 0.002 |
| FlightFormer-GA vs FlightFormer-GA without temporal attention | +0.51 (+0.45 to +0.60) | <0.001 | 0.002 | -0.40 (-0.50 to -0.30) | <0.001 | 0.002 |
| FlightFormer-GA vs FT-Transformer | -0.47 (-0.67 to -0.30) | <0.001 | 0.002 | -1.48 (-1.73 to -1.32) | <0.001 | 0.002 |
| FlightFormer-GA + Transformer vs FT-Transformer | +0.07 (-0.04 to +0.15) | 0.157 | 0.157 | -0.05 (-0.17 to +0.02) | 0.282 | 0.282 |
| FlightFormer-GA + Transformer vs FlightFormer-GA | +0.53 (+0.45 to +0.63) | <0.001 | 0.002 | +1.43 (+1.31 to +1.60) | <0.001 | 0.002 |
| FlightFormer-GA vs XGBoost + sequence columns | -0.46 (-0.58 to -0.34) | <0.001 | 0.002 | -2.09 (-2.38 to -1.86) | <0.001 | 0.002 |
| Fusion vs XGBoost + sequence columns | +0.48 (+0.39 to +0.59) | <0.001 | 0.002 | +0.29 (+0.15 to +0.42) | <0.001 | 0.002 |
| Fusion vs FT-Transformer | +0.47 (+0.38 to +0.55) | <0.001 | 0.002 | +0.89 (+0.75 to +1.04) | <0.001 | 0.002 |
| Fusion vs FlightFormer-GA | +0.94 (+0.81 to +1.09) | <0.001 | 0.002 | +2.37 (+2.18 to +2.65) | <0.001 | 0.002 |

Confusion matrix for the fusion model (thresholds fixed on October 2015):

| Threshold | Delays caught | Missed | False alarms | Correct on-time | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|
| Best F1 | 126,679 | 86,428 | 108,829 | 1,003,681 | 53.8% | 59.4% | 56.5% | 85.3% |
| Recall-focused | 170,972 | 42,135 | 344,558 | 767,952 | 33.2% | 80.2% | 46.9% | 70.8% |
| Most accurate | 79,550 | 133,557 | 23,724 | 1,088,786 | 77.0% | 37.3% | 50.3% | 88.1% |

AP by month:

| Month | XGBoost | XGBoost + sequence columns | FT-Transformer | FlightFormer-GA | Fusion |
|---|---|---|---|---|---|
| January 2016 | 60.31% | 61.00% | 61.02% | 60.36% | 61.54% |
| February 2016 | 61.42% | 62.11% | 62.30% | 61.74% | 62.66% |
| March 2016 | 63.86% | 64.49% | 64.29% | 64.12% | 64.83% |

## Results on November-December 2015 (934,540 flights)

| Model | AP | ROC-AUC | Precision | Recall | F1 | Accuracy | AP without suspect flights |
|---|---|---|---|---|---|---|---|
| XGBoost | 65.63% | 83.74% | 56.53% | 60.41% | 58.41% | 84.57% | 64.63% |
| LightGBM | 65.65% | 83.74% | 56.05% | 60.99% | 58.41% | 84.43% | 64.67% |
| XGBoost + GA | 65.23% | 83.48% | 54.23% | 61.95% | 57.83% | 83.81% | 64.30% |
| XGBoost + sequence columns | 66.17% | 84.02% | 56.04% | 61.68% | 58.72% | 84.46% | 65.05% |
| FT-Transformer (temporal attention) | 65.96% | 83.90% | 56.16% | 61.11% | 58.53% | 84.47% | 64.98% |
| Transformer + XGBoost (stacked) | 65.88% | 83.84% | 51.75% | 65.45% | 57.80% | 82.87% | 64.99% |
| FlightFormer-GA (stacked + GA) | 65.64% | 83.64% | 51.29% | 65.31% | 57.46% | 82.66% | 64.81% |
| FlightFormer-GA without temporal attention | 65.19% | 83.44% | 53.35% | 62.51% | 57.56% | 83.48% | 64.38% |
| FlightFormer-GA + Transformer | 66.11% | 84.00% | 55.38% | 62.19% | 58.59% | 84.24% | 65.19% |
| **Fusion: XGBoost + sequences, averaged with Transformer** | 66.52% | 84.25% | 57.47% | 60.85% | 59.11% | 84.91% | 65.44% |
| XGBoost without aircraft inputs | 45.87% | 75.07% | 34.06% | 64.03% | 44.47% | 71.33% | 44.16% |

Classifiers use seed 42. Thresholds were fixed on October. This period was used in earlier rounds, so treat it as **exploratory**. Always predicting "on time" gives 82.1% accuracy.

## Statistical tests

Flights on nearby days are dependent, so whole seven-day blocks were resampled 5,000 times. Adjusted p-values use Holm's method across all twelve comparisons.

| Comparison | AP difference (95% interval) | p | Adjusted p | F1 difference (95% interval) | p | Adjusted p |
|---|---|---|---|---|---|---|
| FlightFormer-GA vs XGBoost | +0.02 (-0.15 to +0.30) | 0.862 | 1.000 | -0.95 (-1.28 to -0.19) | <0.001 | 0.004 |
| FlightFormer-GA vs LightGBM | -0.00 (-0.17 to +0.26) | 0.999 | 1.000 | -0.96 (-1.21 to -0.31) | <0.001 | 0.002 |
| FlightFormer-GA vs XGBoost + GA | +0.42 (+0.25 to +0.74) | 0.003 | 0.010 | -0.38 (-0.59 to +0.15) | 0.046 | 0.137 |
| FlightFormer-GA vs Transformer + XGBoost | -0.23 (-0.44 to -0.10) | 0.009 | 0.028 | -0.34 (-0.59 to -0.13) | 0.004 | 0.014 |
| FlightFormer-GA vs FlightFormer-GA without temporal attention | +0.46 (+0.36 to +0.67) | <0.001 | 0.002 | -0.11 (-0.28 to +0.36) | 0.532 | 0.532 |
| FlightFormer-GA vs FT-Transformer | -0.31 (-0.49 to -0.17) | <0.001 | 0.002 | -1.07 (-1.28 to -0.62) | <0.001 | 0.002 |
| FlightFormer-GA + Transformer vs FT-Transformer | +0.15 (+0.06 to +0.24) | 0.001 | 0.006 | +0.06 (-0.02 to +0.17) | 0.241 | 0.482 |
| FlightFormer-GA + Transformer vs FlightFormer-GA | +0.46 (+0.40 to +0.56) | <0.001 | 0.002 | +1.13 (+0.71 to +1.30) | <0.001 | 0.002 |
| FlightFormer-GA vs XGBoost + sequence columns | -0.53 (-0.73 to -0.34) | <0.001 | 0.002 | -1.27 (-1.50 to -0.72) | <0.001 | 0.002 |
| Fusion vs XGBoost + sequence columns | +0.35 (+0.26 to +0.50) | <0.001 | 0.002 | +0.39 (+0.24 to +0.47) | <0.001 | 0.002 |
| Fusion vs FT-Transformer | +0.56 (+0.45 to +0.65) | <0.001 | 0.002 | +0.58 (+0.43 to +0.68) | <0.001 | 0.002 |
| Fusion vs FlightFormer-GA | +0.87 (+0.74 to +1.06) | <0.001 | 0.002 | +1.66 (+1.10 to +1.89) | <0.001 | 0.002 |

## Why combine the Transformer and XGBoost? (November-December counts)

- **Stacking (FlightFormer-GA) does not help.** It is level with XGBoost on AP and lower on F1.
- **Averaging the two does help.** The fusion model beats both of its parts on AP and F1.
- **The reason:** they make partly different mistakes. At their best-F1 thresholds both catch 96,490 delays, XGBoost alone catches 6,851 more and the Transformer alone 5,901 more.

## Ablation (AP, November-December)

| Removed | From | To | Change in points |
|---|---|---|---|
| Temporal attention | FlightFormer-GA 65.64% | 65.19% | -0.46 |
| Transformer outputs | FlightFormer-GA 65.64% | 65.23% (GA rerun) | -0.42 |
| GA | FlightFormer-GA 65.64% | 65.88% | +0.23 |
| Transformer | Fusion 66.52% | 66.17% | -0.35 |
| All aircraft inputs | XGBoost 65.63% | 45.87% | -19.76 |

Removing the GA *improves* AP slightly. Its benefit is size: 46 inputs instead of 106 and roughly half the training time.
Five random selections of the same size averaged 65.83% AP, and 4 of the 5 beat the GA, so there is no evidence that the GA selects better inputs.
Giving XGBoost the same earlier-flight information as plain columns works better than stacking, so much of temporal attention's value is the information it sees.

## Confusion matrix for the fusion model

| Threshold | Delays caught | Missed | False alarms | Correct on-time | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|
| Best F1 | 101,945 | 65,599 | 75,432 | 691,564 | 57.5% | 60.8% | 59.1% | 84.9% |
| Recall-focused | 135,880 | 31,664 | 236,524 | 530,472 | 36.5% | 81.1% | 50.3% | 71.3% |
| Most accurate | 65,763 | 101,781 | 16,539 | 750,457 | 79.9% | 39.3% | 52.6% | 87.3% |

## What drives the predictions (SHAP, 8,000 October flights)

| Rank | XGBoost + sequences (half of the fusion model) | FlightFormer-GA |
|---|---|---|
| 1 | CHAIN_CARRIED_DELAY (0.479) | T_LATE15 (0.416, higher = more delay) |
| 2 | CHAIN_LAST_DELAY (0.175, higher = more delay) | CHAIN_CARRIED_DELAY (0.281) |
| 3 | LEG1_KNOWN_DELAY (0.126, higher = more delay) | T_MINUTES (0.173, higher = more delay) |
| 4 | FLIGHT_RATE_28D (0.113, higher = more delay) | CHAIN_LAST_DELAY (0.109, higher = more delay) |
| 5 | CARRIER_MEAN_3H (0.098, higher = more delay) | MONTH_COS (0.107) |
| 6 | LEG1_GROUND_TIME (0.088, higher = less delay) | INBOUND_DEP_DELAY (0.094, higher = more delay) |
| 7 | FLIGHT_RATE (0.085, higher = more delay) | ROUTE_RATE_30D (0.090, higher = more delay) |
| 8 | ORIGIN_ARR_MEAN_120 (0.077, higher = more delay) | FLIGHT_RATE (0.073, higher = more delay) |
| 9 | CARRIER_ORIGIN_OVERDUE_SHARE (0.075, higher = more delay) | ORIGIN_OVERDUE_SHARE (0.064, higher = more delay) |
| 10 | SYSTEM_OVERDUE_SHARE (0.067, higher = more delay) | SCHEDULED_DEPARTURE (0.057, higher = less delay) |

The delay carried over from the aircraft's earlier flights matters most. SHAP describes the model, not causes.

## Sensitivity

**Training size** (October AP, corrected data)

| Training flights | XGBoost | Transformer + XGBoost | FlightFormer-GA |
|---|---|---|---|
| 250,000 | 53.05% | 54.60% | 54.87% |
| 1,000,000 | 54.33% | 55.41% | 55.36% |
| 2,500,000 | 54.65% | 55.62% | 55.60% |
| 4,129,737 | 54.94% | 55.78% | 55.80% |

The Transformer behind the hybrids was always trained on the full data, so their small-sample scores are flattering.

**GA settings** (one change at a time from population 12, 8 generations; 600,000 training flights, corrected data)

| Change | Inputs kept | October AP |
|---|---|---|
| base | 51 | 55.24% |
| population 24 | 45 | 55.46% |
| generations 16 | 51 | 55.24% |
| mutation 0.01 | 47 | 55.27% |
| mutation 0.15 | 49 | 55.54% |
| crossover 0.9 | 47 | 55.21% |
| size penalty 0 | 51 | 55.33% |
| size penalty 0.02 | 42 | 55.24% |

**Transformer settings** (July AP on a 500,000-flight sample, run *before* the leak was fixed, so use them only to compare settings)

| Dimension | Layers | Heads | Dropout | Learning rate | FT tokens | Temporal | July AP |
|---|---|---|---|---|---|---|---|
| 32 | 3 | 4 | 0.1 | 0.002 | no | no | 67.85% |
| 32 | 3 | 4 | 0.1 | 0.002 | yes | no | 68.26% |
| 32 | 3 | 4 | 0.1 | 0.001 | yes | no | 67.94% |
| 32 | 3 | 4 | 0.1 | 0.004 | yes | no | 68.50% |
| 32 | 3 | 4 | 0.0 | 0.004 | yes | no | 68.58% |
| 32 | 3 | 4 | 0.2 | 0.004 | yes | no | 68.36% |
| 32 | 2 | 4 | 0.0 | 0.004 | yes | no | 68.73% |
| 32 | 4 | 4 | 0.0 | 0.004 | yes | no | 68.68% |
| 32 | 2 | 8 | 0.0 | 0.004 | yes | no | 68.70% |
| 64 | 2 | 4 | 0.0 | 0.004 | yes | no | 68.71% |
| 32 | 2 | 4 | 0.0 | 0.004 | yes | yes | 70.41% |

The temporal row overstates its value, because that input carried most of the leak.

## Scalability (2 CPU cores, one process per measurement)

| Training flights | Model | Training time | Scoring 200,000 flights | Peak memory |
|---|---|---|---|---|
| 250,000 | XGBoost | 21 s | 0.6 s | 631 MiB |
| 250,000 | LightGBM | 34 s | 5.3 s | 792 MiB |
| 250,000 | Transformer + XGBoost | 20 s | 0.6 s | 567 MiB |
| 250,000 | FlightFormer-GA | 10 s | 0.5 s | 414 MiB |
| 250,000 | FT-Transformer | 89 s (est.) | 13.6 s | 1,551 MiB |
| 1,000,000 | XGBoost | 74 s | 0.6 s | 670 MiB |
| 1,000,000 | LightGBM | 115 s | 3.9 s | 1,164 MiB |
| 1,000,000 | Transformer + XGBoost | 70 s | 0.8 s | 686 MiB |
| 1,000,000 | FlightFormer-GA | 41 s | 0.7 s | 453 MiB |
| 1,000,000 | FT-Transformer | 410 s (est.) | 19.5 s | 1,482 MiB |
| 2,500,000 | XGBoost | 187 s | 0.8 s | 1,108 MiB |
| 2,500,000 | LightGBM | 244 s | 4.3 s | 2,056 MiB |
| 2,500,000 | Transformer + XGBoost | 182 s | 0.6 s | 1,174 MiB |
| 2,500,000 | FlightFormer-GA | 101 s | 0.6 s | 682 MiB |
| 2,500,000 | FT-Transformer | 1,037 s (est.) | 14.4 s | 1,549 MiB |
| 4,262,403 | XGBoost | 356 s | 0.8 s | 1,498 MiB |
| 4,262,403 | LightGBM | 410 s | 4.9 s | 3,099 MiB |
| 4,262,403 | Transformer + XGBoost | 365 s | 1.1 s | 1,654 MiB |
| 4,262,403 | FlightFormer-GA | 194 s | 0.7 s | 931 MiB |
| 4,262,403 | FT-Transformer | 1,645 s (est.) | 16.0 s | 1,499 MiB |

Measured before the leak fix, with the same number of inputs and settings. Transformer times are extrapolated from 200 steps. Hybrid times exclude the Transformer they depend on.

## Limitations

- Swaps with a plausible schedule cannot be found in this data, and publication times are unknown.
- Weather is not included.
- The Transformer uses one seed. Three seeds of each main XGBoost model gave AP within 0.2 points.
- XGBoost and LightGBM use sensible fixed settings. Optuna did not improve XGBoost on October in the earlier round.
