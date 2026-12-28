# FlightFormer-Fusion: results of the earlier version

**The final model is in `RICHER_INPUTS_RESULTS.md`.** It is the same hybrid with weather and richer inputs. This page keeps the earlier version, the leak that was fixed, and all tests done on the way.

**These replace `FINAL_RESULTS.md` and `TWO_HOUR_RESULTS.md`, whose scores were inflated by a leak.**

**Proposed hybrid:** FlightFormer-Fusion averages, in log-odds, a temporal FT-Transformer and an XGBoost that receives the same flight sequences as plain columns.
FlightFormer-GA, the original design, is kept as a comparison.

Main experiment: predicting delays two hours before departure. It became the main experiment on 26 December 2026, after the day-ahead study and earlier
two-hour rounds had been run. The day-ahead study is kept unchanged as the original experiment, and its scores are not comparable with these.

## The leak and the fix

The data records the aircraft that flew, not the one planned. In 2.5% of November-December flights that aircraft could not have been the planned one:
its previous flight was scheduled to end less than 25 minutes before this departure, or after it. 69% of those flights were delayed, against
16.6% of the rest, so a late swap gave the answer away. The corrected models never train on those flights, and their aircraft inputs are hidden when scoring.
Swaps that leave a plausible schedule cannot be detected, so some leakage may remain. The model without aircraft inputs is the lower bound.

## Third unseen test: July-September 2016

1,437,963 flights, 19.16% delayed. Scored once under `VALIDATION_PLAN_JUL_SEP_2016.md`, which was committed before these files were opened. Models, routing rules and thresholds were frozen on 2015 data.

| Model | Flights sent to the Transformer | AP | ROC-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|---|
| XGBoost | 0% | 67.60% | 84.13% | 53.48% | 66.27% | 59.19% | 82.49% |
| LightGBM | 0% | 67.67% | 84.15% | 53.28% | 66.68% | 59.23% | 82.41% |
| XGBoost + sequences | 0% | 68.13% | 84.44% | 53.93% | 66.86% | 59.70% | 82.71% |
| FT-Transformer | 100% | 68.37% | 84.46% | 52.68% | 68.08% | 59.40% | 82.17% |
| FlightFormer-GA | 100% | 68.26% | 84.41% | 50.65% | 69.83% | 58.72% | 81.18% |
| **FlightFormer-Fusion** | 100% | 68.68% | 84.71% | 54.51% | 66.99% | 60.11% | 82.96% |
| Selective Fusion, score bands, 50% budget | 66.86% | 68.67% | 84.67% | 54.51% | 66.99% | 60.11% | 82.96% |
| Selective Fusion, score bands, 10% budget | 20.54% | 68.51% | 84.51% | 54.45% | 66.44% | 59.85% | 82.92% |
| Selective Fusion, distance rule, 50% budget | 61.73% | 68.56% | 84.67% | 54.51% | 66.99% | 60.11% | 82.96% |
| Selective Fusion, distance rule, 10% budget | 15.19% | 68.26% | 84.50% | 54.54% | 66.95% | 60.11% | 82.97% |

Always predicting "on time" gives 80.84% accuracy. Random routing of the same number of flights gives 68.50% AP at the 50% budget and 68.25% at 10% (ten seeds).

| Planned comparison | AP difference (95% interval) | Holm p | F1 difference | Holm p |
|---|---|---|---|---|
| FlightFormer-Fusion vs XGBoost | +1.080 (+0.986 to +1.178) | 0.001 | +0.918 | 0.001 |
| FlightFormer-Fusion vs XGBoost + sequences | +0.548 (+0.492 to +0.609) | 0.001 | +0.409 | 0.001 |
| FlightFormer-Fusion vs FT-Transformer | +0.307 (+0.254 to +0.368) | 0.001 | +0.709 | 0.001 |
| FlightFormer-Fusion vs FlightFormer-GA | +0.418 (+0.343 to +0.507) | 0.001 | +1.393 | 0.001 |
| Selective Fusion, score bands, 50% budget vs FlightFormer-Fusion | -0.010 (-0.015 to -0.006) | 0.001 | +0.000 | 1.000 |
| Selective Fusion, score bands, 50% budget vs Selective Fusion, distance rule, 50% budget | +0.117 (+0.098 to +0.137) | 0.001 | +0.000 | 1.000 |
| Selective Fusion, score bands, 10% budget vs Selective Fusion, distance rule, 10% budget | +0.248 (+0.203 to +0.285) | 0.001 | -0.260 | 0.001 |

Selective Fusion with score bands at the 50% budget **meets** the test set beforehand: the lower end of its AP difference from full Fusion must be above -0.10 points.

- **Fusion beats XGBoost by about one AP point for the third time.** Its lead over XGBoost with sequences is about 0.5 points, and over the Transformer 0.3.
- **Selective Fusion at the 50% budget is as good as full Fusion in practice.** On these dates it sent 67% of flights to the Transformer, more than the 50% planned, because more flights had high scores. The speed-up would be smaller than the 1.7x measured on April-June flights.
- At the 10% budget the score-band rule has a higher AP than the distance rule but a lower F1, so neither is better on both.

## Second unseen test: April-June 2016

1,417,025 flights, 16.93% delayed. Scored once under `VALIDATION_PLAN_APR_JUN_2016.md`, which was committed before these outcomes were opened. Models and thresholds were frozen on 2015 data. A first run stopped for lack of memory after printing only Random Forest's AP; it was repeated with the simple baselines moved to a separate run and nothing else changed.

| Model | AP | ROC-AUC | Precision | Recall | F1 | Accuracy | AP without hidden-aircraft flights |
|---|---|---|---|---|---|---|---|
| Logistic Regression* | 59.49% | 81.69% | 49.84% | 58.89% | 53.99% | 83.01% | 58.97% |
| Random Forest* | 61.73% | 82.11% | 51.64% | 59.58% | 55.32% | 83.71% | 60.65% |
| XGBoost | 63.80% | 83.34% | 53.09% | 60.75% | 56.66% | 84.27% | 62.63% |
| LightGBM | 63.84% | 83.36% | 52.67% | 61.13% | 56.59% | 84.12% | 62.67% |
| FlightFormer-GA | 64.46% | 83.57% | 48.46% | 66.05% | 55.90% | 82.36% | 63.18% |
| XGBoost + sequences | 64.44% | 83.68% | 53.35% | 61.60% | 57.18% | 84.38% | 63.11% |
| LightGBM + sequences | 64.54% | 83.73% | 53.61% | 61.54% | 57.30% | 84.48% | 63.21% |
| FT-Transformer | 64.50% | 83.62% | 50.43% | 64.30% | 56.53% | 83.26% | 63.14% |
| Fusion without temporal attention | 64.82% | 83.84% | 54.16% | 61.38% | 57.54% | 84.67% | 63.36% |
| **FlightFormer-Fusion** | 64.91% | 83.90% | 53.11% | 62.45% | 57.40% | 84.31% | 63.53% |
| Adaptive fusion | 64.90% | 83.90% | 52.11% | 63.46% | 57.23% | 83.94% | 63.53% |
| Feature-level fusion | 64.60% | 83.66% | 50.13% | 64.76% | 56.51% | 83.13% | 63.18% |
| Seven models averaged | 65.11% | 84.02% | 52.88% | 63.10% | 57.54% | 84.24% | 63.71% |
| XGBoost, no aircraft inputs | 41.89% | 74.36% | 31.24% | 64.84% | 42.16% | 69.89% | 40.30% |
| Fusion, no aircraft inputs | 42.37% | 74.55% | 29.91% | 68.83% | 41.70% | 67.42% | 40.84% |

*Trained on a random 500,000 flights. Always predicting "on time" gives 83.07% accuracy.

| Planned comparison | AP difference (95% interval) | Holm p | F1 difference | Holm p | AP gain of 0.5 or more? |
|---|---|---|---|---|---|
| FlightFormer-Fusion vs XGBoost | +1.11 (+1.06 to +1.20) | 0.002 | +0.74 | 0.002 | Yes |
| FlightFormer-Fusion vs LightGBM | +1.08 (+1.01 to +1.17) | 0.002 | +0.82 | 0.002 | Yes |
| FlightFormer-Fusion vs XGBoost + sequences | +0.47 (+0.41 to +0.51) | 0.002 | +0.22 | 0.002 | No |
| FlightFormer-Fusion vs FT-Transformer | +0.41 (+0.36 to +0.48) | 0.002 | +0.88 | 0.002 | No |
| FlightFormer-Fusion vs FlightFormer-GA | +0.45 (+0.40 to +0.55) | 0.002 | +1.50 | 0.002 | No |
| FlightFormer-Fusion vs Fusion without temporal attention | +0.09 (+0.05 to +0.15) | 0.002 | -0.14 | 0.002 | No |
| Adaptive fusion vs FlightFormer-Fusion | -0.01 (-0.01 to +0.00) | 0.041 | -0.18 | 0.002 | No |
| Seven models averaged vs FlightFormer-Fusion | +0.20 (+0.18 to +0.22) | 0.002 | +0.14 | 0.002 | No |
| Fusion, no aircraft inputs vs XGBoost, no aircraft inputs | +0.48 (+0.42 to +0.58) | 0.002 | -0.47 | 0.002 | No |
| Feature-level fusion vs FlightFormer-Fusion | -0.32 (-0.37 to -0.26) | 0.002 | -0.89 | 0.002 | No |

- **FlightFormer-Fusion beats XGBoost and LightGBM by about one AP point**, as it did in January-March 2016.
- **Its lead over its own parts and FlightFormer-GA is real but below the 0.5 points set beforehand as useful.** Combining the two models helps a little; the larger step comes from giving models the flight sequences.
- **No alternative hybrid passed the decision rule**, so the simple average stays.
- Temporal attention itself adds very little here: +0.09 AP and -0.14 F1, because XGBoost already has the same sequences.
- Scores are higher than in January-March because these are different flights, with slightly more delays. The models are the same.
- At its fixed threshold Fusion caught 149,775 of 239,849 delays with 132,225 false alarms. XGBoost caught 145,706 with 128,769.


## First unseen test, January-March 2016 (1,325,617 flights)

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
| **FlightFormer-Fusion (proposed hybrid)** | 63.12% | 83.55% | 53.79% | 59.44% | 56.48% | 85.27% | 62.09% |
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
| FlightFormer-Fusion vs XGBoost + sequence columns | +0.48 (+0.39 to +0.59) | <0.001 | 0.002 | +0.29 (+0.15 to +0.42) | <0.001 | 0.002 |
| FlightFormer-Fusion vs FT-Transformer | +0.47 (+0.38 to +0.55) | <0.001 | 0.002 | +0.89 (+0.75 to +1.04) | <0.001 | 0.002 |
| FlightFormer-Fusion vs FlightFormer-GA | +0.94 (+0.81 to +1.09) | <0.001 | 0.002 | +2.37 (+2.18 to +2.65) | <0.001 | 0.002 |

Confusion matrix for the fusion model (thresholds fixed on October 2015):

| Threshold | Delays caught | Missed | False alarms | Correct on-time | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|
| Best F1 | 126,679 | 86,428 | 108,829 | 1,003,681 | 53.8% | 59.4% | 56.5% | 85.3% |
| Recall-focused | 170,972 | 42,135 | 344,558 | 767,952 | 33.2% | 80.2% | 46.9% | 70.8% |
| Most accurate | 79,550 | 133,557 | 23,724 | 1,088,786 | 77.0% | 37.3% | 50.3% | 88.1% |

AP by month:

| Month | XGBoost | XGBoost + sequence columns | FT-Transformer | FlightFormer-GA | FlightFormer-Fusion |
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
| **FlightFormer-Fusion (proposed hybrid)** | 66.52% | 84.25% | 57.47% | 60.85% | 59.11% | 84.91% | 65.44% |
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
| FlightFormer-Fusion vs XGBoost + sequence columns | +0.35 (+0.26 to +0.50) | <0.001 | 0.002 | +0.39 (+0.24 to +0.47) | <0.001 | 0.002 |
| FlightFormer-Fusion vs FT-Transformer | +0.56 (+0.45 to +0.65) | <0.001 | 0.002 | +0.58 (+0.43 to +0.68) | <0.001 | 0.002 |
| FlightFormer-Fusion vs FlightFormer-GA | +0.87 (+0.74 to +1.06) | <0.001 | 0.002 | +1.66 (+1.10 to +1.89) | <0.001 | 0.002 |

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

## Further evidence for FlightFormer-Fusion

These checks were run **after** the 2016 test, so their 2016 numbers are exploratory. Every choice used October 2015 only.

### Fusion weight

| Transformer share | October AP | October F1 | Nov-Dec AP | 2016 AP | 2016 F1 |
|---|---|---|---|---|---|
| 0% | 55.57% | 51.04% | 66.17% | 62.64% | 56.19% |
| 10% | 55.76% | 51.13% | 66.31% | 62.81% | 56.23% |
| 20% | 55.92% | 51.22% | 66.42% | 62.94% | 56.26% |
| 30% | 56.04% | 51.30% | 66.49% | 63.04% | 56.38% |
| 40% | 56.12% | 51.34% | 66.52% | 63.10% | 56.33% |
| 50% | 56.15% | 51.34% | 66.52% | 63.12% | 56.48% |
| 60% | 56.14% | 51.33% | 66.48% | 63.10% | 56.38% |
| 70% | 56.10% | 51.26% | 66.40% | 63.04% | 56.24% |
| 80% | 56.01% | 51.16% | 66.29% | 62.94% | 55.99% |
| 90% | 55.89% | 51.07% | 66.14% | 62.81% | 55.86% |
| 100% | 55.73% | 50.93% | 65.96% | 62.64% | 55.58% |

Equal weights were fixed first. October confirms them: AP peaks at 50%.

### Direct tests against the standard baselines

| Period | Comparison | AP difference (95% interval) | Adjusted p | F1 difference (95% interval) | Adjusted p |
|---|---|---|---|---|---|
| Nov-Dec 2015 | FlightFormer-Fusion vs XGBoost | +0.89 (+0.73 to +1.20) | <0.001 | +0.70 (+0.57 to +0.97) | <0.001 |
| Nov-Dec 2015 | FlightFormer-Fusion vs LightGBM | +0.87 (+0.75 to +1.15) | <0.001 | +0.70 (+0.61 to +0.88) | <0.001 |
| Nov-Dec 2015 | FlightFormer-Fusion vs Fusion without sequence columns | +0.18 (+0.14 to +0.27) | <0.001 | +0.10 (+0.05 to +0.21) | 0.038 |
| Nov-Dec 2015 | Adaptive fusion vs FlightFormer-Fusion | +0.02 (+0.00 to +0.04) | 0.047 | -0.07 (-0.11 to +0.04) | 0.081 |
| Jan-Mar 2016 | FlightFormer-Fusion vs XGBoost | +1.14 (+1.03 to +1.28) | <0.001 | +0.93 (+0.72 to +1.09) | <0.001 |
| Jan-Mar 2016 | FlightFormer-Fusion vs LightGBM | +1.10 (+0.97 to +1.22) | <0.001 | +0.87 (+0.66 to +1.02) | <0.001 |
| Jan-Mar 2016 | FlightFormer-Fusion vs Fusion without sequence columns | +0.24 (+0.21 to +0.28) | <0.001 | +0.25 (+0.17 to +0.32) | <0.001 |
| Jan-Mar 2016 | Adaptive fusion vs FlightFormer-Fusion | -0.01 (-0.04 to +0.00) | 0.253 | -0.07 (-0.10 to -0.02) | 0.002 |

Holm's method is applied within each period and measure.

### Adaptive fusion (tested, not adopted)

A gate chose the weight for each flight from the aircraft's state, airport disruption, flight history and how much the two models disagreed. On held-out October weeks it matched equal
weights (55.98% vs 55.97% mean AP), and on 2016 it was level too (63.11% vs 63.12%). An earlier version of this file gave 62.67%
for 2016. That was wrong: the gate received its 2016 inputs in a different column order from training. No other model was affected. A larger test of gates follows below. The simpler fixed average was kept.

### Without any aircraft information (January-March 2016)

| Model | AP | ROC-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|
| XGBoost | 41.00% | 73.68% | 31.30% | 59.71% | 41.07% | 72.46% |
| XGBoost + sequence columns | 41.03% | 73.72% | 31.15% | 60.08% | 41.02% | 72.23% |
| FT-Transformer | 40.74% | 73.56% | 29.60% | 63.24% | 40.32% | 69.91% |
| FlightFormer-Fusion | 41.45% | 73.96% | 29.89% | 63.57% | 40.66% | 70.18% |

| Period | Comparison | AP difference (95% interval) | Adjusted p | F1 difference (95% interval) | Adjusted p |
|---|---|---|---|---|---|
| Nov-Dec 2015 | FlightFormer-Fusion vs XGBoost | +0.29 (+0.17 to +0.43) | <0.001 | +0.01 (-0.17 to +0.28) | 1.000 |
| Nov-Dec 2015 | FlightFormer-Fusion vs XGBoost + sequence columns | +0.25 (+0.09 to +0.40) | 0.004 | +0.07 (-0.05 to +0.31) | 1.000 |
| Nov-Dec 2015 | FlightFormer-Fusion vs FT-Transformer | +1.06 (+0.71 to +1.23) | <0.001 | +0.11 (-0.02 to +0.45) | 1.000 |
| Jan-Mar 2016 | FlightFormer-Fusion vs XGBoost | +0.45 (+0.26 to +0.59) | <0.001 | -0.41 (-0.54 to -0.29) | <0.001 |
| Jan-Mar 2016 | FlightFormer-Fusion vs XGBoost + sequence columns | +0.42 (+0.26 to +0.57) | <0.001 | -0.36 (-0.46 to -0.25) | <0.001 |
| Jan-Mar 2016 | FlightFormer-Fusion vs FT-Transformer | +0.71 (+0.57 to +0.85) | <0.001 | +0.34 (+0.26 to +0.45) | <0.001 |

If the aircraft is not known two hours ahead, scores fall sharply. Fusion keeps its AP advantage but not its F1 advantage.

### Random Forest and Logistic Regression (January-March 2016)

| Model | AP | ROC-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|
| Logistic Regression | 57.50% | 81.07% | 49.60% | 55.72% | 52.48% | 83.78% |
| Random Forest | 59.52% | 81.38% | 47.71% | 60.50% | 53.35% | 82.99% |

Both were trained on a random 500,000 flights because of memory limits, so they had less data than the other models.

### Random seeds

| Seed (both parts) | XGBoost + sequences, 2016 AP | FT-Transformer, 2016 AP | FlightFormer-Fusion, 2016 AP | Fusion, Nov-Dec AP |
|---|---|---|---|---|
| 42 | 62.64% | 62.64% | 63.12% | 66.52% |
| 43 | 62.65% | 62.81% | 63.21% | 66.56% |
| 44 | 62.65% | 62.64% | 63.11% | 66.47% |

### Training size and cost of the complete fusion model

| Training flights | XGBoost + sequences, 2016 AP | FT-Transformer, 2016 AP | Fusion, 2016 AP | Fusion, 2016 F1 | Fusion training time | Fusion scoring, flights per second | Peak memory |
|---|---|---|---|---|---|---|---|
| 250,000 | 61.12% | 60.58% | 61.44% | 55.20% | 2 min | 13,837 | 1,551 MiB |
| 1,000,000 | 62.13% | 61.97% | 62.45% | 55.98% | 8 min | 9,826 | 1,482 MiB |
| 2,500,000 | 62.47% | 62.33% | 62.82% | 56.07% | 23 min | 13,071 | 1,549 MiB |
| 4,129,737 | 62.64% | 62.64% | 63.12% | 56.48% | 35 min | 11,843 | 2,207 MiB |

Fusion trains and runs both models one after the other, so times add up and memory is the larger of the two. Plain XGBoost takes 6 minutes to train on the full data.
Measured on 2 CPU cores. The full-size Transformer time is extrapolated from 200 steps; two complete runs on the full data both took 28 minutes.

### What drives the whole fusion model (Shapley values by input group)

| Input group | Fusion | XGBoost part | Transformer part |
|---|---|---|---|
| Aircraft's earlier flights | 0.713 | 0.677 | 0.754 |
| Airline and flight delay history | 0.189 | 0.190 | 0.201 |
| Schedule and calendar | 0.172 | 0.139 | 0.225 |
| Airline and network delays now | 0.170 | 0.170 | 0.175 |
| Origin airport delays now | 0.124 | 0.123 | 0.130 |
| Destination and route history | 0.092 | 0.078 | 0.129 |
| Destination airport delays now | 0.092 | 0.092 | 0.092 |
| Origin airport history | 0.067 | 0.050 | 0.103 |

Exact Shapley values over eight input groups, for 400 October flights against 20 background flights (mean absolute effect, log-odds).

## Second round of checks

January-March 2016 numbers in this part are exploratory. Choices used 2015 only.

### Calibration and adaptive gates

Everything here was fitted on July-September 2015, using scores from models trained on January-June only. Gate inputs exclude anything that depends on the aircraft.

| Way of combining the two models | October AP | 2016 AP | 2016 log loss | 2016 Brier score |
|---|---|---|---|---|
| Equal weights (kept) | 56.15% | 63.12% | 0.3126 | 0.0922 |
| Sigmoid calibration, then average | 56.15% | 63.12% | 0.3127 | 0.0922 |
| Average, then sigmoid calibration | 56.15% | 63.12% | 0.3123 | 0.0921 |
| Isotonic calibration, then average | 56.13% | 63.10% | 0.3127 | 0.0923 |
| Average, then isotonic calibration | 55.79% | 62.78% | 0.3123 | 0.0921 |
| Best fixed weight (40% Transformer) | 56.12% | 63.10% | 0.3127 | 0.0923 |
| Adaptive gate, logistic | 56.13% | 63.11% | 0.3127 | 0.0922 |
| Adaptive gate, network with 8 units | 56.11% | 63.10% | 0.3127 | 0.0923 |
| Adaptive gate, network with 16 units | 56.10% | 63.10% | 0.3127 | 0.0923 |
| Adaptive gate, network with 32 units | 56.08% | 63.09% | 0.3128 | 0.0923 |
| Adaptive gate, no flight context | 56.13% | 63.11% | 0.3126 | 0.0922 |

Nothing beats equal weights on October. The probabilities are already close to right, though they run slightly low for risky flights in 2016.

### Four ways to build the hybrid (`src/fusion_modes.py`)

| Hybrid | October AP | Nov-Dec AP | 2016 AP | 2016 F1 | 2016 AP difference from the kept model |
|---|---|---|---|---|---|
| Fixed 50-50 average (kept) | 56.15% | 66.52% | 63.12% | 56.48% | - |
| Best fixed weight | 56.15% | 66.50% | 63.11% | 56.44% | -0.01 (-0.01 to +0.00) |
| Adaptive: a network picks the weight for each flight | 56.14% | 66.53% | 63.11% | 56.34% | -0.00 (-0.01 to +0.01) |
| Feature-level: Transformer's hidden layer into XGBoost | 55.99% | 66.02% | 62.76% | 55.65% | -0.36 (-0.44 to -0.24) |
| Feature-level, then averaged with the Transformer | 55.97% | 66.09% | 62.80% | 55.48% | -0.31 (-0.39 to -0.21) |

**Gate search:** 24 networks with 1-2 hidden layers, 16-64 units and dropout 0-0.3. October AP ranged only from 56.11% to 56.14%. The simplest of the best has 1 hidden layer of 32 units and dropout 0.2. No network ignored one expert: the Transformer's weight stayed between 42% and 47% for 90% of October flights, and 0.00% of weights were near 0 or 1.

**Feature-level versions** (October AP). *Separate*: the Transformer learned from January-June and XGBoost from July-September, so no flight taught both. *Shared*: both learned from January-September.

| Design | Embedding | Training flights | October AP |
|---|---|---|---|
| Separate | none (control) | 1,397,777 | 55.22% |
| Separate | PCA to 16 | 1,397,777 | 55.56% |
| Separate | PCA to 32 | 1,397,777 | 55.55% |
| Separate | all 128 | 1,397,777 | 55.63% |
| Shared | none (control) | 1,000,000 | 55.10% |
| Shared | PCA to 16 | 1,000,000 | 55.49% |
| Shared | PCA to 32 | 1,000,000 | 55.55% |
| Shared | all 128 | 1,000,000 | 55.49% |
| Shared | PCA to 32 | 4,129,737 | 55.99% |

### Bigger averages and LightGBM with sequences

| Model | October AP | Nov-Dec AP | 2016 AP | 2016 F1 |
|---|---|---|---|---|
| FlightFormer-Fusion (kept) | 56.15% | 66.52% | 63.12% | 56.48% |
| Three Transformer seeds averaged | 56.23% | 66.61% | 63.24% | 56.48% |
| Three seeds of both parts | 56.28% | 66.64% | 63.27% | 56.55% |
| Weighted average of probabilities (55% Transformer) | 56.15% | 66.51% | 63.10% | 56.41% |
| LightGBM + sequences, alone | 55.75% | 66.30% | 62.77% | 56.37% |
| LightGBM in place of XGBoost | 56.25% | 66.59% | 63.19% | 56.37% |
| Seven models averaged | 56.34% | 66.69% | 63.31% | 56.62% |

Seven models add about 0.2 AP points. That is statistically clear but too small to justify the extra cost and complexity.

### Ablation of the final model (January-March 2016)

| Version | AP | F1 | Full model's AP lead (95% interval) | Holm p |
|---|---|---|---|---|
| FlightFormer-Fusion | 63.12% | 56.48% | - | - |
| Without temporal attention | 62.94% | 56.44% | +0.18 (+0.15 to +0.22) | <0.001 |
| Without attention or sequence columns | 62.52% | 55.93% | +0.59 (+0.54 to +0.65) | <0.001 |
| Without the Transformer | 62.64% | 56.19% | +0.48 (+0.39 to +0.59) | <0.001 |
| Without XGBoost | 62.64% | 55.58% | +0.47 (+0.38 to +0.55) | <0.001 |
| Plain XGBoost | 61.97% | 55.55% | +1.14 (+1.03 to +1.28) | <0.001 |

The lead over XGBoost does not depend on the block length used in the test: with blocks of 1, 3, 7 or 14 days its lower limit stays at or above 1.03 points.

### Airlines, airports, months and times of day

FlightFormer-Fusion has a higher AP than XGBoost in 32 of 32 groups, and beats both of its own parts in 32 (January-March 2016, groups above 5,000 flights).

| Group | Flights | Delayed | XGBoost AP | Fusion AP |
|---|---|---|---|---|
| Month: January | 434,162 | 16.35% | 60.31% | 61.54% |
| Month: February | 417,066 | 14.81% | 61.42% | 62.66% |
| Month: March | 474,389 | 16.94% | 63.86% | 64.83% |
| Departure: Night, 0-5 | 36,955 | 6.82% | 35.10% | 35.91% |
| Departure: Morning, 6-11 | 510,073 | 10.68% | 40.08% | 41.74% |
| Departure: Afternoon, 12-17 | 486,924 | 18.76% | 66.53% | 67.67% |
| Departure: Evening, 18-23 | 291,665 | 22.20% | 72.24% | 73.08% |
| Airline: AA | 221,985 | 15.07% | 55.29% | 56.51% |
| Airline: AS | 42,059 | 9.36% | 46.01% | 47.03% |
| Airline: B6 | 67,045 | 26.44% | 76.59% | 77.40% |
| Airline: DL | 214,347 | 13.50% | 54.76% | 55.71% |
| Airline: EV | 122,977 | 15.13% | 57.53% | 59.31% |
| Airline: F9 | 20,440 | 16.10% | 68.60% | 69.49% |
| Airline: HA | 18,469 | 5.44% | 35.84% | 37.23% |
| Airline: NK | 31,761 | 31.33% | 79.00% | 79.61% |
| Airline: OO | 142,002 | 16.19% | 62.29% | 64.05% |
| Airline: UA | 120,788 | 17.57% | 58.72% | 59.70% |
| Airline: VX | 15,695 | 21.14% | 70.47% | 71.63% |
| Airline: WN | 308,049 | 15.80% | 64.35% | 65.36% |
| Airport: ATL | 90,856 | 15.45% | 54.91% | 56.51% |
| Airport: ORD | 55,099 | 22.11% | 63.34% | 64.66% |
| Airport: DEN | 51,827 | 15.70% | 61.03% | 62.16% |
| Airport: LAX | 48,565 | 19.40% | 61.64% | 62.58% |
| Airport: DFW | 48,557 | 17.25% | 55.70% | 57.29% |
| Airport: PHX | 39,456 | 13.34% | 55.03% | 56.68% |
| Airport: SFO | 38,957 | 21.98% | 74.32% | 75.38% |
| Airport: LAS | 35,976 | 16.91% | 69.42% | 70.56% |
| Airport: IAH | 34,213 | 14.60% | 51.45% | 52.71% |
| Airport: MCO | 32,196 | 18.89% | 69.21% | 70.21% |
| Aircraft information: Incoming flight landed | 289,298 | 8.10% | 24.90% | 25.25% |
| Aircraft information: Incoming flight still to land | 914,691 | 16.66% | 67.39% | 68.19% |
| Aircraft information: No information | 121,628 | 30.62% | 55.63% | 58.54% |

### Where Fusion helps and where it fails (November-December 2015)

| Case | Flights | Example: XGBoost | Example: Transformer | Example: Fusion |
|---|---|---|---|---|
| Delay caught by XGBoost and Fusion, missed by the Transformer | 2,951 | 27.22% | 18.79% | 22.73% |
| Delay caught by the Transformer and Fusion, missed by XGBoost | 2,573 | 13.88% | 28.58% | 20.25% |
| Delay missed by all three | 58,302 | 10.26% | 9.71% | 9.98% |
| False alarm from all three | 62,986 | 21.80% | 21.69% | 21.75% |

The last three columns are predicted delay probabilities for one randomly chosen flight.

### Sequence length (XGBoost on one million flights, October 2015)

| Earlier flights of the aircraft | Airport hours | October AP | October F1 |
|---|---|---|---|
| 0 | 4 | 54.45% | 50.18% |
| 1 | 4 | 55.03% | 50.64% |
| 2 | 4 | 55.10% | 50.67% |
| 4 | 4 | 55.10% | 50.62% |
| 8 | 4 | 55.12% | 50.67% |
| 4 | 0 | 55.10% | 50.70% |
| 4 | 1 | 55.13% | 50.61% |
| 4 | 2 | 55.06% | 50.62% |

### Transformer settings on the corrected data (trained on 500,000 flights from January-June, scored on July)

| Setting changed | Seed | July AP |
|---|---|---|
| Current settings | 42 | 67.65% |
| Current settings | 43 | 67.82% |
| Current settings | 44 | 67.37% |
| No temporal attention | 42 | 67.21% |
| No FT tokens | 42 | 67.29% |
| Learning rate 0.002 | 42 | 67.49% |
| Learning rate 0.006 | 42 | 67.72% |
| Dropout 0.1 | 42 | 67.66% |
| 1 layer | 42 | 67.59% |
| 3 layers | 42 | 67.61% |
| 2 heads | 42 | 67.61% |
| 8 heads | 42 | 67.65% |
| Dimension 16 | 42 | 67.22% |
| Dimension 64 | 42 | 67.46% |

## Where Fusion helps

XGBoost here is the version with sequences, the one inside Fusion. Each model uses its own October threshold.

| Period | Models agree | Delays newly caught | Delays newly missed | False alarms removed | False alarms added | Net fewer errors |
|---|---|---|---|---|---|---|
| October 2015 | 96.39% | 730 | 1,419 | 4,353 | 1,751 | 1,913 |
| Nov-Dec 2015 | 94.93% | 2,573 | 3,969 | 11,677 | 6,042 | 4,239 |
| Jan-Mar 2016 | 94.59% | 5,416 | 3,252 | 10,763 | 14,023 | -1,096 |
| Apr-Jun 2016 | 94.60% | 5,404 | 3,383 | 12,104 | 15,115 | -990 |
| Jul-Sep 2016 | 94.19% | 5,010 | 4,657 | 17,514 | 14,140 | 3,727 |

The two models make the same decision on about 95% of flights, so Fusion can only change a few. **At a fixed threshold it does not always make fewer errors.** In 2015 it mainly removed false alarms. In January-June 2016 it caught more delays but gave more false alarms. In July-September 2016 it again mainly removed false alarms.

**October 2015, by which model is right:**

| Group | Delayed flights | Fusion right | On-time flights | Fusion right |
|---|---|---|---|---|
| Both right | 24,742 | 24,723 | 355,874 | 355,874 |
| Only XGBoost right | 2,342 | 942 | 5,150 | 3,399 |
| Only the Transformer right | 1,751 | 730 | 6,637 | 4,302 |
| Both wrong | 25,526 | 0 | 18,040 | 51 |

**Same number of flights checked (April-June 2016).** This removes the effect of the threshold. The budgets are examples, not real staffing.

| Checked each day | XGBoost + sequences | FT-Transformer | Fusion |
|---|---|---|---|
| 50 per 1,000 | 60,249 delays (85.04% right) | 60,377 delays (85.22% right) | 60,531 delays (85.44% right) |
| 100 per 1,000 | 97,794 delays (69.01% right) | 98,108 delays (69.24% right) | 98,557 delays (69.55% right) |
| 200 per 1,000 | 144,176 delays (50.87% right) | 143,826 delays (50.75% right) | 144,766 delays (51.08% right) |

**October groups chosen before looking:**

| Group | Flights | Delayed | XGBoost AP | Fusion AP | Net fewer errors per 10,000 |
|---|---|---|---|---|---|
| Morning (before 12:00) | 183,064 | 8.02% | 35.60% | 35.87% | -0 |
| Evening (from 18:00) | 93,821 | 16.58% | 65.54% | 66.05% | +88 |
| Incoming flight landed | 90,748 | 6.31% | 17.99% | 18.55% | +22 |
| Incoming flight still to land | 311,848 | 12.57% | 60.00% | 60.64% | +48 |
| No incoming-flight information | 37,466 | 25.17% | 54.68% | 55.11% | +59 |

## Selective Fusion: two routing rules

XGBoost scores every flight. The rule then picks which flights also go to the Transformer, using only the XGBoost score.

- **Distance rule:** flights closest to the alert threshold (measured in log-odds) go first.
- **Score-band rule:** scores are split into ten bands. Bands where Fusion reduced the squared error most go first, then distance.

Both rules, their cutoffs and the thresholds were learned on 1-14 October 2015 (221,109 flights) and compared on 15-28 October (218,953 flights). October had been examined before, so this is development data. Times are medians of ten paired runs on 100,000 flights.

| Rule | Budget | Late October AP | Loss | Apr-Jun 2016: routed | AP | F1 | Seconds | Speed vs full Fusion (95% interval) |
|---|---|---|---|---|---|---|---|---|
| None (XGBoost + sequences) | 0% | 55.30% | 0.64 | 0.00% | 64.44% | 57.27% | 0.5 | 15.7x (13.6 to 16.6) |
| Distance | 10% | 55.47% | 0.46 | 13.42% | 64.56% | 57.32% | 1.5 | 5.5x (4.8 to 5.9) |
| Distance | 20% | 55.63% | 0.30 | 25.93% | 64.67% | 57.30% | 2.5 | 3.2x (2.9 to 3.4) |
| Distance | 30% | 55.73% | 0.20 | 37.18% | 64.74% | 57.30% | 3.4 | 2.4x (2.3 to 2.6) |
| Distance | 50% | 55.82% | 0.12 | 56.87% | 64.82% | 57.30% | 5.1 | 1.7x (1.5 to 1.8) |
| All (full Fusion) | 100% | 55.94% | 0.00 | 100.00% | 64.91% | 57.30% | 8.2 | 1.0x (1.0 to 1.0) |
| Score bands | 10% | 55.64% | 0.30 | 16.70% | 64.75% | 57.36% | 1.8 | 4.4x (4.1 to 5.0) |
| Score bands | 20% | 55.67% | 0.27 | 26.72% | 64.76% | 57.36% | 2.5 | 3.2x (2.7 to 3.6) |
| Score bands | 30% | 55.74% | 0.20 | 37.83% | 64.79% | 57.36% | 3.3 | 2.5x (2.2 to 2.8) |
| Score bands | 50% | 55.91% | 0.03 | 60.07% | 64.90% | 57.30% | 5.1 | 1.7x (1.6 to 1.7) |

- **The score-band rule at the 50% budget is the only faster version that passes the limit** of 0.10 AP points on late October.
- The score-band rule beats the distance rule in AP at every budget, on late October and on April-June 2016.
- Random routing (ten seeds) on April-June gives 64.51% at 10%, 64.56% at 20%, 64.62% at 30%, 64.71% at 50%. Both rules do better.
- On April-June, F1 changes by only about 0.1 points across all versions.
- F1 here differs slightly from other tables because these thresholds come from half of October.

### Speed at three sizes

Intel(R) Xeon(R) Processor @ 2.10GHz, 2 cores, no GPU, 8 GB RAM, 2 threads, Transformer batches of 8,192. Python 3.13.18, PyTorch 2.16.0+cu132, XGBoost 3.5.0. Peak memory about 3,201 MiB for every version. Times cover reading prepared inputs, both models, routing and merging, not building the features from raw data.

| Version | 10,000 flights | 50,000 flights | 100,000 flights (middle half) | Flights per second |
|---|---|---|---|---|
| XGBoost + sequences | 0.06 s | 0.26 s | 0.51 s (0.49 to 0.62) | 196,380 |
| Selective, bands, 10% | 0.17 s | 0.89 s | 1.78 s (1.70 to 1.97) | 56,331 |
| Selective, bands, 50% | 0.44 s | 2.36 s | 5.09 s (4.89 to 5.25) | 19,631 |
| Full Fusion | 0.74 s | 3.74 s | 8.20 s (7.72 to 8.59) | 12,189 |

## First Selective Fusion test (distance rule only, April-June 2016)

Kept for the record. The section above repeats it with a fairer design. XGBoost scores every flight. Only flights whose score is close to the alert cutoff also go through the Transformer. The boundary and thresholds come from October 2015. Times are the median of five real runs on 100,000 flights (2 CPU cores), including reading the prepared inputs. Peak memory was about 3,064 MiB for every setting, because both models stay loaded.

| October target | Flights sent to the Transformer | AP | F1 | Accuracy | AP if chosen at random | Seconds per 100,000 flights | Speed vs full Fusion |
|---|---|---|---|---|---|---|---|
| 0% (XGBoost + sequences) | 0.00% | 64.44% | 57.18% | 84.38% | - | 0.5 | 15.0x |
| 5% | 6.87% | 64.50% | 57.19% | 83.94% | 64.47% | 1.0 | 7.7x |
| 10% | 13.49% | 64.56% | 57.41% | 84.34% | 64.50% | 1.5 | 5.0x |
| 15% | 20.00% | 64.62% | 57.40% | 84.32% | 64.53% | 1.8 | 4.2x |
| 20% | 26.18% | 64.66% | 57.40% | 84.31% | 64.56% | 2.3 | 3.2x |
| 30% | 37.45% | 64.74% | 57.40% | 84.31% | 64.61% | 3.1 | 2.4x |
| 50% | 57.09% | 64.81% | 57.40% | 84.31% | 64.71% | 4.8 | 1.6x |
| 100% (full Fusion) | 100.00% | 64.91% | 57.40% | 84.31% | - | 7.5 | 1.0x |

- **F1 is kept from 10% upwards**, because only flights near the cutoff can change from alert to no alert.
- **AP falls a little**, because AP also depends on the order of the other flights.
- The rule set before the run asked for October AP and F1 within 0.10 points of full Fusion. No partial setting met it, so **full Fusion stays the main model**.
- No setting met all four targets proposed for January-March 2016 (63% AP, 56% F1, at most 20% of flights, at most 5 times the time of XGBoost).

## Limitations

- Swaps with a plausible schedule cannot be found in this data, and publication times are unknown.
- Weather is not included.
- The planned 2016 test used one Transformer seed. Three seeds are compared above.
- XGBoost and LightGBM were not tuned again after the leak was fixed.
- XGBoost and LightGBM use sensible fixed settings. Optuna did not improve XGBoost on October in the earlier round.
