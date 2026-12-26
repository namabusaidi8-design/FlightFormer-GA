> **Superseded.** The two-hour scores in this file are inflated by a leak from late aircraft swaps. Use `CORRECTED_RESULTS.md`.

# Two-hour-ahead research question

**Question:** when prediction moves from the day before to two hours before departure, does FlightFormer-GA
still add anything beyond the stronger features?

The day-ahead task and its results are unchanged and remain the main experiment. The two tasks must not be
compared as if one model improved on the other. Status: **exploratory**, because November-December was examined earlier.

## Setup

- Transformer trained on January-June, classifiers on July-September (1,435,726 flights), all decisions on October,
  scored on November-December (934,540 flights). Four-day gaps separate the periods.
- Every classifier uses the same rows and settings. The table shows the mean of seeds 42, 43 and 44. The
  Transformer has one seed, and each random subset has one seed.
- GA fitness is the mean of AP and best F1 on August and September. The search made 142 evaluations in 22 minutes.

## Results at the best-F1 threshold

| Model | AP | ROC-AUC | Precision | Recall | F1 | Accuracy | Columns | Fit time |
|---|---|---|---|---|---|---|---|---|
| TabTransformer alone | 60.37% | 80.80% | 59.52% | 49.40% | 53.99% | 84.91% | - | - |
| XGBoost | 61.18% | 81.03% | 56.26% | 53.93% | 55.07% | 84.22% | 68 | 66 s |
| XGBoost + GA columns (no Transformer)* | 61.46% | 81.20% | 55.27% | 55.35% | 55.29% | 83.95% | 42 | 43 s |
| TabTransformer + XGBoost | 61.02% | 80.91% | 56.79% | 53.22% | 54.94% | 84.35% | 276 | 295 s |
| Hybrid + random selection (mean of 5) | 58.71% | 79.99% | 54.56% | 52.58% | 53.47% | 83.56% | 154 | 141 s |
| **FlightFormer-GA** (TabTransformer + XGBoost + GA) | 61.57% | 81.25% | 55.80% | 55.01% | 55.40% | 84.12% | 154 | 141 s |

*Added after the main results were seen, to separate the GA's effect from the Transformer's.

## Differences (percentage points, 95% interval, 1,000 resamples of whole days, seed 42)

| Comparison | AP | F1 |
|---|---|---|
| Hybrid vs XGBoost | -0.21 to +0.13 | -0.23 to +0.12 |
| FlightFormer-GA vs XGBoost | +0.16 to +0.73 | +0.07 to +0.65 |
| FlightFormer-GA vs hybrid without GA | +0.23 to +0.76 | +0.19 to +0.65 |
| FlightFormer-GA vs random selection (mean) | +2.57 to +3.09 | +1.66 to +2.18 |
| FlightFormer-GA vs GA columns without Transformer* | +0.01 to +0.23 | +0.00 to +0.27 |
| GA columns without Transformer* vs XGBoost | +0.05 to +0.60 | -0.09 to +0.49 |

Intervals are not adjusted for multiple comparisons.

- FlightFormer-GA beat XGBoost by a small margin with every seed.
- The Transformer without GA did not help.
- Most of the gain also appears when XGBoost uses only the GA's table columns, so the Transformer's own
  contribution is about 0.1 AP points.
- The random comparison is partly explained by subsets that dropped key incoming-aircraft columns. The best random
  subset reached 61.18% AP.
- An earlier XGBoost trained on January-September reached 62.58% AP and 56.05% F1. It used three times the data, so it is
  not a matched comparison, but it is still the highest-scoring two-hour model.

## Imbalance, class weights and thresholds

Delayed share: July-September 18.0%, October 12.4%, November-December 17.9%.
Always predicting "on time" gives 82.1% accuracy and finds no delays.

| Class weight (XGBoost, October) | F1 | AP |
|---|---|---|
| full | 46.95% | 50.68% |
| square root | 47.22% | 50.95% |
| none | 47.24% | 50.94% |

Class weighting made almost no difference once the threshold was tuned, so no weighting was used.

Confusion matrix for FlightFormer-GA (seed 42), thresholds fixed on October:

| Threshold | Delays caught | Delays missed | False alarms | Correct on-time | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|
| Best F1 | 92,550 | 74,994 | 74,054 | 692,942 | 55.6% | 55.2% | 55.4% | 84.1% |
| Recall-focused (F2) | 127,743 | 39,801 | 234,257 | 532,739 | 35.3% | 76.2% | 48.2% | 70.7% |
| At least 70% October recall | 130,688 | 36,856 | 255,230 | 511,766 | 33.9% | 78.0% | 47.2% | 68.7% |

## Scalability (October AP and fit time, 2 CPU cores)

| Training rows | XGBoost | Hybrid | FlightFormer-GA |
|---|---|---|---|
| 100,000 | 49.31%, 5 s | 49.20%, 32 s | 49.11%, 16 s |
| 400,000 | 50.66%, 19 s | 50.55%, 95 s | 50.90%, 48 s |
| 1,435,726 | 50.94%, 66 s | 51.19%, 294 s | 51.53%, 149 s |

Peak process memory while fitting: XGBoost 583 MiB, hybrid 1,541 MiB, FlightFormer-GA 1,043 MiB. The GA cut the hybrid's
columns from 276 to 154 and its fit time by about half, excluding the search and Transformer training.

## What the model uses (SHAP, 10,000 October flights, `T:` = Transformer output)

1. T:INBOUND_STATUS (0.364)
2. INBOUND_DEP_DELAY (0.321)
3. FLIGHT_RATE_28D (0.220)
4. TURNAROUND (0.186)
5. T:TURNAROUND_BAND (0.121)
6. ORIGIN_MEAN_3H (0.114)
7. CARRIER_MEAN_3H (0.109)
8. INBOUND_OVERDUE (0.095)

## Leakage checks

**1. Was the aircraft known two hours before departure? Cannot be confirmed.** The data records only the aircraft that
flew. There is evidence of late swaps: flights whose scheduled turnaround is under 25 minutes are 0.5% of the test
set, but 65% of them are delayed. On the 91% of flights with a normal link to an incoming aircraft, AP is 61.29% and F1
54.96%, close to the overall 61.55% and 55.39%. This is reassuring but cannot detect every swap.

**2. Had the events happened by the cutoff? Yes, by the recorded times.** Across about 4.4 million flights, none used an
incoming landing or departure recorded after the cutoff. Airport delays count only flights that had already left. The data
does not show when events were published, so a live system would need a real-time feed.

**3. Did November-December influence decisions? Partly, at the level of the project.** Class weight, GA selection and
thresholds used July-October only. However, the two-hour idea and one follow-up check were chosen after November-December
results had been seen. Confirm on another year before making a strong claim.

## Reproduce

```
python -m src.two_hour_hybrid prepare
python -m src.two_hour_hybrid transformer
python -m src.two_hour_compare
python -m src.two_hour_checks
```

Not tested: other horizons (1, 4 or 8 hours), Transformer settings and seeds, GA seeds.
