> **Superseded.** The two-hour scores in this file are inflated by a leak from late aircraft swaps. Use `CORRECTED_RESULTS.md`.

# Final two-hour results

Second research question: prediction two hours before departure. The day-ahead task stays the main experiment and is
not comparable with these scores. `TWO_HOUR_RESULTS.md` holds the earlier, smaller comparison (three training months).

**Status: exploratory.** November-December was examined in earlier work, including two earlier two-hour rounds.
In this round it was scored once, after every decision was fixed.

## Results (November-December, 934,540 flights, best-F1 threshold fixed on October)

| Model | AP | ROC-AUC | Precision | Recall | F1 | Accuracy | Inputs | Fit time |
|---|---|---|---|---|---|---|---|---|
| XGBoost | 66.93% | 84.05% | 59.22% | 59.65% | 59.44% | 85.40% | 102 | 320 s |
| FT-Transformer with temporal attention | 69.06% | 84.58% | 63.35% | 58.81% | 61.00% | 86.52% | - | - |
| Transformer + XGBoost | 68.99% | 84.52% | 60.39% | 60.94% | 60.66% | 85.83% | 106 | 304 s |
| **FlightFormer-GA** (Transformer + XGBoost + GA) | 69.04% | 84.54% | 63.44% | 58.68% | 60.97% | 86.53% | 46 | 177 s |
| Hybrid + random selection (mean of 5) | 68.99% | 84.47% | 61.07% | 60.42% | 60.72% | 85.98% | 46 | 172 s |
| **Combined** (FlightFormer-GA + Transformer) | 69.21% | 84.69% | 62.52% | 59.61% | 61.04% | 86.35% | - | - |

All classifiers trained on the same January-September flights (4,262,403). XGBoost, the hybrid and FlightFormer-GA are means of
seeds 42, 43 and 44; other rows use one seed. The combined model averages the three FlightFormer-GA seeds and mixes in the Transformer
(weight 0.5, the largest value tried, chosen on October). Fit time excludes the searches and Transformer training.

## Differences (percentage points, 95% interval, 1,000 resamples of whole days, seed 42)

| Comparison | AP | F1 |
|---|---|---|
| Transformer + XGBoost vs XGBoost | +1.78 to +2.45 | +1.09 to +1.60 |
| FlightFormer-GA vs XGBoost | +1.78 to +2.49 | +1.33 to +1.89 |
| FlightFormer-GA vs hybrid without GA | -0.08 to +0.11 | +0.11 to +0.40 |
| FlightFormer-GA vs random selection | -0.03 to +0.12 | +0.16 to +0.39 |
| Combined vs XGBoost | +1.97 to +2.65 | +1.37 to +1.93 |
| Combined vs FlightFormer-GA | +0.11 to +0.26 | -0.07 to +0.17 |

Intervals are not adjusted for multiple comparisons.

- **The Transformer now makes a clear difference:** adding its four outputs to XGBoost raises AP by about 2 points.
- **It is as good alone as inside the hybrid.** XGBoost adds little on top of it.
- **The GA's benefit is efficiency.** It keeps 46 of 106 inputs, with the same AP and about 40% less fit time. Random selections of the same
  size score the same AP, because they also keep all four Transformer outputs. The F1 gain over random is about 0.3 points.

## Confusion matrix for the combined model (thresholds fixed on October)

| Threshold | Delays caught | Delays missed | False alarms | Correct on-time | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|
| Best F1 | 99,881 | 67,663 | 59,865 | 707,131 | 62.5% | 59.6% | 61.0% | 86.4% |
| Recall-focused (F2) | 134,867 | 32,677 | 229,771 | 537,225 | 37.0% | 80.5% | 50.7% | 71.9% |
| Most accurate | 75,613 | 91,931 | 17,063 | 749,933 | 81.6% | 45.1% | 58.1% | 88.3% |

Always predicting "on time" gives 82.1% accuracy and finds no delays.

## What changed

**Training data.** Nine months instead of three. Transformer outputs are chronological and out of fold: April-June is scored by a model trained to March,
July-September by one trained to June, October-December by one trained to September. They are missing for January-March.

**Features.** 34 live inputs in UTC: delay carried through the aircraft's last four legs after subtracting turnaround buffers, legs still to fly, overdue
departures, rolling delays at both airports, the inbound airport, the airline and the network, arrivals, and taxi-out time.

**Transformer.** FT-Transformer-style tokens for 16 key numbers, grouped tokens for the rest, and temporal attention over the aircraft's last four legs
and the airport's last four hours. It predicts 15, 30 and 60 minute delays and delay length. Search on a 500,000-flight sample, scored on July:

| Setting | July AP |
|---|---|
| dim 32, layers 3, heads 4, dropout 0.1, lr 0.002, FT False, temporal False | 67.85% |
| dim 32, layers 3, heads 4, dropout 0.1, lr 0.002, FT True, temporal False | 68.26% |
| dim 32, layers 3, heads 4, dropout 0.1, lr 0.001, FT True, temporal False | 67.94% |
| dim 32, layers 3, heads 4, dropout 0.1, lr 0.004, FT True, temporal False | 68.50% |
| dim 32, layers 3, heads 4, dropout 0.0, lr 0.004, FT True, temporal False | 68.58% |
| dim 32, layers 3, heads 4, dropout 0.2, lr 0.004, FT True, temporal False | 68.36% |
| dim 32, layers 2, heads 4, dropout 0.0, lr 0.004, FT True, temporal False | 68.73% |
| dim 32, layers 4, heads 4, dropout 0.0, lr 0.004, FT True, temporal False | 68.68% |
| dim 32, layers 2, heads 8, dropout 0.0, lr 0.004, FT True, temporal False | 68.70% |
| dim 64, layers 2, heads 4, dropout 0.0, lr 0.004, FT True, temporal False | 68.71% |
| dim 32, layers 2, heads 4, dropout 0.0, lr 0.004, FT True, temporal True | 70.41% |

**XGBoost.** Optuna ran 50 trials. Its best settings beat the default in the search (60.51% vs 60.18% AP) but not on October with the full training data
(56.53% vs 56.78%), so the default was kept.

**GA.** Three crossover and mutation settings were tried, then a population of 24 ran for 18 generations (521 distinct subsets, 20 minutes). The fitness
rewards AP and F1 and penalizes size and redundant pairs. All 8 highly correlated pairs were broken up.

## Leakage and limitations

- **No future information:** an automated test changes every event after the cutoff and confirms that no live feature or sequence changes. Time zones were
  inferred from the timetable and matched the official ones for 18 airports checked in winter and summer.
- **Aircraft assignment:** the data shows only the aircraft that flew. On the 91% of flights with a normal aircraft link, the combined model reaches
  67.67% AP and 59.99% F1, slightly below the overall scores. Late swaps may therefore help a little.
- **Publication times are unknown.** A live system would need a real-time feed.
- **Test reuse:** the direction of this work was influenced by earlier November-December results. Confirm on another year.
- **Not included:** weather, Transformer seeds, other horizons.

## Reproduce

```
python -m src.two_hour_hybrid prepare
python -m src.live_features
python -m src.flightformer2 search
python -m src.flightformer2 train
python -m src.two_hour_final
```
