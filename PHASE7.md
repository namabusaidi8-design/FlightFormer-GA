# Phase 7 | Does FlightFormer-GA improve delay prediction?

**The primary comparison did not establish a gain in average precision.** M8 caught more delays at the chosen thresholds, with about 4.2 additional false alerts for every extra delay detected. The GA also lost to all ten equally sized random subsets. These results give little reason to prefer M8 on predictive quality alone.

## Paired comparison

The [Phase 3 registry](results/metrics/phase3/frozen.json) fixes M8 minus matched July-September XGBoost on average precision (AP). The runs use seed 42, separate October thresholds and the same 934,540 November-December flights. The audit checks the prediction hashes, flight order, dates and labels against the processed cohort. No test threshold was adjusted.

| Quantity | Result |
|---|---:|
| Matched XGBoost AP | 0.278900 |
| M8 AP | 0.280945 |
| Absolute change | +0.002045 |
| Relative change | +0.73% |
| 95% percentile interval for change | [-0.005144, +0.009620] |
| Two-sided bootstrap p-value | 0.5782 |
| Significance level | 0.05 |

For each of [2,000 bootstrap draws](results/tables/bootstrap.csv), sample 61 whole dates with replacement, using the same date counts for both models. Recalculate AP over the pooled flights with these counts as weights. Tied probabilities enter together. The two-sided p-value compares absolute deviations of bootstrap differences from the observed difference with the absolute observed difference, with one added to numerator and denominator. The interval includes both harm and benefit. Only 61 dates were available and consecutive days may still share disruptions. This analysis conditions on the fitted models.

At the locked thresholds M8 added 4,027 true positives and 16,805 false positives. Whether that trade pays off depends on the cost of responding to an alert and the value of catching a delay. On 56,517 flights only the baseline was correct, versus 43,739 for M8 alone. The secondary exact two-sided McNemar test favors baseline accuracy (log10 p = -356.26, p < 1e-300). Its independence assumption is questionable for flights on shared dates. Treat it as descriptive support for the threshold comparison. The [primary test](results/metrics/phase7/significance.json) uses day blocks.

Across [three downstream seeds](results/tables/main_seeds.csv), full-size mean AP and sample SD were 0.28100 +/- 0.00198 for matched XGBoost, 0.28125 +/- 0.00145 for M8, 0.29069 +/- 0.00021 for M5 and 0.30706 +/- 0.00169 for January-September XGBoost. The Transformer and M8 mask stayed fixed. This spread excludes their training variability. The January-September baseline has more training history and is outside the primary comparison.

## Component comparisons

See [ablation summary](results/tables/ablation.csv) and [individual runs](results/tables/ablation_runs.csv). Every row uses the same test flights. Final XGBoost classifiers use identical settings and July-September rows. M4 alone is a separate reference trained on January through June 23, with late June for early stopping. M5, M7 and M8 reuse that fitted encoder. These differences in prior information limit causal attribution.

| Variant | Inputs | AP | F1 | Recall | Total seconds |
|---|---:|---:|---:|---:|---:|
| Matched XGBoost | 43 | 0.27890 | 0.36241 | 0.64350 | 33.44 |
| M4 standalone Transformer | 39 | 0.28577 | 0.36659 | 0.61796 | 992.83 |
| M6 GA and XGBoost | 16 | 0.27781 | 0.35869 | 0.71383 | 86.71 |
| M5 Transformer and XGBoost | 174 | 0.29091 | 0.36291 | 0.67756 | 1,145.97 |
| M7 random subset mean | 78 | 0.29637 | 0.36460 | 0.66648 | 3,158.55 |
| M7 sample SD | 0 | 0.00740 | 0.00232 | 0.02658 | 6,496.66 |
| M8 FlightFormer-GA | 78 | 0.28094 | 0.36323 | 0.66754 | 1,364.18 |

Totals sum measured model fits, embedding export and search where applicable. They exclude common preparation, tuning, scoring and reporting. The raw M7 mean includes the documented [M7-10 timing anomaly](results/metrics/phase5/comparison.json). Median M7 total was 1,104.11 seconds. All ten random masks outscored M8 on AP. The random controls varied masks with classifier seed fixed. M8 reduced input width and final fit time versus M5 but gave up 0.00996 AP. M6 had the highest recall and lowest precision among these variants.

## What the models use

The same seeded uniform sample of 3,000 test flights (564 delays) supports both explanations. XGBoost native TreeSHAP contributions plus the bias reconstruct each raw margin. The logistic transform matches saved probabilities. Values explain model log odds. Feature importance uses the mean absolute contribution.

**Matched XGBoost.** Scheduled departure and 30-day route delay rate led the [importance ranking](results/tables/matched_importance.csv). Early morning departures usually pushed scores down and later departures pushed them up, leveling off in the evening. Times are encoded as HHMM. The summary colors use scaled encoded values, so categorical codes carry no inherent ranking.

![Baseline SHAP summary](results/figures/phase7/matched_summary.png)
![Baseline importance](results/figures/phase7/matched_importance.png)
![Departure time dependence](results/figures/phase7/matched_dependence.png)
![Baseline explanation for the first sampled flight](results/figures/phase7/matched_waterfall.png)

**M8.** The [grouped ranking](results/tables/M8_importance.csv) highlights 30-day route delay rate, arrival hour and the part-of-day token. Selected embedding dimensions are assigned to their original 16-coordinate token, then summed with signs retained per flight before computing global importance. This preserves the score and allows cancellation. Self-attention mixes information across columns, so token contributions cannot be read as effects of the raw feature alone.

![Hybrid signed contributions](results/figures/phase7/M8_summary.png)
![Hybrid importance](results/figures/phase7/M8_importance.png)
![Hybrid explanation for the same flight](results/figures/phase7/M8_waterfall.png)

**Input permutation.** For each of 39 model input columns, three independent shuffles passed through the frozen preprocessing, Transformer, float16 export convention, selected columns and XGBoost. These 117 sample passes took about 9.8 seconds. Sample AP was 0.30363 before perturbation. The largest [mean AP drops](results/tables/permutation.csv) came from 30-day route rate (0.02133), part of day (0.01957) and arrival hour (0.01157). [Individual shuffles](results/tables/permutation_runs.csv) show variation. Shuffling a single model input keeps related engineered columns fixed and can create implausible combinations. The results describe reliance on inputs in this sample and cannot establish causation.

## Sensitivity design

All sweeps use [seeds 42, 43 and 44](configs/sensitivity.yaml), varying one parameter at a time. No test scores informed the sweeps. They are CPU pilots, so their absolute scores should be compared only within the same sweep.

- **Embedding width.** The standalone Phase 4 pilot uses the same 100,000 sampled training flights across seeds and widths. Train three epochs with two layers, four heads, dropout 0.1, batch size 1,024 and AdamW at 0.001. Width 16 is the reference. Score the final epoch on 115,922 late-June flights at a fixed threshold of 0.5. This isolates the standalone model before the GA or classifier.
- **GA.** Start from the Phase 5 80,000 July-August and 20,000 September rows. Seed 714 chooses 10,000 fit rows and 5,000 September selection rows. Each candidate uses 30 depth-four boosting rounds. Refit the winner on all 80,000 fit rows and measure AP on the other 15,000 September flights. Those flights were withheld from each pilot search but belonged to the earlier Phase 5 selection pool. The pilots provide internal diagnostics. The final test remains separate.
- Keep population 20, generations 15, crossover 0.8, tournament size 3, two elites and classifier seed 42. Search seeds vary the genetic operations. The reference mutation and feature penalty are both 0.02. Fitness subtracts the penalty times the selected fraction from AP. Both sweeps share the reference search per seed, giving 24 unique GA searches and nine Transformer fits. Optional population and layer sweeps were omitted.

## Sensitivity findings

See [means and sample standard deviations](results/tables/sensitivity.csv) and [individual records](results/tables/sensitivity_runs.csv). The shared default appears once in each GA curve, so the 36 displayed rows represent 33 unique jobs. Runtimes include variability in machine load, including a 119-second search at seed 44 and penalty 0.05. No settings were changed in the final models.

**Mutation.** Mean AP ranged from 0.20346 to 0.20582, a smaller range than the sample SD at any one setting (0.00502 to 0.00774). Rates 0.10 and 0.05 led on different seeds. These pilot results look broadly flat across rates.

![Mutation sensitivity](results/figures/phase7/sensitivity_mutation.png)

**Penalty.** Increasing the penalty from zero to 0.10 reduced the mean selected count from 85.7 to 68.7, though the count increased slightly at 0.01. Mean AP dipped at 0.02 before recovering to 0.20640 at 0.10, close to 0.20710 with no penalty. The highest penalty yielded the widest variation in input count. The strongest pattern is a reduction in width with higher penalties.

![Feature penalty sensitivity](results/figures/phase7/sensitivity_penalty.png)

**Width.** Mean F1 rose from 0.45115 at width 8 to 0.45249 at 16 and 0.45287 at 32. Doubling from 16 to 32 gained just 0.00038, smaller than either sample SD. This suggests a plateau in the standalone pilot. It does not establish the best width for the full hybrid.

![Embedding width sensitivity](results/figures/phase7/sensitivity_dimension.png)

## Reproduction

Use the pinned local environment, feature table, saved model checkpoints, embeddings, validation predictions and test files from Phases 3-6. Run from the project root.

    .venv\Scripts\python.exe -m src.significance
    .venv\Scripts\python.exe -m src.explain
    .venv\Scripts\python.exe -m src.sensitivity
    .venv\Scripts\python.exe -m src.report_sensitivity
    .venv\Scripts\python.exe -m pytest -q

The sensitivity command resumes from saved records after checking design hashes. The reporting command reads those records without fitting. To reproduce pilots from scratch use a separate working copy with the local input artifacts and an empty Phase 7 output directory. Preserve the original outputs for comparison.
