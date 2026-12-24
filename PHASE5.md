# Phase 5 | Core hybrid, feature selection and controls

December 23-24, 2026. This experiment asks whether a frozen TabTransformer representation improves a matched XGBoost model and whether genetic selection adds value beyond dropping the same number of inputs at random.

## Held-out results

**The full hybrid improved AP over matched XGBoost, but the GA did not improve AP over the full hybrid or any of the ten random controls.** The difference between M8 and the matched baseline is small. Phase 7 must assess uncertainty before drawing conclusions about significance.

| Model | Inputs | AP | F1 | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Matched XGBoost | 43 | 0.27890 | 0.36241 | 0.64350 | 0.25223 |
| M4 standalone | 39 | 0.28577 | 0.36659 | 0.61796 | 0.26059 |
| M5 full hybrid | 174 | 0.29091 | 0.36291 | 0.67756 | 0.24782 |
| M6 original with GA | 16 | 0.27781 | 0.35869 | 0.71383 | 0.23953 |
| M7 random subsets, mean | 78 | 0.29637 | 0.36460 | 0.66648 | 0.25111 |
| M7 sample SD | 0 | 0.00740 | 0.00232 | 0.02658 | 0.00359 |
| M8 FlightFormer-GA | 78 | 0.28094 | 0.36323 | 0.66754 | 0.24950 |

[Comparison table](results/tables/hybrid_comparison.csv) and [all 13 runs](results/tables/phase5.csv). M8 gained 0.00204 AP over the matched baseline, lost 0.00996 against M5 and lost 0.01543 against the mean random subset. The extended January-September XGBoost comparison from Phase 3 achieved 0.30795 AP. Keep the original comparison fixed. Do not select the highest random test score for deployment.

M8 kept 62 embedding coordinates and 16 numeric features, reducing the downstream input count by 55.2%. The final fit fell from 91.12 seconds to 52.19 seconds, but M8 search added 257.14 seconds before refitting. M6 used 243 unique evaluations with 57 cache hits in 61.60 seconds. M8 used 271 unique evaluations with 29 hits. Total benchmark, sampling and search time was 323.81 seconds. The September objective rewards smaller sets and uses a lighter model. It does not guarantee better performance in winter.

![Fitness histories and random subsets](results/figures/phase5/search_and_controls.png)

**Timing caveat.** M7-10 recorded 20,593.52 seconds for fitting and 53,133.88 seconds for inference including I/O across an interrupted session. The exact cause is unverified. Raw timings remain in the tables. The ten-fit median was 49.27 seconds. A separate [training-only repeat](results/metrics/phase5/timing_repeat.json) took 49.35 seconds and reproduced the identical model SHA-256. No test scores were regenerated. Use the median for typical M7 time and repeat timing experiments in Phase 6.

## Fixed comparison

All final fits use 1,484,267 July-September flights, seed 42, 300 histogram trees of depth 4, learning rate 0.05, row and column sampling 0.8, six CPU threads and the same training negative-to-positive weight ratio. These settings come from [matched XGBoost](results/metrics/phase3/xgboost_matched.json). The common evaluation harness selects each threshold by delayed-class F1 on all 483,711 October flights and freezes it before evaluating 934,540 November-December flights. The Phase 3 matched XGBoost model remains the preregistered AP reference for M8.

- **M5** uses all 144 float16 contextual values cast back to float32 plus the 30 numeric values standardized during Phase 4. Each file digest and the complete flight ID sequence are checked. This fit and its saved test predictions preceded the GA. The transformer was not retrained.
- **M6** selects from the 43 original Phase 2 features. Ordinal vocabulary and duration imputation are fitted on the July-August sample for fitness, then refitted on July-September for final training. Unknown categories use zero.
- **M7** uses ten different uniform random subsets of the M8 size, drawn without replacement within each subset. The XGBoost seed stays fixed to isolate subset variation. Report all ten and their mean and sample standard deviation. These are not ten independent training seeds.
- **M8 (FlightFormer-GA)** uses the best penalized September mask on the M5 inputs. The [locked masks](results/metrics/phase5/masks.json) are zero-based indices. The October records contain the corresponding ordered column names. Individual embedding coordinates are influenced by other tokens through attention, so selecting a dimension does not isolate a causal raw feature.

## Search protocol

Both searches reuse identical samples of 80,000 July-August training rows and 20,000 September scoring rows drawn uniformly without replacement. DEAP tournament size 3, population 20, 15 generations including the first population, two elites, crossover probability 0.8, uniform exchange probability 0.5, mutation probability 0.02 per bit. Empty chromosomes are repaired by activating one bit. Cache by binary mask within each search. Fitness equals September AP minus 0.02 times the fraction selected. No October or final labels enter this objective.

One depth-4 100-tree probe per representation projected 195 and 522 seconds for 300 evaluations. The larger projection exceeded the configured 300-second search budget. Both searches used 30-tree depth-4 XGBoost fitness models with eta 0.1 and class weighting. These are surrogate models. Final fits retain 300 trees. Each probe used an alternating mask, excluded from selection. See [benchmark](results/metrics/phase5/benchmark.json) and [configuration](configs/hybrid.yaml).

## Resource accounting

Model fit and inference in [the detailed table](results/tables/phase5.csv) are downstream classifier times. The separate inference-with-I/O field also includes reading the files, verifying IDs and preparing inputs. Peak RAM is the process peak during the final model workflow, including data preparation and scoring. The two search records include separate search peak RAM and elapsed seconds. The end-to-end cost of a new hybrid also includes the M4 training run (992.83 seconds) and embedding export with verification (62.02 seconds). These were shared and were not incurred anew per control. The M4 run included one unusually slow epoch. Timing from this single run should not be treated as a scalability estimate.

## Reproduction

Preserve the published folders data/phase5, data/embeddings and results/predictions/phase5 with the recorded manifests. Only load trusted local model artifacts. From the repository root, reproduce the comparison without model inference using the following command.

    .venv\Scripts\python.exe -m src.report_hybrid

The audit also requires the original matched XGBoost test predictions. To regenerate a single diagnostic figure from saved scores, use the following example.

    .venv\Scripts\python.exe -c "from src.hybrid import report_one; report_one('M8')"

For independent reproduction use a separate workspace with the same Phase 1-4 inputs, manifests, predictions and environment. Start with empty Phase 5 output directories. The recorded workflow refuses to overwrite completed tests or a completed search. Run sequentially because final fitting reuses a shared memory-mapped scratch matrix.

    $env:POLARS_MAX_THREADS='4'
    $env:OPENBLAS_NUM_THREADS='1'
    $env:OMP_NUM_THREADS='6'
    .\.venv\Scripts\python.exe -m src.hybrid M5
    if ($LASTEXITCODE) { throw 'M5 failed' }
    .\.venv\Scripts\python.exe -m src.optimization.search
    if ($LASTEXITCODE) { throw 'Search failed' }
    foreach ($key in @('M8','M6') + (1..10 | ForEach-Object { 'M7-{0:D2}' -f $_ })) {
        .\.venv\Scripts\python.exe -m src.hybrid $key
        if ($LASTEXITCODE) { throw "$key failed" }
    }
    .\.venv\Scripts\python.exe -m src.report_hybrid

The budget rule uses measured speed. On a faster machine set both search round counts to 30 in a separate reproduction configuration to match this run. Preserve the original frozen artifacts and report any differences.
