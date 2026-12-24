# Phase 6 | Scalability

## Findings

The highest mean average precision (AP) came from the January-September baseline. Among models fitted on identical July-September flights, M5 led at full size. M8 reduced the final fit time and RAM relative to M5, with lower AP and higher total cost for a single training cycle.

Full-size means across three seeds, with sample standard deviations for AP and F1, are shown below. See the [12 summaries](results/tables/scalability.csv) for all spreads and the [36 individual records](results/tables/scalability_runs.csv) for hardware, timing, metrics and prediction paths.

| Model | Training rows | AP ± SD | F1 ± SD | Fit (s) | Total (s) | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost Jan-Sep | 4,310,944 | 0.30706 ± 0.00169 | 0.36940 ± 0.00114 | 93.31 | 93.31 | 2,408 |
| XGBoost Jul-Sep | 1,484,267 | 0.28100 ± 0.00198 | 0.36231 ± 0.00116 | 33.32 | 33.32 | 1,588 |
| M5 | 1,484,267 | 0.29069 ± 0.00021 | 0.36339 ± 0.00058 | 93.10 | 1,147.95 | 2,068 |
| M8 | 1,484,267 | 0.28125 ± 0.00145 | 0.36286 ± 0.00045 | 50.58 | 1,362.56 | 1,232 |

### Training time

![Final fit by sample size](results/figures/phase6/train_time_seconds.png)

Larger samples took longer in every series. At full size M8 saved 42.53 seconds per fit compared with M5. The 257.14-second search exceeded that saving by about 215 seconds. At these rates it would take seven comparable fits reusing one mask to recover the search time, assuming stable timings and a suitable mask.

### Memory

![Peak process memory](results/figures/phase6/peak_ram_mb.png)

Raising the sample from 100k to 1.48M roughly doubled M5 memory use. M8 used about 40% less peak memory than M5 at full size. The largest absolute peak mean occurred for the 4.31M baseline. Monthly loading and prior tuning activity limit comparisons between processes.

### Predictive quality

![Average precision](results/figures/phase6/AP.png)

M5 improved from 0.2746 to 0.2907. Matched XGBoost and M8 rose through 1M and dipped slightly at full size. M8's final advantage over matched XGBoost was only 0.00026 AP. Phase 7 will assess statistical uncertainty. The extended baseline led even at 100k, so the different training months matter when interpreting the full-size comparison. These results cannot isolate the effect of season from other sampling differences.

### Inference

![Scoring rate](results/figures/phase6/predictions_per_second.png)

Throughput varied less than fit time as training size grew. Each model still had 300 boosting rounds with the same maximum depth. At full size M8 scored about 947,000 flights per second compared with 780,000 for M5. A live system would also need to compute the inputs.

### Feature count

![Selected features and AP](results/figures/phase6/features.png)

The GA retained 78 of 174 inputs. M8 led M5 at 100k, where all downstream rows had participated in mask selection, but lagged at both larger sizes. At full size the reduction cost about 0.00944 AP. The two 43-input baselines also differed substantially, so feature count alone is a poor guide to quality.

## Experiment design

The [configuration](configs/scalability.yaml) defines four model variants, three training sizes and three XGBoost seeds (42, 43, 44). All 36 records use a fixed November-December cohort of 934,540 flights. A decision threshold was selected independently on the 483,711 October flights for each fitted model, then applied to its test scores. No hyperparameters were selected from these test comparisons.

- Matched XGBoost, M5 and M8 use identical July-September rows at each size. Full means 1,484,267 flights. The extended January-September XGBoost series includes the strongest Phase 3 baseline and reaches 4,310,944 flights. Its smaller samples cover a different season mix.
- The July-September sequence begins with the original 80,000 July-August fit rows and 20,000 September scoring rows used for GA selection. This keeps every flight that informed the mask inside even the smallest downstream sample. The remaining rows enter in a fixed random order. The 100,000-flight point therefore overrepresents July-August compared with the natural full cohort. January-September uses its own uniform permutation. Each larger sample includes every row from the smaller sample. Training row hashes and the Phase 5 sample hashes verify these relationships.
- Sampling seed 42 is fixed across fits. Only downstream classifier randomness varies. The complete Phase 4 encoder and Phase 5 mask stay fixed. These experiments measure final classifier scaling given those assets, not a sweep of Transformer training sizes or GA populations. The hybrid curves share earlier January-June representation learning across all points. The original feature encoders are fitted separately on each training sample.
- Each fit uses the locked histogram XGBoost configuration (300 rounds, depth four, learning rate 0.05, row and column subsampling 0.8, six CPU threads). The positive class weight uses the current training ratio. All combinations are reported, including unfavorable results. The four previously measured full-size seed-42 records reuse saved predictions and scores from Phases 3 and 5. A separate timing pass on unlabeled inputs with the saved Phase 3 boosters isolates prediction time and checks equality against the saved scores. It does not change any predictions or thresholds.
- Sample standard deviations use two degrees of freedom. They describe variation across three downstream seeds for fixed samples. No confidence or significance claims follow from those spreads.

## Cost definitions

Training includes quantile matrix construction and boosting. The preprocessing column separately measures loading, indexing and encoding the downstream training matrix. Throughput uses model prediction calls on already prepared inputs, excluding storage I/O, upstream embedding extraction and thresholding. It is not live prediction throughput. Peak RAM is the process peak working set in MiB measured with psutil. It includes loading and evaluation. The imported seed-42 full-size baselines also include earlier trial activity. Peak process memory can stay high even for small fits because data are read in monthly blocks.

The end-to-end column is the prescribed sum of one Transformer fit, one July-December export, one GA search if applicable, and final XGBoost fit. M5 adds 992.83 + 62.02 seconds to each downstream fit. M8 adds a further 257.14 seconds for feature search. These are previously measured components, not repeated costs incurred in every run. Their values do not vary across downstream seeds. The export includes file verification, and the GA duration excludes the initial cost probes. The Transformer timing includes a slow third epoch. These estimates exclude raw data preparation, baseline tuning, test scoring and report generation.

The experiment runs locally on Windows, with Python 3.14.3, XGBoost 3.4.1, 16 logical CPUs and about 23 GiB RAM. CPU only, so GPU peak is recorded as unavailable. Phase 2 used Spark local[2] for origin congestion grouping and windows, Polars and NumPy for the remaining feature work. No model training or data preparation was distributed across machines.

## Reproduction

Use the project's pinned local environment with the Phase 1-5 inputs and original saved prediction files in place. Keep the earlier XGBoost checkpoints available for the initial prediction-only timing pass. Run one grid at a time, because workers reuse a scratch matrix.

    .venv\Scripts\python.exe -m src.scalability
    .venv\Scripts\python.exe -m src.report_scalability
    .venv\Scripts\python.exe -m pytest -q

The first command skips completed records and checks the design on restart. The second verifies checksums, flight alignment, thresholds and metrics from saved probabilities before generating tables and plots. The raw per-run JSON records preserve original measurement boundaries. For throughput analysis use the harmonized CSV and separate timing records. Preserve data/phase6 and results/predictions/phase6 locally alongside the earlier artifacts. The model weights of new scalability trials are temporary. Predictions, selection records and configurations support metric verification.
