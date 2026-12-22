# Phase 4 | Standalone TabTransformer (M4)

## Design

This implementation follows [Huang et al. (2020), TabTransformer](https://arxiv.org/abs/2012.06678) with project-specific dimensions. The [configuration](configs/tabtransformer.yaml) pins the seed, Phase 2 feature digest and training settings.

- Each flight supplies nine tokens in order of airline, origin, destination, route, flight number, month, day of week, departure hour and part of day. We used all nine listed inputs despite the eight-token illustration in the plan. Column-specific embedding ranges and learned column vectors distinguish fields. Values seen fewer than 20 times and unseen categories share that column's reserved index zero. July through December month values are all unseen. A column with no rare training values provides no direct training examples for its reserved vector.
- Embedding width 16, two residual transformer blocks with four heads each, post-layer normalization, GELU feed-forward width 32 and dropout 0.1 on residual branches. Attention operates across fields of a single flight. Flattening produces 144 contextual values.
- There are 30 numeric predictors. We omitted ordinal day of year to avoid extrapolating beyond the training period. Median duration imputation and standardization use training data only. The 174 concatenated values feed a hidden layer of width 64, GELU, dropout 0.1 and one logit. Sigmoid gives the score. Class-weighted scores are not calibrated probabilities.
- Phase 3 used 43 predictors. M4 uses 39, excluding season, airline-route, distance band and ordinal day. Differences in performance can reflect input selection and training windows as well as architecture. Keep the preregistered July-September XGBoost comparison for the hybrid.

## Protocol

The pilot sampled 100,000 January 1-June 23 flights without replacement. Weighted training loss fell from 1.04448 to 1.01621 over three epochs. Best June AP was 0.39220 versus prevalence 0.23819. The full model started independently with its own preprocessing on 2,710,755 January 1-June 23 flights. Both runs held out June 24-30 (115,922 flights). This is retrospective model selection, with no gap between training and holdout service dates.

Both runs used CPU PyTorch with four threads, seed 42, AdamW, learning rate 0.001, batch size 1,024 and BCE with logits. Positive weight equals the training negative-to-positive ratio. Full training stops after three epochs without a higher June AP or 15 epochs. The earliest highest AP checkpoint is reloaded and frozen. Training time includes June scoring and checkpoint updates. The cloud T4 was unavailable to this workspace. GPU memory is inapplicable.

## Results

The 195,505-parameter model stopped after four epochs. Full training took 992.83 seconds on CPU and peaked at 1,476.54 MiB of process RAM. June AP peaked at 0.39295 in epoch one. Training loss continued to improve as June AP fell to 0.37797, consistent with overfitting. The epoch-one checkpoint was restored.

October AP was 0.19247 and the frozen threshold was 0.467462. On 934,540 November-December flights, AP was 0.28577, ROC-AUC 0.66271, F1 0.36659, precision 0.26059, recall 0.61796 and accuracy 0.61715. M4 detected 103,536 delayed flights, missed 64,008 and generated 293,779 false positives. Its AP was above July-September XGBoost (0.27890) and below January-September XGBoost (0.30795). These descriptive differences do not establish a benefit from the hybrid. M5 will test that directly.

[Combined baseline and M4 results](results/tables/baselines_and_m4.csv)

![Loss and June AP](results/figures/phase4/learning.png)

![Final precision-recall and confusion matrix](results/figures/phase4/transformer_standalone.png)

## Artifacts

- [Pilot](results/metrics/phase4/pilot.json) and [full training](results/metrics/phase4/m4.json) records include checkpoint hashes, resource use and epoch history. Local checkpoints and June probabilities are under data/phase4.
- The [embedding manifest](results/metrics/phase4/embeddings.json) gives monthly file paths and hashes. Load the NPZ files with numpy.load(path, allow_pickle=False). Each holds FLIGHT_ID, contextual (float16, 144 columns) and numeric (float32, 30 normalized inputs in manifest order). Join by FLIGHT_ID with one-to-one coverage checks. Labels are stored separately in the pinned feature table.
- M4 inference uses full precision. Half-precision embeddings are for downstream training. The exporter checks each ID against Phase 1, checks shapes and finite values, reads back all arrays and recomputes a batch per month from a separately reloaded checkpoint.
- The [October decision](results/metrics/phase4/october.json) maximizes F1 using the Phase 3 harness. It is recorded before scoring November-December. [Test metrics](results/metrics/phase4/test.json) include model inference and encoding time, including conversion for embedding storage but excluding file I/O.
- Local weights, monthly arrays and row-level predictions are ignored by Git. Preserve them with the tracked records.

## Reproduction

In a separate clean experiment workspace with the Phase 2 table and empty Phase 4 output folders, run these commands once.

    .venv\Scripts\python.exe -m src.train_transformer pilot
    .venv\Scripts\python.exe -m src.train_transformer full
    .venv\Scripts\python.exe -m src.export_transformer

To rebuild the report from existing saved predictions without scoring again, run the following command.

    .venv\Scripts\python.exe -m src.export_transformer report
