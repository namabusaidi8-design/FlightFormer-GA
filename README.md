# FlightFormer-GA

Flight delay prediction using a TabTransformer-to-XGBoost hybrid with optional genetic algorithm feature selection.

## FlightFormer-Fusion: delays two hours before departure (main experiment)

- **Final results:** [RICHER_INPUTS_RESULTS.md](RICHER_INPUTS_RESULTS.md)
- **Earlier version and its tests:** [CORRECTED_RESULTS.md](CORRECTED_RESULTS.md)
- **Leakage audit:** [LEAKAGE_AUDIT_TWO_HOUR.md](LEAKAGE_AUDIT_TWO_HOUR.md)
- **Related work and what is new:** [RELATED_WORK.md](RELATED_WORK.md)
- **Install, data and run instructions:** [RUN_TWO_HOUR.md](RUN_TWO_HOUR.md)
- **Figures:** [results/figures/two_hour](results/figures/two_hour)
- **Trained models:** [models/richer](models/richer) (final), [models/two_hour](models/two_hour) (earlier version)

**FlightFormer-Fusion** is the final hybrid. It averages a temporal FT-Transformer and an XGBoost that sees the same flight sequences. Both use 255 inputs, including aircraft timing, airport load, delay history, weather and forecasts.
On October-December 2016, scored once on 1.37 million flights no model had seen:

| Model | Average precision | F1 | Accuracy |
|---|---|---|---|
| XGBoost | 62.7% | 55.9% | 84.9% |
| FlightFormer-Fusion, earlier version (146 inputs) | 64.3% | 57.5% | 85.6% |
| **FlightFormer-Fusion, final** | **65.4%** | **58.2%** | **85.6%** |

**Selective Fusion**, a faster version, runs the Transformer only on the half of the flights it is expected to help. It is 1.8 times faster and loses 0.05 points of average precision. The main results always use the full Fusion. FlightFormer-GA, the original design with a genetic algorithm, is kept as a comparison.

![Architecture](results/figures/two_hour/fig21_final_architecture.png)

The rest of this file describes the original **day-ahead** study, which is unchanged.

Track phase progress and acceptance gates in [IMPLEMENTATION_TRACKER.md](./IMPLEMENTATION_TRACKER.md).

## Teammate quick start

Install Git, Git LFS and Python 3.14. The tested environment uses Windows and Python 3.14.3. Run these commands from a folder where you want a new copy.

```powershell
git lfs install
git clone https://github.com/snazish245/FlightFormer-GA.git
cd FlightFormer-GA
git lfs pull
py -3.14 -m src.verify_bundle
```

The checkout contains about 2 GB of files, including about 1.5 GB through Git LFS. Allow extra disk space for Git's local copies and Python dependencies. Verification uses only the Python standard library and checks the saved files without loading models. If you already cloned without Git LFS, install it and run `git lfs install` and `git lfs pull` inside the project.

Start with [Phase 7 findings](PHASE7.md), [model comparisons](results/tables/ablation.csv), [scalability](PHASE6.md) and [figures](results/figures). The repository includes all saved predictions, frozen decisions, available checkpoints, the processed cohort, split assignments, feature table and six monthly embeddings. The original training scripts discarded some temporary models, including new Phase 6 fits. Their saved scores and settings are included.

### Run the checks

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pytest -q -rs
```

Two raw-source checks require the original files described in Phase 1 below. The saved-results checks run without raw downloads or retraining. To recompute the paired statistics from the saved predictions, run `.\.venv\Scripts\python.exe -m src.significance`. This regenerates the corresponding tables and JSON locally. Use a separate working copy for retraining because the scripts protect existing results. Only load model files from a trusted checkout.

Raw source downloads, temporary training matrices, intermediate feature work, runtime installations and virtual environments stay local. Git LFS downloads count toward the repository owner's bandwidth. For a quick review without downloading data, open the reports and figures on GitHub.

## Environment

- Windows 11
- Python 3.14.3
- CPU smoke-test environment: 16 logical CPUs, 23 GB RAM
- PyTorch 2.14.1+cpu imports successfully; CUDA is unavailable on this machine
- SHAP 0.54.1 works with scikit-learn 1.9.1 on this Windows machine. Use the pinned environment.
- Local hardware: 16 logical CPUs and about 23 GB RAM; use a Colab/Kaggle GPU for TabTransformer training if approved, with XGBoost and GA on CPU
- Create the virtual environment with `py -m venv .venv`
- Install dependencies with `.venv\Scripts\python.exe -m pip install -r requirements-lock.txt`

## Project scope approved per project lead, due December 30, 2026

- Dataset: Kaggle "2015 Flight Delays and Cancellations"
- Target: `IS_DELAYED = 1` when departure delay is at least 15 minutes
- Prediction cutoff: 12:00 UTC on D-1, history through D-2 subject to availability
- Primary metric: average precision
- Core model: TabTransformer embeddings followed by XGBoost

## Phase 0 smoke test

```powershell
.venv\Scripts\python.exe -m src.run_smoke
```

The command uses the first 10,000 eligible flights from `data/raw/flights.csv` from the required source file: it drops cancelled flights and missing departure delays, creates the 15-minute target, and uses only scheduled numeric features. It trains a small pure-Python logistic-regression baseline, saves test predictions to `results/predictions/phase0_smoke.csv`, and appends one row to `results/metrics/runs.csv`. Missing real data stops the run. Synthetic tests must omit the source and explicitly set `allow_synthetic: true`. Existing predictions are preserved with a unique suffix for reruns. The logged January 1 smoke uses a random split and is only a pipeline check.

## Phase 1: data audit and splits

Place the approved Kaggle files at:

- `data/raw/flights.csv`
- `data/raw/airlines.csv`
- `data/raw/airports.csv`

Dataset source: [Kaggle 2015 Flight Delays and Cancellations](https://www.kaggle.com/datasets/usdot/flight-delays). Raw files are ignored by Git. The audit records their local file timestamps, sizes, and SHA-256 hashes; file timestamps are not independently verified download dates. Check the dataset's current license/redistribution terms before sharing data or results.

Download the [October 2015 BTS reporting carrier archive](https://www.transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2015_10.zip) to `data/raw/bts_201510.zip`. The crosswalk builder checks its SHA-256 and combines origin and destination ID/code pairs from that month. Retrieved December 20, 2026.

```powershell
.venv\Scripts\python.exe -m src.data.crosswalk
.venv\Scripts\python.exe -m src.data
.venv\Scripts\python.exe -m pytest -q -rs
```

The pipeline rejects unresolved airport identifiers and checks the saved Parquet schema and contents. Keep the CSV ordering fixed because FLIGHT_ID is the zero-based source row index. Compare the source hashes, row counts and split hash with results/metrics/data_audit.md before training. The real-data integration test requires the BTS archive and generated data. Git excludes the root dataset directory and new prediction CSVs. Preserve run-specific predictions with the run log in approved storage.

## Phase 2 feature engineering

[Definitions, availability assumptions, commands and results](PHASE2.md). The versioned table is data/processed/features_v1.parquet. See results/metrics/features_v1.json for the schema and hashes.

D is the origin-local scheduled departure date. For June 10, issue at 12:00 UTC June 9. A seven-day history spans June 2-8 inclusive. Only use outcomes available by issue time. Use src/data/policy.py for these rules. The archive has no publication timestamps. Exclude unknown availability unless a documented and reviewed simulation is used. A date shift alone cannot guarantee live availability. Use only the known schedule for congestion, including flights later cancelled where applicable. Compute historical delay minutes from a separate restricted outcome table and expose only lagged aggregates. Fit duration imputation and category vocabularies on the appropriate training window only. The current source has one missing scheduled duration after cleaning.

## Provenance verified December 20, 2026

The [Kaggle metadata](https://api.kaggle.com/v1/datasets/view/usdot/flight-delays) identifies usdot/flight-delays version 1 as CC0 public domain. The three local files matched the SHA-256 digests of all three members of the [published version 1 archive](https://api.kaggle.com/v1/datasets/download/usdot/flight-delays?datasetVersionNumber=1). The original download date is unknown. The verification archive SHA-256 is 112a41f4e1a5300f570fb0eec5ba5fd11965bcdf67be9431179bb011f3493c14. See results/metrics/data_audit.md for individual hashes. Credit DOT/BTS and Kaggle in the report. The separate BTS archive is linked above and verified in src/data/crosswalk.py. Do not assume Kaggle's license covers that archive.

The pinned raw and split hashes in src/data/policy.py protect IDs and assignments. Changing Parquet serialization can change the byte hash. Review any mismatch before changing the expected digest.

## Runtime verification

Run these commands from the repository root after Phase 1. For Spark use a full Java 21 runtime with JAVA_HOME configured, or extract the [tested Windows Temurin runtime](https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.13.1%2B2/OpenJDK21U-jre_x64_windows_hotspot_21.0.13.1_2.zip) under data/temurin21 after verifying SHA-256 e15ee1e54a5a3b38027a09cedfa87bc3348d7dd3ce50866dd3d9671d7fffc6c1.

    .venv\Scripts\python.exe -m src.verify_runtime shap
    .venv\Scripts\python.exe -m src.verify_runtime spark

Local checks passed with Python 3.14.3. TreeSHAP reconstructed 40 synthetic XGBoost margins. Spark 4.3.0 with Java 21.0.13.1 and local[2] counted all partitions and checked a lagged range window. Spark warned about missing native Hadoop utilities and pandas 3 compatibility. Windows writes and pandas conversion were not tested. Phase 1 still uses Polars.

For cloud verification open [verify_gpu.ipynb](notebooks/verify_gpu.ipynb) in a GPU-enabled Colab or Kaggle session. Run the cell and preserve its JSON output. It checks a real transformer training step on synthetic tensors. The [reported Tesla T4 run](results/metrics/gpu_check_2026-12-21.json) passed on synthetic inputs. Recheck the runtime before full training.

## Phase 3 baseline evaluation

See the [six-model comparison and reproduction commands](PHASE3.md), [results table](results/tables/baselines.csv) and [October decision registry](results/metrics/phase3/frozen.json). Use the saved November-December predictions for downstream comparisons. Run `.venv\Scripts\python.exe -m src.report_baselines` to regenerate the table and figures locally.

## Phase 4 standalone TabTransformer

See the [training protocol and reproduction instructions](PHASE4.md), [combined comparison](results/tables/baselines_and_m4.csv) and [July-December embedding manifest](results/metrics/phase4/embeddings.json). Preserve the local checkpoint, embedding files and test predictions for downstream experiments.

## Phase 5 hybrid and GA

See [methodology and interpretation](PHASE5.md), [comparison](results/tables/hybrid_comparison.csv), [individual runs](results/tables/phase5.csv) and [search and random controls](results/figures/phase5/search_and_controls.png). Use `.venv\Scripts\python.exe -m src.report_hybrid` to audit saved predictions. The model checkpoints and prediction files are included in the team snapshot.

## Phase 6 scalability

See the [five charts and interpretation](PHASE6.md), [summaries](results/tables/scalability.csv) and [36 runs](results/tables/scalability_runs.csv). Run `.venv\Scripts\python.exe -m src.scalability` followed by `.venv\Scripts\python.exe -m src.report_scalability` with the local artifacts described in Phase 6. The experiment varies downstream training size and XGBoost seed with fixed embeddings and GA selection.

## Phase 7 validation

See the [analysis and reproduction instructions](PHASE7.md), [significance results](results/metrics/phase7/significance.json), [ablation table](results/tables/ablation.csv), [sensitivity pilots](results/tables/sensitivity.csv) and [SHAP and sensitivity figures](results/figures/phase7). The paired day bootstrap did not establish an AP gain for M8 over matched XGBoost.
