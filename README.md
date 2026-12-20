# FlightFormer-GA

Flight delay prediction using a TabTransformer-to-XGBoost hybrid with optional genetic algorithm feature selection.

Track phase progress and acceptance gates in [IMPLEMENTATION_TRACKER.md](./IMPLEMENTATION_TRACKER.md).

## Environment

- Windows 11
- Python 3.14.3
- CPU smoke-test environment: 16 logical CPUs, 23 GB RAM
- PyTorch 2.16.0+cpu imports successfully; CUDA is unavailable on this machine
- SHAP cannot currently import because Windows Application Control blocks a scikit-learn native DLL it requires
- Local hardware: 16 logical CPUs and about 23 GB RAM; use a Colab/Kaggle GPU for TabTransformer training if approved, with XGBoost and GA on CPU
- Create the virtual environment with `py -m venv .venv`
- Install dependencies with `.venv\Scripts\python.exe -m pip install -r requirements-lock.txt`

## Decisions pending instructor approval

- Dataset: Kaggle "2015 Flight Delays and Cancellations"
- Target: `IS_DELAYED = 1` when departure delay is at least 15 minutes
- Prediction cutoff: day-ahead schedule plus outcomes completed through the previous day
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

## Before engineering features

Confirm the forecast timestamp and outcome availability with the instructor. For a forecast issued during D-1, use completed observations through D-2 at latest and check actual availability. Use only the known schedule for congestion, including flights later cancelled where applicable. Compute historical delay minutes from a separate restricted outcome table and expose only lagged aggregates. Fit duration imputation and category vocabularies on the appropriate training window only. The current source has one missing scheduled duration after cleaning.
