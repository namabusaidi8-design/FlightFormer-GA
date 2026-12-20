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
- Install dependencies with `.venv\Scripts\python.exe -m pip install -r requirements.txt`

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

The command uses the first 10,000 eligible flights from `data/raw/flights.csv` when available: it drops cancelled flights and missing departure delays, creates the 15-minute target, and uses only scheduled numeric features. It trains a small pure-Python logistic-regression baseline, saves test predictions to `results/predictions/phase0_smoke.csv`, and appends one row to `results/metrics/runs.csv`. If the real flights file is absent, it falls back to a deterministic synthetic CSV for development tests.

## Phase 1: data audit and splits

Place the approved Kaggle files at:

- `data/raw/flights.csv`
- `data/raw/airlines.csv`
- `data/raw/airports.csv`

Dataset source: [Kaggle 2015 Flight Delays and Cancellations](https://www.kaggle.com/datasets/usdot/flight-delays). Raw files are ignored by Git. The audit records their local file timestamps, sizes, and SHA-256 hashes; file timestamps are not independently verified download dates. Check the dataset's current license/redistribution terms before sharing data or results.

Run:

```powershell
.venv\Scripts\python.exe -m src.data
```

This creates `data/processed/flights.parquet`, a row-level `data/processed/splits.parquet` keyed by `FLIGHT_ID`, and `results/metrics/data_audit.md`. Cancelled flights and missing departure delays are removed, and post-decision delay/arrival columns are blocked from the feature matrix.

The current source has numeric airport IDs in October. To normalize them, provide the authoritative BTS crosswalk at `data/raw/bts_airport_ids.csv` with columns `AIRPORT_ID,IATA_CODE`, covering every numeric ID. Without it, the pipeline records the unresolved IDs in the audit and Phase 1 remains open; a partial crosswalk causes the pipeline to fail rather than silently leave IDs unmapped.