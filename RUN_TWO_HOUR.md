# Install and run: the two-hour experiment

This is the main experiment. The original day-ahead study has its own instructions in `README.md`.

| You want to | Command | Data needed | Time |
|---|---|---|---|
| Read the results | open `CORRECTED_RESULTS.md` | none | - |
| Redraw the figures and tables | `python -m src.make_figures` and `python -m src.write_report` | none | under a minute |
| Rebuild the scores from the trained models | `python -m src.reproduce saved` | all files below | about 30 minutes on 2 CPU cores |
| Retrain everything | `python -m src.reproduce full` | all files below | about 8 hours on 2 CPU cores (estimate) |

## 1. Install

Use Python 3.11 or newer, with Git and Git LFS.

```bash
git clone -b validation-2016 https://github.com/snazish245/FlightFormer-GA.git
cd FlightFormer-GA
git lfs install
git lfs pull --include="data/processed/features_v1.parquet"
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-two-hour.txt
```

On a Mac, XGBoost and LightGBM also need `brew install libomp`.

## 2. Get the data

| File | Source | Put it at |
|---|---|---|
| `flights.csv` (2015) | [Kaggle, 2015 Flight Delays and Cancellations](https://www.kaggle.com/datasets/usdot/flight-delays) | `data/raw/flights.csv` |
| January-March 2016 | US Bureau of Transportation Statistics, commands below | `data/raw/2016/` |
| `features_v1.parquet` | this repository, through Git LFS | already in place |

```bash
mkdir -p data/raw/2016
for m in 1 2 3; do
  curl -L --fail -o data/raw/2016/bts_2016_$m.zip "https://www.transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2016_$m.zip"
done
```

## 3. Rebuild the scores

```bash
python -m src.reproduce saved
```

This uses the trained models in `models/two_hour`. It rebuilds the inputs, checks them against December 2015, scores
November-December 2015 and January-March 2016, and ends with `PUBLISHED SCORES REPRODUCED`. It needs about 8 GB of memory and
15 GB of free disk space. If it stops, run it again: finished steps are skipped.

## 4. Tests

```bash
python -m pytest -q tests/test_two_hour.py tests/test_clean_aircraft.py tests/test_live_features.py tests/test_blocks.py tests/test_improve.py tests/test_improve_ga.py tests/test_shorthorizon.py
```

## How the code fits together

| Step | File | What it does |
|---|---|---|
| 1 | `src/two_hour_hybrid.py` | Schedule and history inputs, category codes |
| 2 | `src/live_features.py` | Airport conditions and the aircraft's earlier flights, using only events at least two hours before departure |
| 3 | `src/clean_aircraft.py` | Finds late aircraft swaps, hides that information, trains the classifiers |
| 4 | `src/flightformer2.py` | FT-Transformer with temporal attention, trained on earlier months only |
| 5 | `src/two_hour_final.py` | Genetic algorithm (`genetic`), thresholds, Optuna |
| 6 | `src/sequence_control.py`, `src/final_ablation.py` | XGBoost with sequences, LightGBM, GA sensitivity |
| 7 | `src/unseen_2016.py`, `src/unseen_score.py` | Builds and scores the unseen 2016 data, including the Fusion model |
| 8 | `src/significance_blocks.py` | p-values from resampling seven-day blocks, with Holm's adjustment |
| 9 | `src/clean_shap.py`, `src/size_sensitivity.py`, `src/scaling.py` | SHAP, training size, time and memory (`scaling.py` runs on Linux only) |
| 10 | `src/make_figures.py`, `src/write_report.py` | Figures and `CORRECTED_RESULTS.md` |

## Where each required analysis is

| Course requirement | Where |
|---|---|
| Architecture diagram | `results/figures/two_hour/fig1_architecture` |
| Comparison with baselines (XGBoost, LightGBM) | `CORRECTED_RESULTS.md`, `fig2_results`, `fig3_confusion_matrix` |
| Accuracy, precision, recall, F1 | `CORRECTED_RESULTS.md` |
| Training time, memory, scalability | `CORRECTED_RESULTS.md`, `fig7_scalability` |
| Sensitivity (plot) | `fig4_sensitivity` |
| SHAP (chart) | `fig5_shap` |
| Ablation (table) | `CORRECTED_RESULTS.md`, `fig6_ablation` |
| Statistical significance (p-values) | `CORRECTED_RESULTS.md`, `fig2_results` |
| Logistic regression and random forest baselines | day-ahead study only: `PHASE3.md` |

`FINAL_RESULTS.md`, `TWO_HOUR_RESULTS.md`, `results/horizon2` and `results/two_hour/final` contain scores from **before** the leak was fixed.
They are kept as a record and must not be quoted.
