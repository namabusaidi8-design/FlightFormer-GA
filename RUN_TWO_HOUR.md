# Install and run: FlightFormer-Fusion, two hours before departure

This is the main experiment. The original day-ahead study has its own instructions in `README.md`.

| You want to | Command | Data needed | Time |
|---|---|---|---|
| Read the final results | open `RICHER_INPUTS_RESULTS.md` | none | - |
| Read the earlier version's results | open `CORRECTED_RESULTS.md` | none | - |
| Redraw the figures and tables | `python -m src.make_figures` and `python -m src.write_report` | none | under a minute |
| Rebuild the earlier version's scores from the trained models | `python -m src.reproduce saved` | all files below | about 30 minutes on 2 CPU cores |
| Retrain the earlier version | `python -m src.reproduce full` | all files below | about 8 hours on 2 CPU cores (estimate) |

## 1. Install

Use Python 3.11 or newer, with Git and Git LFS.

```bash
git clone -b richer-inputs https://github.com/snazish245/FlightFormer-GA.git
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

To repeat the extra Fusion checks afterwards (several hours, because it trains more models):

```bash
export TWO_HOUR_WORK=data/two_hour_clean TWO_HOUR_OUT=results/two_hour_clean
python -m src.fusion_study quick
python -m src.fusion_study long
python -m src.team_ideas
for s in gate ablation swarm retune lengths; do python -m src.roadmap $s; done
```

## 4. Tests

```bash
python -m pytest -q tests/test_two_hour.py tests/test_fusion_modes.py tests/test_column_order.py tests/test_routing_rules.py tests/test_extra_features.py tests/test_weather.py tests/test_flight_keys.py tests/test_alerts.py tests/test_richer_policy.py tests/test_clean_aircraft.py tests/test_live_features.py tests/test_blocks.py tests/test_improve.py tests/test_improve_ga.py tests/test_shorthorizon.py
```

## Choosing a hybrid

```bash
export TWO_HOUR_WORK=data/two_hour_clean TWO_HOUR_OUT=results/two_hour_clean
python -m src.fusion_modes --fusion fixed      # or optimised, adaptive, feature
python -m src.fusion_modes --fusion compare    # table of all four
```

Without `--fusion`, the `"fusion"` line in `configs/fusion_modes.json` decides. Every hybrid uses the same two published experts, data and scoring code. Its settings and any
model of its own are in `models/hybrids/<fusion>`. `adaptive` and `feature` train again and take about 5 and 60 minutes on two processor cores.

## Second unseen test (April-June 2016)

Run the extra Fusion checks and all four hybrids above first, because this test scores the models they save. Download months 4, 5 and 6 in the same way as months 1-3, then:

```bash
python -m src.later_2016 build
python -m src.later_2016 check    # the same code must give the published January-March scores
python -m src.later_2016 score    # refuses to run if the result file exists
python -m src.later_2016 baselines    # adds Random Forest and Logistic Regression
```

## Routing rules and third unseen test (July-September 2016)

```bash
python -m src.evidence disagreement
python -m src.evidence routing
python -m src.evidence timing
python -m src.final_2016 build    # needs months 1-9 of 2016 in data/raw/2016
python -m src.final_2016 check
python -m src.final_2016 score    # refuses to run if the result file exists
```

## The final model: weather and richer inputs

Needs the 12 monthly flight files of 2016 in `data/raw/2016`, and airport weather in `data/weather`. `bash tools/get_new_data.sh` downloads October-December 2016 and the weather (several hours; it can be
stopped and continued). The results here used the 43 busiest airports in its list.

```bash
python -m src.flight_keys archives                          # checks every monthly file
python -m src.flight_keys identify                          # flight identities for the periods already built
python -m src.richer build_last                             # October-December 2016
python -m src.extra_features --last 12                      # aircraft timing, airport load, history
python -m src.extra_features --legs --last 12               # connected aircraft sequences
python -m src.weather_features --last 12
python -m src.broken_links prepare                          # hides aircraft inputs of broken links, writes data/linked
for p in "two_hour_clean 2015" "unseen 2016_1" "unseen_later 2016_2" "unseen_last 2016_3" "unseen_final 2016_4"; do set -- $p; cp data/$1/weather.npy data/linked/$2/; done
cp data/two_hour_clean/weather.json data/linked/2015/

export TWO_HOUR_WORK=data/linked/2015 TWO_HOUR_OUT=results/two_hour_linked
python -m src.richer screen && python -m src.richer weather && python -m src.richer tune    # which inputs and settings help
python -m src.richer_transformer train                      # about 60 minutes on two cores
python -m src.richer_final fit                              # about 25 minutes
python -m src.richer_final check                            # January-September 2016
python -m src.richer_final score                            # October-December 2016, once
python -m src.alerts times && python -m src.alerts richer   # real-time alerts
python -m src.richer_ablation run && python -m src.richer_ablation report   # which inputs matter, about 75 minutes
python -m src.richer_policy run                             # Selective Fusion, calibration, alert settings
python -m src.richer_baselines                              # Random Forest and Logistic Regression on the final test
python -m src.richer importance && python -m src.richer swarm   # SHAP values of the final XGBoost
python -m src.richer_benchmark predict                      # speed and memory
for n in 500000 1000000 2000000; do python -m src.richer_benchmark size $n; done   # training size, about 60 minutes
python -m src.richer_more transformers && python -m src.richer_more trees && python -m src.richer_more score   # three training runs, no-aircraft models, about 4 hours
python -m src.late_reports 15 && python -m src.late_reports 30                      # reports arriving late
python -m src.richer_report && python -m src.make_figures
```

With 8 GB of memory, run one step at a time. The trained models are in `models/richer`; copy them to `data/linked/2015` to skip the two training steps.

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
| 10 | `src/fusion_study.py` | Fusion weights, adaptive fusion, no-aircraft test, seeds, Random Forest, Logistic Regression, whole-model SHAP |
| 11 | `src/fusion_modes.py`, `configs/fusion_modes.json` | One switch for four hybrids: `fixed`, `optimised`, `adaptive`, `feature` |
| 12 | `src/roadmap.py`, `src/team_ideas.py` | Calibration, first gates, sequence length, Transformer settings, ablation, groups, bigger averages |
| 13 | `src/later_2016.py` | Second unseen test, April-June 2016 (`VALIDATION_PLAN_APR_JUN_2016.md`) |
| 14 | `src/selective_fusion.py` | Faster version: the Transformer runs only on uncertain flights (`scores`, then `speed`) |
| 15 | `src/evidence.py` | Disagreement, two routing rules, paired timing (`disagreement`, `routing`, `timing`) |
| 16 | `src/final_2016.py` | Third unseen test, July-September 2016 (`build`, `check`, `score`; `VALIDATION_PLAN_JUL_SEP_2016.md`) |
| 17 | `src/make_figures.py`, `src/write_report.py` | Figures and `CORRECTED_RESULTS.md` |

## Where each required analysis is

| Course requirement | Where |
|---|---|
| Architecture diagram | `results/figures/two_hour/fig1_architecture` |
| Comparison with baselines (XGBoost, LightGBM) | `CORRECTED_RESULTS.md`, `fig2_results`, `fig3_confusion_matrix` |
| Accuracy, precision, recall, F1 | `CORRECTED_RESULTS.md` |
| Training time, memory, scalability | `CORRECTED_RESULTS.md`, `fig7_scalability` |
| Sensitivity (plot) | `fig4_sensitivity`, `fig8_fusion_weights`, `fig13_settings` |
| SHAP (chart) | `fig9_fusion_shap` (whole model), `fig5_shap` and `fig12_shap_direction` (single inputs, XGBoost part) |
| Unseen data | `fig14_two_unseen_tests`, `fig10_curves` (precision-recall and calibration), `fig11_groups` (airlines, airports, times) |
| Final model | `RICHER_INPUTS_RESULTS.md`, `fig20` to `fig29` |
| Leakage | `LEAKAGE_AUDIT_TWO_HOUR.md` |
| Data pipeline and both Fusion designs | `fig15_pipeline`, `fig16_full_and_selective_fusion` |
| Three unseen tests | `fig19_three_unseen_tests` |
| Efficiency curve, disagreement | `fig17_efficiency`, `fig18_disagreement` |
| Literature and novelty | `RELATED_WORK.md` |
| Ablation (table) | `CORRECTED_RESULTS.md`, `fig6_ablation` |
| Statistical significance (p-values) | `CORRECTED_RESULTS.md`, `fig2_results` |
| Logistic Regression and Random Forest baselines | `CORRECTED_RESULTS.md`, `fig2_results` |

`FINAL_RESULTS.md`, `TWO_HOUR_RESULTS.md`, `results/horizon2` and `results/two_hour/final` contain scores from **before** the leak was fixed.
They are kept as a record and must not be quoted.
