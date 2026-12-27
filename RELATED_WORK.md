# Related work and what is new here

Written for the report's literature section. **Read each paper before citing it.** Details marked * were read from the paper's web page by an AI tool. Preprints are marked.
Scores from different papers must not be ranked against ours: the target, the forecast time, the data and the split all differ.

## Closest flight-delay studies

| Study | Target | Forecast time | Data and split | Models | Difference from ours |
|---|---|---|---|---|---|
| Zhou, 2025 (arXiv:2512.08197, preprint)* | Departure delay above 15 min | Not stated | US flights with weather, June-August 2023 | CatBoost score fed into XGBoost | Reports accuracy 0.892 and ROC-AUC 0.898. We fix the forecast at two hours and test on later months |
| FlightSense (arXiv:2605.07364, preprint)* | Arrival delay of 15 min or more | "Knowable at scheduled departure" | US flights 2018, random split | XGBoost with previous-flight features | Reports ROC-AUC 0.879. The random split mixes past and future, and the authors note a small leak in their delay rates |
| QT-SimAM, Aghanya et al. (arXiv:2507.09084, preprint)* | Arrival delay class of an aircraft's third flight | Not stated | US and European flights, four months of 2022 | Deep network on aircraft chains | Actual departure time is among its inputs, so it is not a forecast made before departure |
| Liu et al., 2024 (arXiv:2405.08293) | Average arrival delay per airport and quarter hour | Up to four hours | 30 US airports | Temporal Fusion Transformer | Predicts airports, not single flights |
| Wang, Tien and Chou, 2021 (arXiv:2111.04494) | Airport departure and arrival delays | Up to four hours | Several airports | Temporal Fusion Transformer | Same difference |
| Aeolus (arXiv:2510.26616) | Benchmark for flight delays | - | Flight, chain and network data, split by time | Several baselines | Its authors also warn that random splits give scores that are too high |

## Closest work on the method

| Study | Idea | How we use or differ from it |
|---|---|---|
| Gorishniy et al., 2021, "Revisiting Deep Learning Models for Tabular Data" (arXiv:2106.11959) | FT-Transformer; no clear winner between deep models and boosted trees | Our Transformer uses their feature tokens and adds attention over the aircraft's flights and the airport's hours |
| Shwartz-Ziv and Armon, 2021, "Tabular Data: Deep Learning is Not All You Need" (arXiv:2106.03253) | Deep models averaged with XGBoost beat XGBoost alone | Same principle as Full Fusion. **So averaging the two is not new by itself** |
| Johnson and Markov, 2023, "Efficient Multi-stage Inference on Tabular Data" (arXiv:2303.11580) | A simple first model answers part of the requests to save time | Closest to Selective Fusion. We start with boosted trees and add a Transformer, and choose flights by expected benefit |
| Jitkrittum et al., 2023, "When Does Confidence-Based Cascade Deferral Suffice?" (arXiv:2307.02764, NeurIPS) | Sending only low-confidence cases onward can be a poor rule when the second model helps some cases more than others | Matches our finding: the distance rule loses to the score-band rule |

## What we can claim

1. **A leak that is easy to miss.** US flight records show the aircraft that flew. Late swaps reveal the answer in models that use the aircraft's earlier flights. We measured this (2.5% of flights, 69% of them delayed),
   removed what can be detected and reported a lower bound without aircraft inputs. We did not find this described in the papers above.
2. **A routing rule for a tree-plus-Transformer hybrid.** It learns, from past outcomes, which XGBoost score ranges gain most from the Transformer. It gives a higher AP than the usual "closest to the threshold" rule at every budget tested (F1 is level, or slightly lower at the 10% budget in July-September 2016).
3. **A strict test.** The forecast time is fixed at two hours, the models are trained on 2015 only, and plans were written before each 2016 test.

Do not claim that averaging XGBoost and a Transformer, or sending only some cases to a larger model, is a new idea. This was a short search, not a systematic review.
