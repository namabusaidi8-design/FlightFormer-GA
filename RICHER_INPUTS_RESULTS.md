# FlightFormer-Fusion: final results

This is the final hybrid model: FlightFormer-Fusion with weather and richer inputs.

**Result:** on October-December 2016, which no model had seen, the new Fusion reaches **65.37% AP and 58.23% F1**. The current Fusion, retrained the same way, reaches
64.30% and 57.48%. The gain is +1.07 AP points (95% interval +0.85 to +1.40) and +0.74 F1 points.
The plan required at least +0.50 AP, so the new version **is accepted**.

The architecture is the same: a 50-50 average of a temporal FT-Transformer and XGBoost. The gain comes from new information, almost all of it from weather and forecasts (see the ablation below).

## Final test: October-December 2016

1,371,192 flights, 16.32% delayed. Scored once under `VALIDATION_PLAN_OCT_DEC_2016.md`, committed before the files were opened. Models and thresholds were fixed on 2015 data.

| Model | AP | ROC-AUC | Precision | Recall | F1 | Accuracy | Log loss | Brier |
|---|---|---|---|---|---|---|---|---|
| XGBoost (no sequences) | 62.72% | 83.12% | 53.34% | 58.64% | 55.86% | 84.88% | 0.3192 | 0.0942 |
| XGBoost + sequences | 63.74% | 83.69% | 53.36% | 60.81% | 56.84% | 84.93% | 0.3146 | 0.0929 |
| FT-Transformer | 63.91% | 83.62% | 55.57% | 58.87% | 57.17% | 85.61% | 0.3147 | 0.0927 |
| Current Fusion | 64.30% | 83.95% | 55.37% | 59.76% | 57.48% | 85.57% | 0.3129 | 0.0923 |
| New XGBoost | 64.85% | 84.45% | 55.96% | 59.95% | 57.89% | 85.77% | 0.3095 | 0.0914 |
| New FT-Transformer | 65.06% | 84.47% | 54.89% | 61.53% | 58.02% | 85.47% | 0.3085 | 0.0909 |
| **New Fusion** | 65.37% | 84.70% | 55.10% | 61.73% | 58.23% | 85.55% | 0.3074 | 0.0907 |
| Random Forest* | 60.75% | 81.83% | 49.69% | 59.56% | 54.18% | 83.56% | 0.3293 | 0.0971 |
| Logistic Regression* | 58.77% | 81.48% | 49.17% | 57.92% | 53.19% | 83.36% | 0.3331 | 0.0985 |
| Published Fusion, unchanged | 64.34% | - | 56.90% | 58.06% | 57.48% | 85.98% | - | - |
| Published XGBoost, unchanged | 63.24% | - | 55.24% | 58.00% | 56.59% | 85.48% | - | - |

*Added after the main test, with the same 102 inputs as XGBoost (Logistic Regression without route, airline-route and flight number, which have thousands of values each), settings from the earlier study, and thresholds from October 2015. Trained on a random 500,000 flights because of memory.

Always predicting "on time" gives 83.68% accuracy. Accuracy does not improve: the new Fusion catches more delays (138,120 against 133,719) with about as many errors overall.

| Comparison | AP difference (95% interval) | Holm p | F1 difference | Holm p |
|---|---|---|---|---|
| New Fusion vs Current Fusion | +1.07 (+0.85 to +1.40) | 0.001 | +0.74 | 0.001 |
| New Fusion vs New XGBoost | +0.52 (+0.45 to +0.59) | 0.001 | +0.34 | 0.001 |
| New Fusion vs New FT-Transformer | +0.31 (+0.25 to +0.37) | 0.001 | +0.21 | 0.001 |
| New Fusion vs XGBoost (no sequences) | +2.65 (+2.31 to +3.06) | 0.001 | +2.36 | 0.001 |
| Current Fusion vs XGBoost (no sequences) | +1.58 (+1.40 to +1.75) | 0.001 | +1.62 | 0.001 |
| New XGBoost vs XGBoost + sequences | +1.11 (+0.95 to +1.36) | 0.001 | +1.05 | 0.001 |
| New FT-Transformer vs FT-Transformer | +1.15 (+0.85 to +1.57) | 0.001 | +0.85 | 0.001 |

**Where the gain is:** with weather data at the departure airport (78.91% of flights) AP goes from 64.54% to 65.51%; without it, from 63.24% to 64.73%. Flights whose aircraft inputs are hidden go from 74.70% to 75.17%.

## The same models on January-September 2016 (exploratory)

These quarters had been used before, so they only show that the gain is steady.

| Period | XGBoost AP | Current Fusion AP | New Fusion AP | Gain | Current F1 | New F1 |
|---|---|---|---|---|---|---|
| Jan-Mar | 61.41% | 63.11% | 64.20% | +1.09 | 56.48% | 57.01% |
| Apr-Jun | 63.26% | 64.92% | 66.00% | +1.08 | 57.40% | 58.36% |
| Jul-Sep | 67.12% | 68.58% | 69.61% | +1.03 | 59.87% | 60.31% |

## New inputs

| Group | What it says | Known at the cutoff because |
|---|---|---|
| Aircraft timing (10) | When the incoming aircraft should be ready: its position, usual flight time for the route, usual turnaround of the airline at this airport (instead of a fixed 35 minutes) | Events up to the cutoff; usual times from earlier months only |
| Airport load (19) | Flights due in the next hours against what the airport normally handles, backlog, trend, the airline's delays here today | Timetable, and events up to the cutoff |
| Delay history (20) | Late share over 28 and 120 days by airline, airport, hour and route, pulled to the average when there are few flights | Flights at least two days old |
| Weather observations (34) | Wind, gusts, visibility, clouds, temperature, rain, snow, fog, thunder at both airports | Report at least 10 minutes old at the cutoff |
| Weather forecasts (26) | Airport forecast for the departure and arrival time | Issued at least 5 minutes before the cutoff |

Weather covers the 43 busiest airports. Source: Iowa Environmental Mesonet, Iowa State University (METAR and TAF archives).

**What helped** (XGBoost, one million flights, 2015; weather from 19 airports at that time)

| Inputs | Columns | August AP | October AP |
|---|---|---|---|
| Current inputs | 146 | 64.90% | 54.59% |
| Aircraft timing | 156 | 65.15% | 54.60% |
| Airport load | 165 | 64.87% | 54.61% |
| Delay history | 166 | 64.91% | 54.55% |
| All new | 195 | 65.25% | 54.79% |
| All new + observations | 229 | 65.53% | 55.19% |
| All new + forecasts | 221 | 65.64% | 55.23% |
| All new + both | 255 | 65.82% | 55.38% |

**XGBoost settings** (all new inputs): fewer columns per tree 65.69% / 55.35%; larger leaves 65.75% / 55.36%; slower and longer 65.87% / 55.52%; longer 65.90% / 55.39%; stronger regularisation 65.80% / 55.31%. "Slower and longer" (800 rounds, learning rate 0.03) was chosen. Depths 6 and 10 were tried earlier without weather and were not better on both months.

**Transformer** (500,000 flights, July 2015, two seeds): current inputs 67.07%; new inputs 67.54%; new inputs, 10% hidden 66.84%. Hiding aircraft inputs at random during training made it worse, so it was not used.

**Which inputs the new XGBoost relies on** (mean effect on the score, SHAP, October 2015): New: aircraft timing 0.57, Other current inputs 0.43, Aircraft's earlier flights 0.30, New: airport load 0.13, New: delay history 0.12, New: weather forecasts 0.12, New: weather observations 0.09. The strongest single input is new, `AIRCRAFT_READY_LATE`, but it mostly replaces what other aircraft inputs already said: the ablation below finds no measurable loss without the aircraft timing group.

## A second leak, found and fixed

An aircraft's planned flights connect: each starts where the last one ended. When the recorded aircraft's previous flight was scheduled to end at **another airport**, or to overlap this one, the aircraft was swapped in later. The earlier filter
tested times but not airports. 1.01% of 2015 flights were affected and 36.82% of them were late, against 16.77% of the others. Aircraft inputs are now hidden for them, and they are not used in training.

**Effect on the published scores (AP without these flights):**

| Period | Published Fusion | Without them | Published XGBoost | Without them |
|---|---|---|---|---|
| Nov-Dec 2015 | 66.52% | 66.38% | 65.63% | 65.57% |
| Jan-Mar 2016 | 63.12% | 63.0% | 61.97% | 61.97% |
| Apr-Jun 2016 | 64.91% | 64.79% | - | - |
| Jul-Sep 2016 | 68.68% | 68.52% | 67.6% | 67.54% |

The conclusions do not change. The published plain XGBoost also learned from these flights that missing aircraft information means delay. Retrained, it scores 62.72% instead of 63.24% on October-December 2016, but on flights with visible aircraft information the two are level (62.23% and 62.20%).

## Which inputs matter for the hybrid

Both models were trained again without one group of inputs at a time, on the same 1,000,000 flights with the same settings. Smaller training data gives lower scores than the final model, so only the differences count. Exploratory: these flights had been used before.

| Version | Inputs | Fusion AP, Oct-Dec 2016 | AP lost (95% interval) | Holm p | F1 lost | AP lost, October 2015 |
|---|---|---|---|---|---|---|
| All inputs | 255 | 64.70% | - | - | - | - |
| Current inputs only | 146 | 63.79% | 0.90 (0.70 to 1.20) | 0.002 | 0.98 | 0.86 |
| Without weather and forecasts | 195 | 63.82% | 0.88 (0.69 to 1.17) | 0.002 | 0.91 | 0.92 |
| Without delay history | 235 | 64.46% | 0.23 (0.17 to 0.30) | 0.002 | 0.47 | 0.18 |
| Without airport load | 236 | 64.64% | 0.05 (0.00 to 0.11) | 0.093 | 0.30 | -0.01 |
| Without aircraft timing | 245 | 64.72% | -0.02 (-0.10 to 0.06) | 0.618 | -0.02 | 0.07 |

**Weather and forecasts bring almost the whole gain:** without them the hybrid loses 0.88 points, and without any new input 0.90. Delay history helps a little. Aircraft timing and airport load make no clear difference to AP.

The intervals cover differences between days, not differences between training runs, so gaps of about 0.1 points or less should not be read as real. Groups overlap: what one group loses, another can partly replace.

## Selective Fusion with the final models

XGBoost scores every flight, and the Transformer runs only on part of them. **This is an optional faster mode. The main result always uses the full Fusion.** Rules were fitted on 1-14 October 2015 and chosen on 15-28 October. The share is now exact: it is applied inside every 15 minutes of cutoff times, so it no longer drifts (the earlier version sent 67% at a 50% setting). The context router is a small tree model that also sees aircraft status, airport backlog and weather.

| Rule | Sent to the Transformer | AP, late October 2015 | AP, Oct-Dec 2016 | F1, Oct-Dec 2016 |
|---|---|---|---|---|
| Score bands | 10% | 56.25% | 65.03% | 57.96% |
| Score bands | 30% | 56.54% | 65.24% | 58.23% |
| **Score bands** | 50% | 56.65% | 65.32% | 58.33% |
| Distance to the threshold | 10% | 56.25% | 64.99% | 58.35% |
| Distance to the threshold | 30% | 56.47% | 65.16% | 58.36% |
| Distance to the threshold | 50% | 56.56% | 65.25% | 58.36% |
| Context router | 10% | 56.38% | 65.09% | 58.09% |
| Context router | 30% | 56.54% | 65.25% | 58.29% |
| Context router | 50% | 56.60% | 65.30% | 58.31% |
| Random | 10% | 56.12% | 64.90% | 57.93% |
| Random | 30% | 56.25% | 65.00% | 58.02% |
| Random | 50% | 56.36% | 65.10% | 58.13% |
| Full Fusion | 100% | 56.68% | 65.37% | 58.36% |
| New XGBoost only | 0% | 56.05% | 64.85% | 57.89% |

Chosen: score bands at 50%, the smallest share that lost at most 0.10 AP and 0.20 F1 points on late October. The context router is better at 10-20% but not at 50%. F1 here uses thresholds from 1-14 October, so it differs slightly from the main table.

## Probabilities and alert settings

**Calibration.** A sigmoid correction fitted on 1-14 October 2015 makes the probabilities more accurate in every later period and does not change AP. An isotonic correction is slightly more accurate but creates ties, which costs about 0.8 AP points, so sigmoid is the one to use. Expected calibration error on October-December 2016: no correction 2.09%, sigmoid 0.71%, isotonic 0.33%. Brier score: 0.0907, 0.0896 and 0.0894.

**Fusion weight.** Giving the Transformer 30% to 70% of the weight changes AP by at most 0.03 points above the equal weights, so 50-50 stays.

**One model, different alert settings** (each score level fixed on October 2015, tested on October-December 2016)

| Goal | Alert when probability is at least | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|
| Best F1 (main) | 18.95% | 55.10% | 61.73% | 58.23% | 85.55% |
| Find 70% of delays | 10.06% | 37.96% | 78.20% | 51.11% | 75.59% |
| 70% of alerts correct | 31.89% | 70.84% | 46.23% | 55.95% | 88.12% |
| Highest accuracy | 44.96% | 80.94% | 37.08% | 50.86% | 88.31% |

Higher accuracy is possible only by missing more delays. The best-F1 setting also happens to be the cheapest one if a missed delay costs three times a false alarm.

## Speed, memory and scaling

Two CPU cores, 8 GB of memory, no GPU. Inputs are already prepared; reading them is included. Times are medians.

| Flights | Mode | Seconds | Flights per second | Peak memory |
|---|---|---|---|---|
| 10,000 | New XGBoost only | 0.08 | 123,206 | 2,675 MiB |
| 10,000 | Selective Fusion, 50% | 0.39 | 25,440 | 2,675 MiB |
| 10,000 | Full Fusion | 0.73 | 13,742 | 2,777 MiB |
| 100,000 | New XGBoost only | 0.79 | 127,175 | 2,748 MiB |
| 100,000 | Selective Fusion, 50% | 4.60 | 21,736 | 3,164 MiB |
| 100,000 | Full Fusion | 7.91 | 12,639 | 3,164 MiB |
| 1,000,000 | New XGBoost only | 7.55 | 132,393 | 2,856 MiB |
| 1,000,000 | Selective Fusion, 50% | 43.62 | 22,928 | 3,272 MiB |
| 1,000,000 | Full Fusion | 80.22 | 12,466 | 3,272 MiB |

On a million flights Selective Fusion is 1.8 times faster than full Fusion. A live batch of 200 flights takes 18 ms (95% within 19 ms). The two model files take 13.4 MB.

**Training on more flights**

| Training flights | Transformer | XGBoost | Peak memory* | XGBoost AP | Transformer AP | Fusion AP (October 2015) |
|---|---|---|---|---|---|---|
| 500,000 | 4.3 min | 2.7 min | 5,762 MiB | 55.41% | 55.04% | 55.59% |
| 1,000,000 | 6.9 min | 4.8 min | 6,031 MiB | 55.97% | 55.96% | 56.30% |
| 2,000,000 | 12.6 min | 8.7 min | 6,092 MiB | 56.16% | 56.09% | 56.47% |

*Whole process, including the parts of the input files that the system keeps in memory.

## Is the result luck? Three training runs

| Period (2016) | Fusion AP, seeds 42 / 43 / 44 | Mean | Spread (SD) | All three averaged | F1, seeds 42 / 43 / 44 |
|---|---|---|---|---|---|
| Jan-Mar | 64.20% / 64.23% / 63.98% | 64.14% | 0.13 | 64.25% | 57.01% / 57.33% / 56.87% |
| Apr-Jun | 66.00% / 66.02% / 65.79% | 65.93% | 0.13 | 66.02% | 58.36% / 58.63% / 58.22% |
| Jul-Sep | 69.61% / 69.62% / 69.40% | 69.54% | 0.12 | 69.64% | 60.31% / 60.87% / 60.34% |
| Oct-Dec | 65.37% / 65.42% / 65.19% | 65.33% | 0.12 | 65.43% | 58.23% / 58.44% / 58.02% |

The final model stays the single one with seed 42, which was tested first. Averaging three runs costs three times as much.

## Without any aircraft information

A second pair of models that never sees which aircraft flies. It is for flights without aircraft data, and it is the honest lower limit, because aircraft assignments are the main leakage risk.

| Period (2016) | XGBoost, earlier inputs | New XGBoost | New Fusion | Main model with aircraft inputs empty | New Fusion F1 |
|---|---|---|---|---|---|
| Jan-Mar | 41.04% | 42.56% | 43.09% | 40.14% | 41.62% |
| Apr-Jun | 42.06% | 43.64% | 44.10% | 41.57% | 43.29% |
| Jul-Sep | 48.03% | 49.35% | 49.79% | 46.86% | 45.80% |
| Oct-Dec | 43.12% | 44.58% | 45.08% | 42.19% | 43.37% |

The new inputs add about 2 points here. Here Fusion ranks flights better than XGBoost alone, but its F1 is slightly lower (by 0.2 to 0.4 points), so for yes-or-no alerts without aircraft data XGBoost is enough.

## If all reports arrived late

The main result assumes that departures, landings and weather reports are known as soon as they are due. Here every live input was rebuilt as if nothing from the last 15 or 30 minutes before the cutoff had arrived yet. The final models were not trained again, so this is a hard test.

| Reports arrive | New XGBoost AP | New Fusion AP | Fusion F1 |
|---|---|---|---|
| At once (main result) | 64.85% | 65.37% | 58.23% |
| 15 minutes late | 63.31% | 63.65% | 56.83% |
| 30 minutes late | 61.53% | 61.49% | 54.71% |

**This matters in real use.** Fifteen minutes cost 1.7 AP points and thirty minutes 3.9. At thirty minutes Fusion no longer beats XGBoost. The scores in this report hold only when live data arrives quickly.

## Alerts in real time

Each flight is decided at its own cutoff, without seeing later flights. The daily allowance is a share of the scheduled flights, and how it is spread over the day was fixed on October 2015 (`src/alerts.py`). "Hindsight" ranks the whole day at once and is only a reference.

| Period | Allowance | Model | Alerts sent | Delays found | Precision | Recall | Unused | Hindsight: delays found |
|---|---|---|---|---|---|---|---|---|
| Oct-Dec 2016 | 5% | XGBoost | 68,304 | 50,024 | 73.24% | 22.36% | 256 | 53,823 |
| Oct-Dec 2016 | 5% | Current Fusion | 68,327 | 50,793 | 74.34% | 22.70% | 233 | 54,731 |
| Oct-Dec 2016 | 5% | New Fusion | 68,314 | 51,257 | 75.03% | 22.91% | 246 | 55,100 |
| Oct-Dec 2016 | 10% | XGBoost | 136,457 | 76,692 | 56.20% | 34.28% | 662 | 85,796 |
| Oct-Dec 2016 | 10% | Current Fusion | 136,578 | 78,937 | 57.80% | 35.28% | 541 | 88,202 |
| Oct-Dec 2016 | 10% | New Fusion | 136,502 | 80,192 | 58.75% | 35.84% | 617 | 89,293 |
| Oct-Dec 2016 | 20% | XGBoost | 273,083 | 110,910 | 40.61% | 49.57% | 1,151 | 126,551 |
| Oct-Dec 2016 | 20% | Current Fusion | 273,206 | 114,543 | 41.93% | 51.19% | 1,028 | 130,252 |
| Oct-Dec 2016 | 20% | New Fusion | 273,171 | 116,213 | 42.54% | 51.94% | 1,063 | 132,058 |
| Apr-Jun 2016 | 5% | XGBoost + sequences | 70,828 | 55,450 | 78.29% | 23.12% | 19 | 60,249 |
| Apr-Jun 2016 | 5% | FT-Transformer | 70,832 | 54,200 | 76.52% | 22.60% | 15 | 60,377 |
| Apr-Jun 2016 | 5% | Published Fusion | 70,828 | 55,159 | 77.88% | 23.00% | 19 | 60,531 |
| Apr-Jun 2016 | 10% | XGBoost + sequences | 141,684 | 85,827 | 60.58% | 35.78% | 18 | 97,794 |
| Apr-Jun 2016 | 10% | FT-Transformer | 141,684 | 82,068 | 57.92% | 34.22% | 18 | 98,108 |
| Apr-Jun 2016 | 10% | Published Fusion | 141,680 | 84,707 | 59.79% | 35.32% | 22 | 98,557 |
| Apr-Jun 2016 | 20% | XGBoost + sequences | 283,386 | 124,446 | 43.91% | 51.89% | 20 | 144,176 |
| Apr-Jun 2016 | 20% | FT-Transformer | 283,384 | 117,481 | 41.46% | 48.98% | 22 | 143,826 |
| Apr-Jun 2016 | 20% | Published Fusion | 283,384 | 121,804 | 42.98% | 50.78% | 22 | 144,766 |
| Jul-Sep 2016 | 5% | XGBoost + sequences | 71,852 | 57,009 | 79.34% | 20.69% | 43 | 62,852 |
| Jul-Sep 2016 | 5% | FT-Transformer | 71,847 | 55,755 | 77.60% | 20.24% | 48 | 63,020 |
| Jul-Sep 2016 | 5% | Published Fusion | 71,851 | 56,793 | 79.04% | 20.61% | 44 | 63,109 |
| Jul-Sep 2016 | 10% | XGBoost + sequences | 143,751 | 89,087 | 61.97% | 32.33% | 44 | 105,751 |
| Jul-Sep 2016 | 10% | FT-Transformer | 143,757 | 84,701 | 58.92% | 30.74% | 38 | 106,115 |
| Jul-Sep 2016 | 10% | Published Fusion | 143,759 | 87,495 | 60.86% | 31.76% | 36 | 106,479 |
| Jul-Sep 2016 | 20% | XGBoost + sequences | 287,546 | 129,890 | 45.17% | 47.14% | 48 | 161,024 |
| Jul-Sep 2016 | 20% | FT-Transformer | 287,556 | 122,563 | 42.62% | 44.48% | 38 | 161,386 |
| Jul-Sep 2016 | 20% | Published Fusion | 287,557 | 127,137 | 44.21% | 46.14% | 37 | 162,177 |

- On October-December the new Fusion finds the most delays at every allowance.
- **On April-September the published Fusion finds slightly fewer delays than XGBoost + sequences in real time**, although it ranks better in hindsight. The score levels needed were set in October 2015, so a likely reason is that the
  scores drifted by summer; this was not tested. A real system would refresh those levels regularly.
- The policy is simple and was not tuned on 2016.

## Limits

- The data has no planned aircraft assignments. Swaps that look plausible cannot be detected, so aircraft inputs may still help a little too much.
- The data has no times at which events, weather reports or forecasts were received. The 10 and 5 minutes above, and immediate reporting of departures and landings, are assumptions. Late reports lower the scores clearly (see above).
- Weather covers 43 airports. Flights from other airports gained too, partly through weather at their destination.
- Usual turnaround and flight times are estimates from past flights, not airline standards.
- All four quarters of 2016 have now been used. Any further change needs new data for a clean test.
