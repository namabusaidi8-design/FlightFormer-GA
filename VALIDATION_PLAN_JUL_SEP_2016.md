# Validation plan for July-September 2016 (written before the files were downloaded here)

**Why:** every earlier period has now been used to compare ideas. July-September 2016 has not been used in this work. The team should confirm that nobody else has used it. If
someone has, these results must be called exploratory.

**Task and population:** delayed 15 minutes or more at departure, predicted two hours ahead. Same rules as before: cancelled flights are excluded, and aircraft inputs are hidden when the
recorded aircraft could not have been planned.

**Frozen:** all models (trained on January-September 2015), features, routing rules (`src/evidence.py`, learned on 1-14 October 2015) and alert thresholds (best F1 on
October 2015). Nothing is refitted on 2016.

**Main model:** FlightFormer-Fusion. **Main measure:** average precision (AP). Also reported: F1, precision, recall, accuracy, ROC-AUC.

**Questions, in order (Holm-adjusted together, AP and F1 separately):**
1. Does Fusion beat XGBoost? A gain of at least 0.50 AP points counts as useful.
2. Does Fusion beat XGBoost with sequence columns?
3. Does Fusion beat the Transformer alone?
4. Does Fusion beat FlightFormer-GA?
5. Selective Fusion (score bands, 50% October budget) against Fusion. It is **accepted as equivalent in practice** if the lower end of the 95% interval of its AP difference is above -0.10 points.
6. Score-band routing against distance routing, both at the 50% budget.
7. Score-band routing against distance routing, both at the 10% budget.

**Random routing:** ten seeds, with the same number of flights as score-band routing at 10% and 50%.

**Uncertainty:** paired moving-block bootstrap, blocks of seven days, 5,000 draws, same days for every model.

**One run.** Per-flight scores are saved. All results are reported, whatever they show.

**Known limits:** the data holds the aircraft that flew, not the planned one, and has no publication times. The routed share on new dates can differ from the October budget.
