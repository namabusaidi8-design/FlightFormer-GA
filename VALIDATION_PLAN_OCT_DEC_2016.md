# Validation plan for October-December 2016 (written before the files were opened)

**Question:** do the richer inputs (aircraft timing, airport load, delay history, weather and forecasts) make FlightFormer-Fusion better?

**Data:** October-December 2016, not used before in this work. The team should confirm nobody else has used it.

**Correction applied to both versions:** aircraft inputs are now also hidden when the recorded aircraft's earlier flights do not connect (`src/broken_links.py`). The current Fusion is
retrained the same way, so the comparison is fair. The published Fusion is reported too, unchanged.

**Frozen before scoring:** input groups, model settings, 50-50 log-odds fusion, thresholds (best F1 on 1-28 October 2015) and trained models. Choices use January-October 2015 only. 2016 is not
used for any choice.

**Main comparison:** new Fusion against retrained current Fusion, average precision (AP).
**Decision:** the new version becomes the main model only if its AP gain is at least 0.50 points, the 95% interval is above zero, and F1 does not fall by more than 0.20 points. Otherwise the current
model stays.

**Also reported (Holm-adjusted with the main one):** new Fusion against the new XGBoost, the new Transformer, and XGBoost with the current inputs; F1, precision, recall, ROC-AUC, accuracy, log loss, Brier score, flights
without aircraft information, and flights with and without weather data.

**Uncertainty:** paired seven-day block bootstrap, 5,000 draws. One run. Everything is reported.

**Weather timing:** observations count as known 10 minutes after their time stamp and forecasts 5 minutes after issue. The archive has no reception times, so these are assumptions.
