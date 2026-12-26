# Validation plan for unseen data (written before any 2016 data was opened)

**Data:** BTS reporting-carrier on-time flights, January-March 2016. No model, feature, threshold or design choice in this
project used 2016 data.

**Frozen before scoring:** all models trained on January-September 2015, thresholds fixed on October 2015. No retraining,
recalibration or threshold change on 2016. All models are scored in one run and every result is reported.

**Models:** XGBoost, LightGBM, XGBoost + GA, Transformer alone, Transformer + XGBoost, FlightFormer-GA, FlightFormer-GA without
temporal attention, the combined model, and XGBoost without aircraft inputs.

**Primary outcome:** AP of FlightFormer-GA minus AP of XGBoost. **Secondary:** F1 at the frozen best-F1 threshold, and the comparisons below.

1. FlightFormer-GA vs XGBoost
2. FlightFormer-GA vs LightGBM
3. FlightFormer-GA vs XGBoost + GA (effect of the Transformer)
4. FlightFormer-GA vs Transformer + XGBoost (effect of the GA)
5. FlightFormer-GA vs FlightFormer-GA without temporal attention (effect of temporal attention)
6. FlightFormer-GA vs Transformer alone (effect of adding XGBoost)
7. Combined vs Transformer alone
8. Combined vs FlightFormer-GA
9. FlightFormer-GA vs XGBoost with sequence columns (added 26 December, before any 2016 data was opened)

**Inference:** flights on nearby days are dependent, so whole blocks of seven consecutive days are resampled (moving-block
bootstrap, 5,000 draws, same draws for every model). Two-sided p-values come from the centred bootstrap distribution. Holm's
method adjusts across the nine comparisons, separately for AP and F1. Seed 42 is used for every classifier.

**Aircraft assignment:** report scores on flights with a normal aircraft link, and for a model with no aircraft inputs, as a
lower bound for the case where the aircraft is not known two hours ahead.

**Amendment, 26 December 2026, before opening 2016 data:** November-December results showed that the Transformer's gain comes from
temporal attention, whose inputs XGBoost had not been given. "XGBoost with sequence columns" receives the same four earlier legs and
four airport hours as 44 plain columns. Comparison 9 therefore separates the architecture from the information.

**Second amendment, 26 December 2026, still before opening 2016 data:** the check of aircraft assignment found a leak. In 2.5% of
November-December flights the recorded aircraft could not have been the planned one (its previous flight is scheduled to end less than 25 minutes
before this departure, or after it), and 69% of those flights were delayed. All models are retrained with aircraft inputs hidden on
such flights and with those flights left out of training (`src/clean_aircraft.py`). Only the corrected models are scored on 2016, with
the same rule applied to 2016 inputs. Primary scores cover all flights; scores without the affected flights are also reported.

**Third amendment, 26 December 2026, still before opening 2016 data:** "Fusion" is the equal-weight average (in log-odds) of XGBoost with sequence
columns and the Transformer. It had the best October AP of the combinations tried. Three comparisons are added, giving twelve for Holm's method:
10. Fusion vs XGBoost with sequence columns, 11. Fusion vs Transformer alone, 12. Fusion vs FlightFormer-GA.
