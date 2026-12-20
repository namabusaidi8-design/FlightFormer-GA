# Decision Log

| Date | Decision | Reason | Status |
|---|---|---|---|
| 2026-12-20 | Use Kaggle 2015 Flight Delays and Cancellations | Five-plus million flights supports the scale experiments and is the proposed course dataset | Professor approved per project lead |
| 2026-12-20 | Set target at 15 or more minutes of departure delay | Aligns with the BTS 15-minute threshold; cancelled flights and missing departure delays are excluded | Professor approved project scope per project lead |
| 2026-12-20 | Use a day-ahead prediction cutoff | Prevents post-decision operational columns from entering the feature matrix | Professor approved project scope per project lead |
| 2026-12-20 | Use average precision as the primary metric | The delayed class is imbalanced, while accuracy can look strong on a majority baseline | Professor approved project scope per project lead |
| 2026-12-20 | Build the TabTransformer-to-XGBoost hybrid as the core contribution | Provides a complete proposed model before adding the genetic algorithm as an extension | Professor approved project scope per project lead |
| 2026-12-20 | Normalize October with the same-month BTS reporting carrier archive | All 307 identifiers resolved and October route totals match the source | Locally verified, team review pending |
| 2026-12-20 | Version code, checksums and audit, keep the root data directory local | Preserve the data pipeline in Git while avoiding dataset redistribution | Implemented locally |
| 2026-12-20 | Require an explicit synthetic smoke configuration | A missing real dataset should fail the reproduction check | Implemented locally |
| 2026-12-20 | Submission due December 30, 2026 | Confirmed by project lead | No time of day supplied |
| 2026-12-20 | Forecast at 12:00 UTC on D-1 for origin-local service date D, history through D-2 inclusive | Uniform snapshot before D begins at all covered origins, with one day excluded for incomplete outcomes | Engineering choice, exact hour not independently approved |
| 2026-12-20 | Pin 2015 source and partitions in src/data/policy.py | Prevent accidental cohort changes and tuning on the test months | Technically locked, team confirmation pending |

## Split review request (unsent)

Can we agree to keep January through June for TabTransformer training, July and August for GA fitting, September for GA scoring, all July through September for downstream XGBoost, October for configuration and thresholds, and November and December for final evaluation only? The additional January through September classical baseline remains as planned. Please confirm before we report the split as team-approved.

Record reviewer names and dates when received. No team responses have been recorded.
