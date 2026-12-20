# Decision Log

| Date | Decision | Reason | Status |
|---|---|---|---|
| 2026-12-20 | Use Kaggle 2015 Flight Delays and Cancellations | Five-plus million flights supports the scale experiments and is the proposed course dataset | Awaiting written approval |
| 2026-12-20 | Set target at 15 or more minutes of departure delay | Aligns with the BTS 15-minute threshold; cancelled flights and missing departure delays are excluded | Proposed |
| 2026-12-20 | Use a day-ahead prediction cutoff | Prevents post-decision operational columns from entering the feature matrix | Proposed |
| 2026-12-20 | Use average precision as the primary metric | The delayed class is imbalanced, while accuracy can look strong on a majority baseline | Proposed |
| 2026-12-20 | Build the TabTransformer-to-XGBoost hybrid as the core contribution | Provides a complete proposed model before adding the genetic algorithm as an extension | Proposed |
| 2026-12-20 | Normalize October with the same-month BTS reporting carrier archive | All 307 identifiers resolved and October route totals match the source | Locally verified, team review pending |
| 2026-12-20 | Version code, checksums and audit, keep the root data directory local | Preserve the data pipeline in Git while avoiding dataset redistribution | Implemented locally |
| 2026-12-20 | Require an explicit synthetic smoke configuration | A missing real dataset should fail the reproduction check | Implemented locally |

## Instructor approval draft (unsent)

Dear Dr. Jabeur,

Could you confirm the submission deadline for FlightFormer-GA and whether late submission is possible if the stated deadline has passed?

We propose using the 2015 Kaggle flight delays dataset with October airport identifiers normalized from BTS. We would predict departure delays of at least 15 minutes for flights with recorded departures, excluding cancellations. For a prediction issued during the previous day, we propose limiting outcome history to completed observations through two calendar days before departure. Could you confirm this cutoff and the dataset choice?

We plan to compare Logistic Regression, Random Forest and XGBoost with a TabTransformer and a hybrid using frozen TabTransformer embeddings in XGBoost. We would evaluate genetic feature selection as an extension. We propose October validation, November and December testing, average precision as the primary metric, and matched comparisons with scalability, sensitivity, explainability, ablation and statistical analyses. Could you confirm that these methods and evaluation design meet the project requirements?

Thank you.
