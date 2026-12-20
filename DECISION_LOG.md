# Decision Log

| Date | Decision | Reason | Status |
|---|---|---|---|
| 2026-12-20 | Use Kaggle 2015 Flight Delays and Cancellations | Five-plus million flights supports the scale experiments and is the proposed course dataset | Awaiting written approval |
| 2026-12-20 | Set target at 15 or more minutes of departure delay | Aligns with the BTS 15-minute threshold; cancelled flights and missing departure delays are excluded | Proposed |
| 2026-12-20 | Use a day-ahead prediction cutoff | Prevents post-decision operational columns from entering the feature matrix | Proposed |
| 2026-12-20 | Use average precision as the primary metric | The delayed class is imbalanced, while accuracy can look strong on a majority baseline | Proposed |
| 2026-12-20 | Build the TabTransformer-to-XGBoost hybrid as the core contribution | Provides a complete proposed model before adding the genetic algorithm as an extension | Proposed |
