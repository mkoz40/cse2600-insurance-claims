# Regression validation

Both scripts use the same shuffled split of 67,000 training records and 33,000 test records (seed 10). RMSE and MAE are in dollars.

| Script | Train R² | Test R² | Test RMSE | Test MAE |
| --- | ---: | ---: | ---: | ---: |
| `linear.py` | 0.622072 | 0.624966 | 1,425.19 | 837.99 |
| `linear_improved.py` | 0.702120 | 0.702175 | 1,270.04 | 729.43 |

## Comparison with the presentation

The presentation uses five-fold cross-validation and lists eight predictors for the main-effects model. The scripts use a single split and include a ninth predictor, `risk_score`, so the scores are not directly comparable.

Both scripts include visits × chronic condition count. Neither reproduces the presentation’s main-effects model, even though its R² of 0.622 resembles the training R² of `linear.py`. The expanded model adds visits² and annual premium × visits.

The gradient boosting code is unavailable, so the reported R² of 0.750 remains unverified.
