# Regression validation

Both original scripts completed on Python 3.13.2 with the versions in [requirements.txt](requirements.txt). After moving the files, both ran again from outside the repository with identical console output. The scripts now resolve the CSV relative to their own location and save and close figures in place of opening plot windows.

## Verified runs

Both scripts loaded 100,000 rows and 54 columns. All required fields were present and complete. Each used `train_test_split` with `shuffle=True`, `random_state=10`, and `test_size=0.33`, giving 67,000 training and 33,000 test rows with no overlap.

| Script | Train R² | Test R² | Test MSE | Test RMSE | Test MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| `linear.py` | 0.622072 | 0.624966 | 2,031,158.27 | 1,425.19 | 837.99 |
| `linear_improved.py` | 0.702120 | 0.702175 | 1,613,001.97 | 1,270.04 | 729.43 |

For both fits, training and test predictions were finite, aligned with the target rows, and matched the design matrix multiplied by the fitted coefficients. Independent calculations from the predictions confirmed both MSEs, training R² and adjusted R², test R², RMSE, and MAE.

## Comparison with the presentation

Slides 3, 5, and 9 describe five-fold cross-validation and an eight-predictor main-effects model. Both scripts include a ninth predictor, `risk_score`, and use one holdout split. Both fit OLS with an intercept and drop the first level of each categorical predictor.

- **Main effects** — The slides report R² of 0.622. The similar training R² in `linear.py` comes from a model that already includes visits × chronic count. No main-effects-only run was supplied.
- **Interactions** — The slides report R² of 0.701, RMSE of 1,259.8, and MAE of 727.7. The expanded script uses both interactions and visits². Its holdout scores above come from a different evaluation and predictor set.
- **Other experiments** — The supplied files contain no five-fold evaluation code, null or full model scripts, GBM implementation, or separate GBM predictions or fitted model. The reported GBM R² of 0.750 remains unverified.

## Figures

All six [PNGs](figures/) were generated and checked. The shared nine-panel grid plots predictors against `annual_medical_cost`, a separate exploratory outcome. Both regressions predict `total_claims_paid`. The original premium lines also differ. The first uses the intercept and premium coefficient alone, while the expanded model evaluates a reference profile based on training means. Each residual plot uses held-out predictions.
