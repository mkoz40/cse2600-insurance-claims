# Predicting Medical Insurance Claim Payments Using Multiple Linear Regression and Gradient Boosting

**University of Connecticut · CSE 2600 · Introduction to Data Science and Engineering · Fall 2026**

Michael Kozikowski, James Berry, and Justin Frenkel

[Final presentation (PDF)](presentation/CSE%202600%20Presentation.pdf) · [Project Wiki](https://github.com/mkoz40/cse2600-insurance-claims/wiki)

How accurately can we predict the total amount an insurer pays in claims? We compared multiple linear regression and gradient boosting using an [insurance dataset](data/README.md) with 100,000 records and 54 variables. The target, `total_claims_paid`, measures payments in dollars for each record.

## Models

- [linear.py](src/linear.py) fits a linear regression with an interaction between medical visits and chronic condition count.
- [linear_improved.py](src/linear_improved.py) adds visits squared and an interaction between annual premium and visits.
- [gradient_boosting_model.py](src/gradient_boosting_model.py) fits boosted trees using annual premium, visits in the previous year, and network tier.

All three scripts reserve 33% of records for testing. The GBM also uses five-fold cross-validation on the training set. Its predictors and evaluation differ from the presentation, so the test scores are not directly comparable.

## Run the models

From the repository root, use Python 3.13 and run the following commands.

```sh
python -m pip install -r requirements.txt
python src/linear.py
python src/linear_improved.py
python src/gradient_boosting_model.py
```

Each script prints evaluation metrics and saves plots to [figures/](figures/). The GBM also saves the fitted model and cross-validation results in `gridsearch_results.pkl`.
