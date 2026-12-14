# Predicting Medical Insurance Claim Payments Using Multiple Linear Regression and Gradient Boosting

**University of Connecticut · CSE 2600 · Introduction to Data Science and Engineering · Fall 2026**

Michael Kozikowski, James Berry, and Justin Frenkel

[Final presentation (PDF)](presentation/CSE%202600%20Presentation.pdf) · [Validation results](VALIDATION.md) · [Project Wiki](https://github.com/mkoz40/cse2600-insurance-claims/wiki)

How accurately can we predict the total amount an insurer pays in claims? We compared multiple linear regression and gradient boosting using an [insurance dataset](data/README.md) with 100,000 records and 54 variables. The target, `total_claims_paid`, measures payments in dollars for each record.

The two Python scripts fit regression models. Both examine how the relationship between medical visits and claim payments varies with the number of chronic conditions. The second model also includes visits squared and an interaction between visits and annual premium. The presentation covers the gradient boosting results.

## Run the regressions

From the repository root, use Python 3.13 to install the dependencies and run both scripts.

```sh
python -m pip install -r requirements.txt
python src/linear.py
python src/linear_improved.py
```

Both scripts read the included CSV, print model estimates and evaluation metrics, and save plots to [figures/](figures/).
