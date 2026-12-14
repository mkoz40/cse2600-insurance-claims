# Predicting Medical Insurance Claim Payments Using Multiple Linear Regression and Gradient Boosting

**University of Connecticut · CSE 2600 · Introduction to Data Science and Engineering · Fall 2026**

Michael Kozikowski, James Berry, and Justin Frenkel

[Final presentation](presentation/CSE%202600%20Presentation.pptx) · [Validation results](VALIDATION.md) · [Project Wiki](https://github.com/mkoz40/cse2600-insurance-claims/wiki)

This project compares multiple linear regression and gradient boosting for predicting the dollar amount of insurance claims paid per record (`total_claims_paid`). The [dataset](data/README.md) contains 100,000 records and 54 columns.

## Available models

Both Python scripts fit ordinary least squares regressions using nine predictors and the same shuffled 67% training and 33% test split.

| Script | Terms beyond the main effects |
| --- | --- |
| [linear.py](src/linear.py) | Visits × chronic condition count |
| [linear_improved.py](src/linear_improved.py) | Visits × chronic condition count, visits², and annual premium × visits |

The presentation compares null, main-effects, interaction, and full regressions with a gradient boosting machine (GBM) using five-fold cross-validation. Only the two holdout regressions above are available to run. See [VALIDATION.md](VALIDATION.md) for the differences.

## Run the regressions

From the repository root, create a virtual environment with Python 3.13.

```sh
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Then run the following commands.

```sh
python -m pip install -r requirements.txt
python src/linear.py
python src/linear_improved.py
```

Each script prints model estimates and evaluation metrics and saves PNGs to `figures/`. Both write the same predictor grid. Running both produces six distinct figures.

## Repository guide

| Directory | Contents |
| --- | --- |
| [src/](src/) | Two runnable regression scripts |
| [data/](data/) | Original CSV, source, and file checksum |
| [figures/](figures/) | Training plots and test residuals |
| [presentation/](presentation/) | Original PowerPoint presentation |
| [wiki-pages/](wiki-pages/) | Starter pages for the separate [GitHub Wiki](https://github.com/mkoz40/cse2600-insurance-claims/wiki) |

The Wiki contains section headings and writing prompts. Edit the live Wiki separately from the starter files in this repository.
