import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.pyplot import subplots
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor as GBR
from sklearn.model_selection import GridSearchCV

seed = 10

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
insurance = pd.read_csv(ROOT / "data" / "medical_insurance.csv")

indep_vars = ["annual_premium", "visits_last_year", "network_tier"]

X = pd.get_dummies(insurance[indep_vars], drop_first=True, dtype=float)
y = insurance["total_claims_paid"]

X_train, X_test, y_train, y_test, Train, Test = train_test_split(
    X,
    y,
    insurance,
    random_state=seed,
    test_size=0.33,
    shuffle=True
)

features = [col for col in X_train.columns if col != "const"]


def mse(y, y_hat):
    """
    Calculate the MSE of a model given actual and predicted values
    """
    resid = y - y_hat
    sq_resid = resid**2
    SSR = sum(sq_resid)
    MSE = SSR / y.shape[0]
    return MSE


def gbm_progress(model_name, X_test, y_test):
    """
    Plot the 'progress' of a GBM on a test set to assess robustness
    """
    test_error = np.zeros_like(model_name.train_score_)

    for idx, y_ in enumerate(model_name.staged_predict(X_test)):
        test_error[idx] = np.mean((y_test - y_) ** 2)

    plot_idx = np.arange(1, model_name.n_estimators_ + 1)

    ax = subplots(figsize=(8, 8))[1]

    ax.plot(
        plot_idx,
        model_name.train_score_,
        "b",
        label="Training (in-bag)"
    )

    ax.plot(
        plot_idx,
        test_error,
        "r",
        label="Test (before clipping)"
    )

    ax.legend()
    return ax


def get_best_gbm(X, y, results_path="gridsearch_results.pkl", force_retrain=True):
    """
    Runs GridSearchCV OR loads precomputed results if available.

    Parameters:
        X, y : training data
        results_path : where results are saved
        force_retrain : if True, ignore saved file and rerun

    Returns:
        best_model : fitted model
        best_params : dict
    """

    if os.path.exists(results_path) and not force_retrain:
        data = joblib.load(results_path)
        print("Loaded precomputed GridSearchCV results.")
        return data["best_model"], data["best_params"]

    print("Running GridSearchCV...")

    gbm_cv = GBR(
        random_state=seed,
        validation_fraction=0.1,
        n_iter_no_change=20
    )

    param_grid = {
        "n_estimators": [1000],
        "learning_rate": [0.01],
        "max_depth": [6],
        "min_samples_leaf": [10],
        "subsample": [0.7],
    }

    grid_search = GridSearchCV(
        estimator=gbm_cv,
        param_grid=param_grid,
        cv=5,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
        verbose=3
    )

    grid_search.fit(X, y)

    print(f"CV RMSE: ${(-grid_search.best_score_) ** 0.5:,.2f}")
    print(f"Trees in final fit: {grid_search.best_estimator_.n_estimators_}")

    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_

    joblib.dump(
        {
            "best_model": best_model,
            "best_params": best_params,
            "cv_results": grid_search.cv_results_
        },
        results_path
    )

    print(f"Saved results to {results_path}")

    return best_model, best_params


best_model, best_params = get_best_gbm(
    X_train[features],
    y_train,
    force_retrain=True
)

print("Best parameters:")
print(best_params)

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

y_pred = best_model.predict(X_test[features]).clip(min=0)
mse_best = mean_squared_error(y_test, y_pred)

print(f"Test MSE: {mse_best:,.2f}")
print(f"Test RMSE: ${mse_best ** 0.5:,.2f}")
print(f"Test MAE: ${mean_absolute_error(y_test, y_pred):,.2f}")
print(f"Test R²: {r2_score(y_test, y_pred):.3f}")

ax = gbm_progress(best_model, X_test[features], y_test)
ax.set_title("GBM Training vs. Test MSE")
ax.set_xlabel("Number of Trees")
ax.set_ylabel("Mean Squared Error")
FIGURES.mkdir(exist_ok=True)
ax.figure.savefig(FIGURES / "gbm_training_mse.png", dpi=150, bbox_inches="tight")
plt.close(ax.figure)
