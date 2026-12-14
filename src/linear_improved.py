from pathlib import Path

import pandas as pd
import numpy as np
import statsmodels.api as sm
from ISLP.models import summarize
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt
from matplotlib.pyplot import subplots

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / 'figures'
FIGURES.mkdir(exist_ok=True)

insurance = pd.read_csv(ROOT / 'data' / 'medical_insurance.csv')
print(insurance.head())
print(insurance.dtypes)

indep_vars = [
    'annual_premium', 'visits_last_year', 'network_tier',
    'age', 'smoker', 'chronic_count',
    'hospitalizations_last_3yrs', 'risk_score', 'plan_type'
]

print(indep_vars)

def predict(X, model):
    """The built-in get_prediction tool in ISLP returns an array, so this is just a wrapper which converts the result to a dataframe."""
    predictions_df = pd.DataFrame(model.get_prediction(X).predicted, columns=['y_hat'], index=X.index)
    return predictions_df['y_hat']

def mse(y, y_hat):
    """Returns the mean squared error, which we will use to evaluate how well a linear regression model fits a dataset."""
    resid = y - y_hat
    sq_resid = resid**2
    SSR = sum(sq_resid)
    MSE = SSR / y.shape[0]
    return MSE

def abline(ax, b, m, *args, **kwargs):
    """Add a line with slope m and intercept b to ax"""
    xlim = ax.get_xlim()
    ylim = [m * xlim[0] + b, m * xlim[1] + b]
    ax.plot(xlim, ylim, *args, **kwargs)

seed = 10
for col in insurance.columns:
    if pd.api.types.is_numeric_dtype(insurance[col]):
        print(f"{col} is Numeric")
    else:
        print(f"{col} is Categorical")

X = pd.get_dummies(insurance[indep_vars], drop_first=True, dtype=float)

X['visits_x_chronic'] = X['visits_last_year'] * X['chronic_count']
X['visits_squared'] = X['visits_last_year'] ** 2
X['premium_x_visits'] = X['annual_premium'] * X['visits_last_year']

X = sm.add_constant(X)
y = insurance['total_claims_paid']

X_train, X_test, y_train, y_test, Train, Test = train_test_split(
    X, y, insurance, random_state=seed, test_size=0.33, shuffle=True
)

subset = Train[indep_vars]
fig, axes = subplots(nrows=3, ncols=3, figsize=(15, 12))

def range_to_grid(i, Ncol):
    x = []
    y = []
    for n in range(Ncol**2):
        x.append(int(np.floor(n/Ncol)))
        y.append(n % Ncol)
    return x[i], y[i]

for j in range(len(subset.columns)):
    row, col = range_to_grid(j, 3)
    axes[row, col].plot(subset.iloc[:, j], Train['annual_medical_cost'], 'o', alpha=0.5)
    axes[row, col].set_xlabel(subset.columns[j])
    axes[row, col].set_ylabel('annual_medical_cost')

plt.tight_layout()
fig.savefig(FIGURES / 'predictors_vs_annual_medical_cost.png', dpi=150, bbox_inches='tight')
plt.close(fig)

numeric_train = Train.select_dtypes(include=[np.number])
corr_matrix = numeric_train.corr()
print(corr_matrix['total_claims_paid'].sort_values(ascending=False))

model_1 = sm.OLS(y_train, X_train)
results_1 = model_1.fit()
print(summarize(results_1))

predictions_train_1 = predict(X_train, results_1)
print("MSE train:", mse(y_train, predictions_train_1))

predictions_test_1 = predict(X_test, results_1)
print("MSE test:", mse(y_test, predictions_test_1))

ax = Train.plot.scatter(x='annual_premium', y='total_claims_paid', alpha=0.5)
ax.set_title('Plot of total claims paid vs annual premium (train)')

reference = X_train.mean().copy()
reference['const'] = 1.0
reference['visits_squared'] = reference['visits_last_year'] ** 2
reference['visits_x_chronic'] = reference['visits_last_year'] * reference['chronic_count']
reference['premium_x_visits'] = reference['annual_premium'] * reference['visits_last_year']
reference_prediction = results_1.predict(
    pd.DataFrame([reference], columns=X_train.columns)
).iloc[0]
premium_slope = (
    results_1.params['annual_premium']
    + results_1.params['premium_x_visits'] * reference['visits_last_year']
)
premium_intercept = reference_prediction - premium_slope * reference['annual_premium']
abline(ax, premium_intercept, premium_slope, 'r--', linewidth=3)
ax.figure.savefig(FIGURES / 'linear_improved_premium_fit.png', dpi=150, bbox_inches='tight')
plt.close(ax.figure)

print("R-squared:", results_1.rsquared)
print("Adjusted R-squared:", results_1.rsquared_adj)
print("Test R²:", r2_score(y_test, predictions_test_1))
print("Visits x Chronic coefficient:", results_1.params['visits_x_chronic'])
print("Visits x Chronic p-value:", results_1.pvalues['visits_x_chronic'])
print("Premium x Visits coefficient:", results_1.params['premium_x_visits'])
print("Premium x Visits p-value:", results_1.pvalues['premium_x_visits'])
print("Test RMSE:", np.sqrt(mse(y_test, predictions_test_1)))
print("Test MAE:", mean_absolute_error(y_test, predictions_test_1))
print("Mean claims paid:", y_test.mean())
print("Median claims paid:", y_test.median())

residuals = y_test - predictions_test_1
fig, ax = plt.subplots()
ax.scatter(predictions_test_1, residuals, alpha=0.4)
ax.axhline(0, color='red', linestyle='--', linewidth=2)
ax.set_xlabel('Predicted Total Claims Paid')
ax.set_ylabel('Residuals (Actual - Predicted)')
ax.set_title('Residual Plot (Test Set)')
fig.savefig(FIGURES / 'linear_improved_test_residuals.png', dpi=150, bbox_inches='tight')
plt.close(fig)
