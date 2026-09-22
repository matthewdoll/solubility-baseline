"""Model factories. Each returns a fresh, unfitted scikit-learn estimator.

Baselines share the fit/predict interface of the real models so that the same
cross-validation code scores every estimator on identical folds.
"""

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# One seed for everything stochastic: fold shuffling and the forest.
SEED = 0


def mean_baseline() -> BaseEstimator:
    """Predict the training mean for every compound."""
    return DummyRegressor(strategy="mean")


def logp_baseline() -> BaseEstimator:
    """Fit log S as a straight line in Crippen logP alone.

    The General Solubility Equation gives a slope near -1; the fit here is
    free to differ, which is part of what the comparison shows.
    """
    select_logp = ColumnTransformer([("logp", "passthrough", ["MolLogP"])])
    return Pipeline([("select", select_logp), ("line", LinearRegression())])


def ridge(alpha: float = 1.0) -> BaseEstimator:
    """Ridge regression on standardised descriptors.

    The scaler sits inside the pipeline so it is fitted on the training fold
    only. Without it the penalty would fall unevenly on columns measured in
    hundreds (MolWt) and in single digits (MolLogP).
    """
    return Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))])


def random_forest(seed: int = SEED, n_estimators: int = 500) -> BaseEstimator:
    """Random forest with scikit-learn defaults apart from the number of trees."""
    return RandomForestRegressor(n_estimators=n_estimators, random_state=seed, n_jobs=-1)
