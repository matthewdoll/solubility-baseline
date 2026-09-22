"""Model factories. Each returns a fresh, unfitted scikit-learn estimator.

Baselines share the fit/predict interface of the real models so that the same
cross-validation code scores every estimator on identical folds.
"""

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline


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
