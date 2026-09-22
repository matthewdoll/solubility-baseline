"""Cross-validation and scoring.

A cross-validation score is an average over folds of a model that never saw
the compounds it is scored on. It is not a test-set score: no data are held
out from the whole procedure.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from solubility_baseline.models import SEED

Split = tuple[np.ndarray, np.ndarray]


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error, in the units of y."""
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def random_splits(n: int, n_folds: int = 5, seed: int = SEED) -> list[Split]:
    """Return (train, test) index arrays for shuffled k-fold cross-validation."""
    return list(KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(np.arange(n)))


def score_folds(y: np.ndarray, y_pred: np.ndarray, splits: list[Split]) -> pd.DataFrame:
    """Score a full vector of out-of-fold predictions, one row per fold."""
    y = np.asarray(y)
    rows = [
        {"fold": i, "rmse": rmse(y[test], y_pred[test]), "r2": r2_score(y[test], y_pred[test])}
        for i, (_, test) in enumerate(splits)
    ]
    return pd.DataFrame(rows)


def cross_val_predict(model: BaseEstimator, X: pd.DataFrame, y: np.ndarray, splits: list[Split]) -> np.ndarray:
    """Return one out-of-fold prediction per compound.

    A fresh copy of `model` is fitted on each training fold, so every
    prediction comes from a model that did not see that compound.
    """
    y = np.asarray(y)
    y_pred = np.full(len(y), np.nan)
    for train, test in splits:
        fitted = clone(model).fit(X.iloc[train], y[train])
        y_pred[test] = fitted.predict(X.iloc[test])
    return y_pred


def cross_validate(model: BaseEstimator, X: pd.DataFrame, y: np.ndarray, splits: list[Split]) -> pd.DataFrame:
    """Fit a fresh copy of `model` on each training fold and score it on the matching test fold."""
    return score_folds(y, cross_val_predict(model, X, y, splits), splits)


def summarise(scores: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Collapse per-fold tables into mean and standard deviation per model."""
    rows = []
    for name, table in scores.items():
        rows.append(
            {
                "model": name,
                "rmse": table["rmse"].mean(),
                "rmse_sd": table["rmse"].std(ddof=1),
                "r2": table["r2"].mean(),
                "r2_sd": table["r2"].std(ddof=1),
            }
        )
    return pd.DataFrame(rows).set_index("model")
