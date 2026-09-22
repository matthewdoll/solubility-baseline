import numpy as np
import pandas as pd
import pytest

from solubility_baseline import models


def test_mean_baseline_predicts_training_mean() -> None:
    X_train = pd.DataFrame({"MolLogP": [0.0, 1.0, 2.0]})
    y_train = np.array([1.0, 2.0, 3.0])
    X_test = pd.DataFrame({"MolLogP": [-5.0, 10.0]})
    pred = models.mean_baseline().fit(X_train, y_train).predict(X_test)
    assert pred == pytest.approx([2.0, 2.0])


def test_logp_baseline_recovers_line() -> None:
    logp = np.linspace(-2, 6, 20)
    X = pd.DataFrame({"MolLogP": logp})
    y = -1.0 * logp + 0.5
    model = models.logp_baseline().fit(X, y)
    assert model["line"].coef_ == pytest.approx([-1.0])
    assert model["line"].intercept_ == pytest.approx(0.5)


def test_logp_baseline_ignores_other_columns() -> None:
    rng = np.random.default_rng(0)
    logp = np.linspace(-2, 6, 20)
    y = -1.0 * logp + 0.5
    X = pd.DataFrame({"MolWt": rng.normal(size=20), "MolLogP": logp, "TPSA": rng.normal(size=20)})
    pred = models.logp_baseline().fit(X, y).predict(X)
    assert pred == pytest.approx(y)
