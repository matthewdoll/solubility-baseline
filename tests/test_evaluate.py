import numpy as np
import pandas as pd
import pytest

from solubility_baseline import evaluate, models


def linear_data(n: int = 50) -> tuple[pd.DataFrame, np.ndarray]:
    logp = np.linspace(-2, 6, n)
    return pd.DataFrame({"MolLogP": logp}), -1.0 * logp + 0.5


def test_rmse_of_perfect_prediction_is_zero() -> None:
    y = np.array([1.0, -2.0, 3.5])
    assert evaluate.rmse(y, y) == 0.0
    assert evaluate.rmse(y, y + 2) == pytest.approx(2.0)


def test_every_index_in_exactly_one_test_fold() -> None:
    splits = evaluate.random_splits(23, n_folds=5)
    tests = np.concatenate([test for _, test in splits])
    assert sorted(tests) == list(range(23))
    for train, test in splits:
        assert not set(train) & set(test)


def test_out_of_fold_predictions_recover_an_exact_line() -> None:
    X, y = linear_data()
    splits = evaluate.random_splits(len(y))
    pred = evaluate.cross_val_predict(models.logp_baseline(), X, y, splits)
    scores = evaluate.score_folds(y, pred, splits)
    assert len(scores) == 5
    assert scores["rmse"].max() == pytest.approx(0.0, abs=1e-9)


def test_cross_val_predict_is_deterministic() -> None:
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(60, 3)), columns=["a", "b", "c"])
    y = X["a"].to_numpy() + rng.normal(scale=0.1, size=60)
    splits = evaluate.random_splits(len(y))
    first = evaluate.cross_val_predict(models.random_forest(n_estimators=20), X, y, splits)
    second = evaluate.cross_val_predict(models.random_forest(n_estimators=20), X, y, splits)
    # Not bit-exact: the forest averages its trees across threads, so the
    # order of that sum varies and the last bit with it. The seed fixes
    # everything that changes a prediction by more than rounding.
    np.testing.assert_allclose(first, second)


def test_summarise_reports_mean_and_sd() -> None:
    table = pd.DataFrame({"fold": [0, 1], "rmse": [1.0, 3.0], "r2": [0.5, 0.7]})
    out = evaluate.summarise({"m": table})
    assert out.loc["m", "rmse"] == pytest.approx(2.0)
    assert out.loc["m", "rmse_sd"] == pytest.approx(np.sqrt(2))
