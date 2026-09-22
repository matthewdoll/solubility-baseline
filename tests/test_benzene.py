"""Benzene, end to end: the whole pipeline must place a known molecule within its own error bar."""

import numpy as np
import pytest

from solubility_baseline import data, evaluate, features, models, splits

BENZENE = "c1ccccc1"
MEASURED = -1.64  # Delaney's value for benzene, in log10(mol/L)


@pytest.fixture(scope="module")
def scaffold_predictions() -> tuple[np.ndarray, np.ndarray, list[str]]:
    df = data.load()
    X = features.featurise(df["smiles"])
    y = df["log_solubility"].to_numpy()
    pred = evaluate.cross_val_predict(
        models.random_forest(), X, y, splits.scaffold_splits(df["smiles"])
    )
    return y, pred, list(df["smiles"])


def test_dataset_benzene_value_is_unchanged(scaffold_predictions) -> None:
    y, _, smiles = scaffold_predictions
    assert y[smiles.index(BENZENE)] == pytest.approx(MEASURED)


def test_benzene_predicted_within_the_models_stated_error(scaffold_predictions) -> None:
    """The scaffold split holds out every benzene-scaffold compound, so this is
    a prediction for an unseen ring system, not an interpolation."""
    y, pred, smiles = scaffold_predictions
    i = smiles.index(BENZENE)
    stated_error = evaluate.rmse(y, pred)
    assert abs(pred[i] - MEASURED) < stated_error
