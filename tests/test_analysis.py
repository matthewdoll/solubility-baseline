import numpy as np
import pandas as pd
import pytest

from solubility_baseline import analysis, models

KNOWN = {
    "Clc1ccccc1": "halogenated aromatic",
    "ClCC(Cl)Cl": "halogenated aliphatic",
    "c1ccncc1": "heteroaromatic",
    "c1ccccc1": "carbocyclic aromatic",
    "C1CCCCC1": "aliphatic ring",
    "CCCCO": "acyclic polar",
    "CCCCCC": "acyclic hydrocarbon",
}


@pytest.mark.parametrize(("smiles", "expected"), KNOWN.items())
def test_chemical_class_of_known_molecules(smiles: str, expected: str) -> None:
    assert analysis.chemical_class(smiles) == expected


def test_halogenated_aromatic_takes_priority_over_aromatic() -> None:
    # A chlorinated pyridine is halogenated, heteroaromatic and aromatic; the
    # ordered rules must put it in exactly one class.
    assert analysis.chemical_class("Clc1ccncc1") == "halogenated aromatic"


def test_errors_by_class_counts_and_perfect_prediction() -> None:
    smiles = list(KNOWN)
    y = np.arange(len(smiles), dtype=float)
    table = analysis.errors_by_class(smiles, y, y)
    assert table["n"].sum() == len(smiles)
    assert table["rmse"].max() == 0.0
    assert table["bias"].abs().max() == 0.0


def test_errors_by_class_reports_bias_with_sign() -> None:
    smiles = ["c1ccccc1", "Cc1ccccc1"]
    y = np.array([-2.0, -3.0])
    table = analysis.errors_by_class(smiles, y, y + 0.5)
    assert table.loc["carbocyclic aromatic", "bias"] == pytest.approx(0.5)


def test_group_subsample_never_splits_a_group() -> None:
    train = np.arange(20)
    groups = np.repeat(np.arange(4), 5)
    rng = np.random.default_rng(0)
    subset = analysis.subsample_train(train, 0.5, groups, rng)
    for g in np.unique(groups[subset]):
        assert set(train[groups[train] == g]) <= set(subset)


def test_full_fraction_returns_whole_training_fold() -> None:
    train = np.arange(20)
    groups = np.repeat(np.arange(4), 5)
    rng = np.random.default_rng(0)
    assert np.array_equal(analysis.subsample_train(train, 1.0, groups, rng), train)


def test_learning_curve_shape_and_growth() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 2)), columns=["a", "b"])
    y = X["a"].to_numpy()
    splits = [(np.arange(0, 40), np.arange(40, 60)), (np.arange(20, 60), np.arange(0, 20))]
    curve = analysis.learning_curve(
        models.random_forest(n_estimators=20), X, y, splits, fractions=(0.25, 1.0)
    )
    assert len(curve) == 4
    assert curve.groupby("fraction")["n_train"].mean().is_monotonic_increasing
