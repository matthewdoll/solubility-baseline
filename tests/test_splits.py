import numpy as np
import pytest

from solubility_baseline import data, splits

# Two benzene-scaffold compounds, two naphthalenes, two acyclics.
SMILES = ["c1ccccc1", "Cc1ccccc1", "c1ccc2ccccc2c1", "Cc1ccc2ccccc2c1", "CCO", "CCCCO"]


def test_murcko_scaffold_strips_side_chains() -> None:
    assert splits.murcko_scaffold("Cc1ccccc1") == splits.murcko_scaffold("Clc1ccccc1")
    assert splits.murcko_scaffold("c1ccccc1") == "c1ccccc1"


def test_acyclic_compounds_share_the_empty_scaffold() -> None:
    assert splits.murcko_scaffold("CCO") == ""
    groups = splits.scaffold_groups(SMILES)
    assert groups[""] == [4, 5]


def test_folds_partition_the_dataset() -> None:
    folds = splits.scaffold_folds(SMILES, n_folds=3)
    assert sorted(np.concatenate(folds)) == list(range(len(SMILES)))


def test_splits_are_deterministic() -> None:
    first = splits.scaffold_splits(SMILES, n_folds=3)
    second = splits.scaffold_splits(SMILES, n_folds=3)
    for (tr1, te1), (tr2, te2) in zip(first, second):
        assert np.array_equal(tr1, tr2) and np.array_equal(te1, te2)


def test_no_scaffold_appears_in_both_train_and_test() -> None:
    """On the real dataset, no scaffold group is divided between train and test."""
    smiles = list(data.load()["smiles"])
    scaffolds = [splits.murcko_scaffold(s) for s in smiles]
    for train, test in splits.scaffold_splits(smiles):
        train_scaffolds = {scaffolds[i] for i in train}
        test_scaffolds = {scaffolds[i] for i in test}
        assert train_scaffolds.isdisjoint(test_scaffolds)
