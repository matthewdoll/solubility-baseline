"""Chemical classes and learning curves for error analysis."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone

from solubility_baseline.evaluate import Split, rmse
from solubility_baseline.features import mol_from_smiles
from solubility_baseline.models import SEED
from solubility_baseline.splits import scaffold_groups

HALOGENS = {"F", "Cl", "Br", "I"}

# The first matching rule wins, so the classes partition the dataset.
# Halogenated aromatics come first because the polychlorinated biphenyls and
# organochlorine pesticides dominate the insoluble tail.
CLASSES = [
    "halogenated aromatic",
    "halogenated aliphatic",
    "heteroaromatic",
    "carbocyclic aromatic",
    "aliphatic ring",
    "acyclic polar",
    "acyclic hydrocarbon",
]


def chemical_class(smiles: str) -> str:
    """Assign a compound to one of CLASSES by structure."""
    mol = mol_from_smiles(smiles)
    atoms = list(mol.GetAtoms())
    halogen = any(a.GetSymbol() in HALOGENS for a in atoms)
    aromatic = any(a.GetIsAromatic() for a in atoms)
    heteroaromatic = any(a.GetIsAromatic() and a.GetSymbol() != "C" for a in atoms)
    ring = mol.GetRingInfo().NumRings() > 0
    polar = any(a.GetSymbol() in {"N", "O", "S", "P"} for a in atoms)

    if halogen and aromatic:
        return "halogenated aromatic"
    if halogen:
        return "halogenated aliphatic"
    if heteroaromatic:
        return "heteroaromatic"
    if aromatic:
        return "carbocyclic aromatic"
    if ring:
        return "aliphatic ring"
    if polar:
        return "acyclic polar"
    return "acyclic hydrocarbon"


def errors_by_class(smiles: Sequence[str], y: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Break out-of-fold error down by chemical class, with the class mean for reference."""
    df = pd.DataFrame(
        {
            "chemical_class": [chemical_class(s) for s in smiles],
            "y": np.asarray(y),
            "y_pred": np.asarray(y_pred),
        }
    )
    rows = []
    for name, group in df.groupby("chemical_class"):
        rows.append(
            {
                "chemical_class": name,
                "n": len(group),
                "mean_logS": group["y"].mean(),
                "rmse": rmse(group["y"], group["y_pred"]),
                "bias": (group["y_pred"] - group["y"]).mean(),
            }
        )
    order = {name: i for i, name in enumerate(CLASSES)}
    table = pd.DataFrame(rows).sort_values("chemical_class", key=lambda c: c.map(order))
    return table.set_index("chemical_class")


def subsample_train(
    train: np.ndarray, fraction: float, groups: np.ndarray | None, rng: np.random.Generator
) -> np.ndarray:
    """Take a fraction of a training fold.

    With `groups`, whole groups are taken so that a learning curve on a
    scaffold split never splits a scaffold between training and test.
    """
    if fraction >= 1.0:
        return train
    if groups is None:
        return rng.choice(train, size=max(1, int(round(fraction * len(train)))), replace=False)
    train_groups = groups[train]
    target = max(1, int(round(fraction * len(train))))
    taken: list[np.ndarray] = []
    size = 0
    for g in rng.permutation(np.unique(train_groups)):
        members = train[train_groups == g]
        taken.append(members)
        size += len(members)
        if size >= target:
            break
    return np.concatenate(taken)


def learning_curve(
    model: BaseEstimator,
    X: pd.DataFrame,
    y: np.ndarray,
    splits: list[Split],
    fractions: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 1.0),
    groups: np.ndarray | None = None,
    seed: int = SEED,
) -> pd.DataFrame:
    """Score the model on each test fold after training on a fraction of the training fold."""
    y = np.asarray(y)
    rows = []
    for fraction in fractions:
        # Reseeded per fraction so that every fraction starts from the same
        # state. With groups, each training set then contains the one below
        # it. Without, each size is a fresh draw, so the curve mixes the
        # effect of added data with that of a different sample.
        rng = np.random.default_rng(seed)
        for i, (train, test) in enumerate(splits):
            subset = subsample_train(train, fraction, groups, rng)
            fitted = clone(model).fit(X.iloc[subset], y[subset])
            rows.append(
                {
                    "fraction": fraction,
                    "fold": i,
                    "n_train": len(subset),
                    "rmse": rmse(y[test], fitted.predict(X.iloc[test])),
                }
            )
    return pd.DataFrame(rows)


def scaffold_group_ids(smiles: Sequence[str]) -> np.ndarray:
    """Return an integer scaffold group label per compound, for group-wise subsampling."""
    ids = np.empty(len(smiles), dtype=int)
    for label, members in enumerate(scaffold_groups(smiles).values()):
        ids[members] = label
    return ids
