"""Scaffold splitting.

A Bemis-Murcko scaffold is the ring systems of a molecule plus the linkers
between them, with all side chains removed: toluene and chlorobenzene both
reduce to benzene. Holding whole scaffold groups out of training tests the
model on ring systems it has never seen, which is the position a screening
campaign is actually in. A random split allows the model to train on two
hundred benzenes and be tested on the next one.

Acyclic compounds have no ring system and so share the empty scaffold. They
are kept as a single group, which is the strict reading: 318 of the 1,144
ESOL compounds are acyclic, so one fold is necessarily large. Splitting them
across folds would balance the folds at the cost of the thing being measured.
"""

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from rdkit.Chem.Scaffolds import MurckoScaffold

from solubility_baseline.evaluate import Split
from solubility_baseline.features import mol_from_smiles
from solubility_baseline.models import SEED


def murcko_scaffold(smiles: str) -> str:
    """Return the Bemis-Murcko scaffold of a SMILES string, empty for an acyclic molecule.

    Stereochemistry is ignored: most ESOL SMILES carry none, so including it
    would separate groups inconsistently across the dataset.
    """
    mol = mol_from_smiles(smiles)
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def scaffold_groups(smiles: Sequence[str]) -> dict[str, list[int]]:
    """Map each scaffold to the positions of the compounds that share it."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(smiles):
        groups[murcko_scaffold(s)].append(i)
    return dict(groups)


def scaffold_folds(smiles: Sequence[str], n_folds: int = 5, seed: int = SEED) -> list[np.ndarray]:
    """Assign whole scaffold groups to folds, largest group first into the smallest fold.

    Groups of equal size are shuffled under `seed` so the result does not
    depend on the order compounds happen to appear in the file.
    """
    groups = list(scaffold_groups(smiles).values())
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for group in groups:
        smallest = min(range(n_folds), key=lambda i: len(folds[i]))
        folds[smallest].extend(group)
    return [np.array(sorted(fold)) for fold in folds]


def scaffold_splits(smiles: Sequence[str], n_folds: int = 5, seed: int = SEED) -> list[Split]:
    """Return (train, test) index arrays for scaffold-grouped k-fold cross-validation."""
    folds = scaffold_folds(smiles, n_folds=n_folds, seed=seed)
    all_indices = np.arange(len(smiles))
    return [(np.setdiff1d(all_indices, test), test) for test in folds]
