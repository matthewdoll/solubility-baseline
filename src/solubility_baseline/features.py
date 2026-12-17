"""RDKit descriptors for solubility modelling.

The set follows the General Solubility Equation,
log S = 0.5 - 0.01(MP - 25) - log P: dissolution costs the lattice energy and
gains the solvation energy. Melting point cannot be computed from a graph, so
the lattice term is represented by structural proxies for crystal packing.
Descriptors were chosen before looking at the target. None is constant across
ESOL. Three pairs correlated beyond |r| = 0.85 are kept; scripts/run_results.py
lists them.
"""

from collections.abc import Sequence

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

# Solvation: lipophilicity, size and the cost of forming a cavity in water.
_SOLVATION = ["MolLogP", "MolWt", "LabuteASA"]

# Polarity and hydrogen bonding with the solvent.
_POLARITY = [
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumHeteroatoms",
    "MaxPartialCharge",
    "MinPartialCharge",
]

# Lattice: flat aromatics stack and melt high; flexible, sp3-rich molecules
# pack poorly and melt low. Aromatic proportion is Delaney's own term.
_LATTICE = ["NumRotatableBonds", "FractionCSP3"]

# Functional group counts present in at least twenty compounds. Halogens
# first because organochlorines dominate the insoluble tail.
_GROUPS = [
    "fr_halogen",
    "fr_alkyl_halide",
    "fr_benzene",
    "fr_ether",
    "fr_amide",
    "fr_aniline",
    "fr_Al_OH",
    "fr_Ar_OH",
    "fr_Ar_N",
    "fr_ester",
    "fr_ketone",
    "fr_NH2",
    "fr_urea",
    "fr_nitro",
    "fr_pyridine",
    "fr_Ar_NH",
    "fr_sulfonamd",
]

RDKIT_DESCRIPTORS = _SOLVATION + _POLARITY + _LATTICE + _GROUPS
DESCRIPTORS = RDKIT_DESCRIPTORS + ["aromatic_proportion"]

_RDKIT_FUNCTIONS = dict(Descriptors.descList)


def mol_from_smiles(smiles: str) -> Chem.Mol:
    """Return the RDKit molecule for a SMILES string.

    Raises:
        ValueError: if the string does not parse or contains no atoms. RDKit
            returns None for the first and an empty molecule for the second.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Could not parse SMILES {smiles!r}")
    return mol


def canonical_smiles(smiles: str) -> str:
    """Return RDKit's canonical SMILES, the same string for every way of writing one structure."""
    return Chem.MolToSmiles(mol_from_smiles(smiles))


def aromatic_proportion(mol: Chem.Mol) -> float:
    """Return the fraction of heavy atoms that are aromatic."""
    # Hydrogens are implicit, so every atom in the graph is a heavy atom.
    atoms = mol.GetAtoms()
    return sum(atom.GetIsAromatic() for atom in atoms) / len(atoms)


def featurise(smiles: Sequence[str]) -> pd.DataFrame:
    """Return one row of descriptors per SMILES, columns in the order of DESCRIPTORS.

    Raises:
        ValueError: on the first SMILES that fails to parse, giving its position.
    """
    mols = []
    for i, s in enumerate(smiles):
        try:
            mols.append(mol_from_smiles(s))
        except ValueError as e:
            raise ValueError(f"{e} at position {i}") from e
    rows = []
    for mol in mols:
        row = {name: _RDKIT_FUNCTIONS[name](mol) for name in RDKIT_DESCRIPTORS}
        row["aromatic_proportion"] = aromatic_proportion(mol)
        rows.append(row)
    return pd.DataFrame(rows, columns=DESCRIPTORS)
