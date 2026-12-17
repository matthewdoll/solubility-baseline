import pytest

from solubility_baseline import features


def test_all_rdkit_descriptor_names_exist() -> None:
    assert set(features.RDKIT_DESCRIPTORS) <= set(features._RDKIT_FUNCTIONS)


@pytest.mark.parametrize("bad", ["C(C", "", "Xx"])
def test_malformed_smiles_raises_with_position(bad: str) -> None:
    with pytest.raises(ValueError, match="position 1"):
        features.featurise(["CCO", bad])


def test_canonical_smiles_is_the_same_for_two_spellings() -> None:
    # Phenobarbital as it appears twice in ESOL, under two names.
    first = "O=C1NC(=O)NC(=O)C1(CC)c1ccccc1"
    second = "CCC1(C(=O)NC(=O)NC1=O)c2ccccc2"
    assert first != second
    assert features.canonical_smiles(first) == features.canonical_smiles(second)
    assert features.canonical_smiles("CCO") != features.canonical_smiles("CCCO")


def test_featurise_shape_and_columns() -> None:
    X = features.featurise(["CCO", "c1ccccc1"])
    assert X.shape == (2, len(features.DESCRIPTORS))
    assert list(X.columns) == features.DESCRIPTORS


def test_known_molecules() -> None:
    X = features.featurise(["c1ccccc1", "Cc1ccccc1", "CCCO"])
    benzene, toluene, propanol = X.iloc[0], X.iloc[1], X.iloc[2]

    assert benzene["aromatic_proportion"] == 1.0
    assert toluene["aromatic_proportion"] == pytest.approx(6 / 7)
    assert propanol["aromatic_proportion"] == 0.0

    assert benzene["MolWt"] == pytest.approx(78.11, abs=0.01)
    assert toluene["MolWt"] == pytest.approx(92.14, abs=0.01)

    # A bond to a terminal methyl is not counted as rotatable.
    assert benzene["NumRotatableBonds"] == 0
    assert toluene["NumRotatableBonds"] == 0
    assert propanol["NumRotatableBonds"] == 1

    assert benzene["fr_benzene"] == 1
    assert propanol["fr_benzene"] == 0
    assert propanol["fr_Al_OH"] == 1
    assert propanol["NumHDonors"] == 1
    assert benzene["TPSA"] == 0.0
    assert benzene["FractionCSP3"] == 0.0
    assert propanol["FractionCSP3"] == 1.0
