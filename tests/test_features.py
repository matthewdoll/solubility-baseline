import pytest

from solubility_baseline import features


def test_all_rdkit_descriptor_names_exist() -> None:
    assert set(features.RDKIT_DESCRIPTORS) <= set(features._RDKIT_FUNCTIONS)


@pytest.mark.parametrize("bad", ["C(C", "", "Xx"])
def test_malformed_smiles_raises_with_position(bad: str) -> None:
    with pytest.raises(ValueError, match="position 1"):
        features.featurise(["CCO", bad])


def test_featurise_shape_and_columns() -> None:
    X = features.featurise(["CCO", "c1ccccc1"])
    assert X.shape == (2, len(features.DESCRIPTORS))
    assert list(X.columns) == features.DESCRIPTORS
    assert set(features.ESOL_DESCRIPTORS) <= set(X.columns)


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
