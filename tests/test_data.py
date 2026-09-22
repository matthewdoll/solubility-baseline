from pathlib import Path

import pytest

from solubility_baseline import data

# A three-row stand-in for the raw file, in its exact format: quoted names
# containing commas, CRLF line endings and a trailing space on one SMILES.
FIXTURE = (
    "Compound ID,measured log(solubility:mol/L),ESOL predicted log(solubility:mol/L),SMILES\r\n"
    '"1,1,1-Trichloroethane",-2,-2.232,CC(Cl)(Cl)Cl\r\n'
    "Benzene,-1.64,-2.062,c1ccccc1 \r\n"
    "Warfarin,-3.893,-3.913,CC(=O)CC(c1ccccc1)c3c(O)c2ccccc2oc3=O\r\n"
)


@pytest.fixture
def raw_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write the fixture to disk and point the module's checksum and row count at it."""
    path = tmp_path / "esol.csv"
    path.write_bytes(FIXTURE.encode())
    monkeypatch.setattr(data, "SHA256", data.sha256_of(path))
    monkeypatch.setattr(data, "N_ROWS", 3)
    return path


def test_load_returns_documented_columns(raw_file: Path) -> None:
    df = data.load(raw_file, fetch=False)
    assert list(df.columns) == ["name", "log_solubility", "esol_prediction", "smiles"]
    assert len(df) == 3
    assert df.loc[0, "name"] == "1,1,1-Trichloroethane"
    assert df.loc[1, "smiles"] == "c1ccccc1"
    assert df.loc[1, "log_solubility"] == pytest.approx(-1.64)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        data.load(tmp_path / "absent.csv", fetch=False)


def test_corrupted_file_raises(raw_file: Path) -> None:
    raw_file.write_bytes(FIXTURE.replace("-1.64", "-1.46").encode())
    with pytest.raises(data.DataIntegrityError, match="SHA-256"):
        data.load(raw_file, fetch=False)


def test_wrong_row_count_raises(raw_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data, "N_ROWS", 1144)
    with pytest.raises(data.DataIntegrityError, match="rows"):
        data.verify(raw_file)


def test_download_is_skipped_when_file_is_valid(raw_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args, **kwargs):
        raise AssertionError("network was used although a valid file exists")

    monkeypatch.setattr(data.urllib.request, "urlretrieve", fail)
    assert data.download(raw_file) == raw_file


def test_download_replaces_corrupted_file(raw_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good = raw_file.read_bytes()
    raw_file.write_bytes(good[:-10])

    def fake_retrieve(url: str, path: Path) -> None:
        Path(path).write_bytes(good)

    monkeypatch.setattr(data.urllib.request, "urlretrieve", fake_retrieve)
    assert data.download(raw_file) == raw_file
    data.verify(raw_file)
