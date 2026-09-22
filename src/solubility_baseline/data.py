"""Download, verify and load the ESOL solubility dataset.

The data are the supporting information of Delaney (2004), taken from the
publisher's Figshare deposit rather than from a downstream benchmark copy, so
that every row can be traced to the original paper.

    Delaney, J. S. ESOL: Estimating Aqueous Solubility Directly from
    Molecular Structure. J. Chem. Inf. Comput. Sci. 2004, 44 (3), 1000-1005.
    https://doi.org/10.1021/ci034243x

Source URL: https://ndownloader.figshare.com/files/14790314
Deposit DOI: 10.1021/ci034243x.s001 (licence CC BY-NC 4.0)
Accessed: 2026-09-18

The file holds 1,144 compounds, not the 1,128 usually quoted for ESOL. The
smaller figure is the MoleculeNet derivative, which removed some entries
without documenting which. Twenty-one SMILES strings occur twice in the
primary file. Some are one compound under two names, others are
stereoisomers that a stereochemistry-free SMILES cannot separate. They are
loaded as they stand; deduplication is a modelling decision and is made
where the train/test split is made.
"""

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

SOURCE_URL = "https://ndownloader.figshare.com/files/14790314"
SHA256 = "c12da8daa5b6867794c925b7df64d4c883f3f9bc1799a5ae9113bc3f586b3899"
N_ROWS = 1144

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "delaney_esol.csv"

# Column names in the raw file are long and contain punctuation, so they are
# renamed on load. Solubility is log10 of the molar concentration.
COLUMNS = {
    "Compound ID": "name",
    "measured log(solubility:mol/L)": "log_solubility",
    "ESOL predicted log(solubility:mol/L)": "esol_prediction",
    "SMILES": "smiles",
}


class DataIntegrityError(Exception):
    """The raw data file is present but does not match the recorded checksum or size."""


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path: Path, sha256: str | None = None, n_rows: int | None = None) -> None:
    """Raise DataIntegrityError unless the file matches the recorded digest and row count.

    Raises:
        FileNotFoundError: if the file does not exist.
        DataIntegrityError: if the digest or the number of data rows is wrong.
    """
    # Resolved at call time rather than as default arguments so that the
    # module constants can be overridden in tests.
    sha256 = SHA256 if sha256 is None else sha256
    n_rows = N_ROWS if n_rows is None else n_rows
    if not path.is_file():
        raise FileNotFoundError(f"ESOL data not found at {path}")
    actual = sha256_of(path)
    if actual != sha256:
        raise DataIntegrityError(
            f"{path} has SHA-256 {actual}, expected {sha256}. Delete it and re-run to re-download."
        )
    with path.open(newline="") as f:
        actual_rows = sum(1 for _ in f) - 1
    if actual_rows != n_rows:
        raise DataIntegrityError(f"{path} has {actual_rows} data rows, expected {n_rows}.")


def download(path: Path = DEFAULT_PATH, url: str = SOURCE_URL) -> Path:
    """Fetch the raw file to `path` unless a valid copy is already there, and return the path.

    A file that exists but fails verification is replaced.
    """
    try:
        verify(path)
        return path
    except (FileNotFoundError, DataIntegrityError):
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, path)
    verify(path)
    return path


def load(path: Path = DEFAULT_PATH, fetch: bool = True) -> pd.DataFrame:
    """Return the ESOL dataset as a dataframe with columns name, log_solubility, esol_prediction, smiles.

    Args:
        path: location of the raw CSV.
        fetch: download the file if it is missing or invalid. With `fetch=False`
            a missing file raises FileNotFoundError and a corrupt one raises
            DataIntegrityError.
    """
    if fetch:
        download(path)
    else:
        verify(path)
    df = pd.read_csv(path, usecols=list(COLUMNS)).rename(columns=COLUMNS)
    # A few SMILES in the raw file carry a trailing space.
    df["name"] = df["name"].str.strip()
    df["smiles"] = df["smiles"].str.strip()
    return df[list(COLUMNS.values())]
