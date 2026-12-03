"""Fetch and read the Cascaded Tanks estimation and test records.

The numeric source is ``dataBenchmark.mat`` (full precision). ``dataBenchmark.csv``
is the same series rounded by the authors; it is checked, not used for fitting.
The official loader reads the MAT file the same way
(``nonlinear_benchmarks.Cascaded_Tanks``).

Source
------
M. Schoukens, P. Mattsson, T. Wigren and J.P. Noël, Cascaded tanks benchmark
combining soft and hard nonlinearities, 4TU.ResearchData, dataset, version 1,
https://doi.org/10.4121/12960104.v1

Benchmark page
--------------
https://www.nonlinearbenchmark.org/benchmarks/cascaded-tanks

Fetch, from the repository root (the replay command does this itself)::

    python -c "from examples.process_cascaded_tanks.data import ensure_zip; ensure_zip()"

Direct file URL recorded by the official dataloader, with the published MD5::

    https://data.4tu.nl/file/d4810b78-6cdd-48fe-8950-9bd601e5f47f/3b697e42-01a4-4979-a370-813a456c36f5
    MD5 f832776ed1efdca4572338f467b7baec
    7520592 bytes
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ZIP_URL = "https://data.4tu.nl/file/d4810b78-6cdd-48fe-8950-9bd601e5f47f/3b697e42-01a4-4979-a370-813a456c36f5"
ZIP_MD5 = "f832776ed1efdca4572338f467b7baec"
ZIP_BYTES = 7_520_592
DOI = "10.4121/12960104.v1"

# Official benchmark loader: samples of the test output that may initialize state.
STATE_INIT_SAMPLES = 50

DATA_DIR = Path(__file__).resolve().parent / "data"
ZIP_PATH = DATA_DIR / "CascadedTanksFiles.zip"
MAT_NAME = "CascadedTanksFiles/dataBenchmark.mat"
CSV_NAME = "CascadedTanksFiles/dataBenchmark.csv"


@dataclass(frozen=True)
class Records:
    """Authors' split. Inputs and outputs are in sensor/actuator volts."""

    u_est: np.ndarray
    y_est: np.ndarray
    u_test: np.ndarray
    y_test: np.ndarray
    ts: float
    csv_max_abs_diff: dict[str, float]
    zip_md5: str

    @property
    def n(self) -> int:
        return int(self.u_est.shape[0])


def ensure_zip() -> Path:
    """Download the authors' zip into the local cache when the MD5 does not match."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.is_file() and _md5(ZIP_PATH) == ZIP_MD5 and ZIP_PATH.stat().st_size == ZIP_BYTES:
        return ZIP_PATH
    print(f"downloading {ZIP_URL}")
    urllib.request.urlretrieve(ZIP_URL, ZIP_PATH)
    digest = _md5(ZIP_PATH)
    size = ZIP_PATH.stat().st_size
    if digest != ZIP_MD5 or size != ZIP_BYTES:
        raise RuntimeError(f"zip check failed: md5={digest} bytes={size}, expected md5={ZIP_MD5} bytes={ZIP_BYTES}")
    return ZIP_PATH


def load_records() -> Records:
    """Load the MAT series and check that the CSV is the same records, rounded."""
    ensure_zip()
    with zipfile.ZipFile(ZIP_PATH) as archive:
        mat = loadmat(io.BytesIO(archive.read(MAT_NAME)))
        csv_text = archive.read(CSV_NAME).decode("utf-8")
    u_est = _col(mat, "uEst")
    u_test = _col(mat, "uVal")
    y_est = _col(mat, "yEst")
    y_test = _col(mat, "yVal")
    ts = float(np.asarray(mat["Ts"]).squeeze())
    if ts != 4.0:
        raise RuntimeError(f"expected Ts = 4 s from the benchmark MAT file, got {ts}")
    n = u_est.shape[0]
    if not (u_test.shape[0] == y_est.shape[0] == y_test.shape[0] == n):
        raise RuntimeError("estimation and test records do not share a length")
    csv_cols = _read_csv(csv_text)
    diffs = {
        name: float(np.max(np.abs(series - csv_cols[name])))
        for name, series in (("uEst", u_est), ("uVal", u_test), ("yEst", y_est), ("yVal", y_test))
    }
    if csv_cols["Ts"].shape != (1,) or float(csv_cols["Ts"][0]) != ts:
        raise RuntimeError("CSV sampling period does not match the MAT file")
    return Records(
        u_est=u_est,
        y_est=y_est,
        u_test=u_test,
        y_test=y_test,
        ts=ts,
        csv_max_abs_diff=diffs,
        zip_md5=ZIP_MD5,
    )


def _col(mat: dict, name: str) -> np.ndarray:
    series = np.asarray(mat[name], dtype=float).squeeze()
    if series.ndim != 1:
        raise RuntimeError(f"{name} is not a one-dimensional series")
    return series


def _read_csv(text: str) -> dict[str, np.ndarray]:
    lines = [line for line in text.splitlines() if line.strip()]
    header = [name.strip().strip('"') for name in lines[0].split(",")]
    columns: dict[str, list[float]] = {name: [] for name in header if name}
    for line in lines[1:]:
        for name, cell in zip(header, line.split(","), strict=False):
            if name and cell.strip():
                columns[name].append(float(cell))
    return {name: np.asarray(values, dtype=float) for name, values in columns.items()}


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    digest.update(path.read_bytes())
    return digest.hexdigest()
