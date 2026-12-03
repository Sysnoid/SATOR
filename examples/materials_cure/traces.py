"""Read the DTU wind-blade epoxy DSC traces.

Dataset 10.5281/zenodo.8113838, CC BY 4.0, publication date 2023-07-04.
Jørgensen, Mikkelsen and Andersen, IOP Conf. Ser.: Mater. Sci. Eng. 1293 (2023) 012015.
Seven isothermal holds (40 to 100 °C) and five ramps (2 to 20 K/min).
The separate glass-transition files are not cure curves and are not loaded.

Netzsch wrote exothermic heat downward (EXO -1). Reaction heat flow here is
the positive exotherm, mW/mg. A linear baseline joins the median signal on
0–40 °C to the median on 200–230 °C for a ramp, and a horizontal line at the
median of the last tenth of an isothermal hold. Total cure enthalpy is the
peak area of the slowest development ramp.
"""

from __future__ import annotations

import hashlib
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATASET_PAGE = "https://zenodo.org/records/8113838"
DATASET_DOI = "10.5281/zenodo.8113838"
PAPER_DOI = "10.1088/1757-899X/1293/1/012015"
# SHA-256 over the sorted kinetic filenames and the SHA-256 of each file.
EXPECTED_SET_SHA256 = "ee76b48b54ca546cc7fcc440fb2d94fb1af96aab0a575510918b5f90fd4a2f47"
KINETIC_FILES = (
    "Dynamic_1_D10_enthalpy_2kmin.csv",
    "Dynamic_2_D11_enthalpy_5kmin.csv",
    "Dynamic_3_E1_enthalpy_10kmin.csv",
    "Dynamic_4_D12_enthalpy_15kmin.csv",
    "Dynamic_5_D9_enthalpy_20kmin.csv",
    "Isotherm_1_SW2519_D4_ISO40_250K_mod.csv",
    "Isotherm_2_SW2519_A7_ISO50_250K_mod.csv",
    "Isotherm_3_SW2519_A9_ISO60_250K_mod.csv",
    "Isotherm_4_SW2519_A10_ISO70_250K_mod.csv",
    "Isotherm_5_SW2519_A8_ISO80_250K_mod.csv",
    "Isotherm_6_SW2519_A6_ISO90_250K_mod.csv",
    "Isotherm_7_SW2519_A4_ISO100_250K_mod.csv",
)


@dataclass
class Run:
    filename: str
    kind: str
    level: float
    time_min: np.ndarray
    measured_c: np.ndarray
    nominal_c: np.ndarray
    excess_mW_mg: np.ndarray
    enthalpy_J_g: np.ndarray
    anchor_gap: float

    @property
    def key(self) -> str:
        return self.filename


def fetch_traces(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name in KINETIC_FILES:
        target = dest / name
        url = f"https://zenodo.org/api/records/8113838/files/{name}/content"
        request = urllib.request.Request(url, headers={"User-Agent": "sator-materials-cure/1.0"})
        with urllib.request.urlopen(request, timeout=180) as response, target.open("wb") as handle:
            handle.write(response.read())


def load_runs(dest: Path) -> tuple[list[Run], str]:
    missing = [name for name in KINETIC_FILES if not (dest / name).exists()]
    if missing:
        raise RuntimeError(f"missing {missing[0]}. Fetch with: python examples/materials_cure/run.py --fetch")
    digest = _set_digest(dest)
    if digest != EXPECTED_SET_SHA256:
        raise RuntimeError(
            f"kinetic-file checksum {digest} does not match the recorded Zenodo set {EXPECTED_SET_SHA256}."
        )
    runs = [_load_one(dest / name) for name in KINETIC_FILES]
    return runs, digest


def reference_enthalpy(runs: list[Run]) -> tuple[float, Run]:
    """Peak area of the slowest development ramp."""
    ramps = [run for run in runs if run.kind == "ramp"]
    if not ramps:
        raise RuntimeError("total enthalpy needs at least one development ramp")
    chosen = min(ramps, key=lambda run: run.level)
    return float(chosen.enthalpy_J_g[-1]), chosen


def _set_digest(dest: Path) -> str:
    total = hashlib.sha256()
    for name in sorted(KINETIC_FILES):
        digest = hashlib.sha256((dest / name).read_bytes()).hexdigest()
        total.update(name.encode())
        total.update(digest.encode())
    return total.hexdigest()


def _load_one(path: Path) -> Run:
    text = path.read_bytes().decode("latin-1")
    lines = text.splitlines()
    header = next(line for line in lines if line.startswith("##"))
    columns = [cell.strip() for cell in header[2:].split(";")]
    heat_index = next(
        index for index, name in enumerate(columns) if name.startswith("DSC(avg)") or name.startswith("DSC/")
    )
    rows = []
    started = False
    for line in lines:
        if line.startswith("##"):
            started = True
            continue
        if started and line.strip():
            rows.append([float(part) for part in line.split(";")])
    data = np.asarray(rows, dtype=float)
    kind, level = _identity(path.name)
    if kind == "ramp":
        data = _heating_segment(data)
        nominal = -40.0 + level * (data[:, 1] - data[0, 1])
        excess, gap = _ramp_excess(data[:, 0], -data[:, heat_index])
    else:
        data = data[data[:, -1] == 1]
        nominal = np.full(len(data), level)
        excess, gap = _isotherm_excess(-data[:, heat_index])
    time_min = data[:, 1]
    step = np.diff(time_min, prepend=time_min[0])
    step[0] = 0.0
    enthalpy = np.cumsum(np.clip(excess, 0.0, None) * step) * 60.0
    return Run(path.name, kind, level, time_min, data[:, 0], nominal, excess, enthalpy, gap)


def _identity(filename: str) -> tuple[str, float]:
    ramp = re.search(r"(\d+)kmin", filename)
    if ramp:
        return "ramp", float(ramp.group(1))
    hold = re.search(r"ISO(\d+)", filename)
    if hold:
        return "isotherm", float(hold.group(1))
    raise RuntimeError(f"cannot read the program from {filename}")


def _heating_segment(data: np.ndarray) -> np.ndarray:
    best = None
    best_rise = -np.inf
    for segment in np.unique(data[:, -1]):
        block = data[data[:, -1] == segment]
        rise = float(block[-1, 0] - block[0, 0])
        if rise > best_rise:
            best = block
            best_rise = rise
    if best is None:
        raise RuntimeError("DSC file has no heating segment")
    return best


def _ramp_excess(temperature: np.ndarray, exo: np.ndarray) -> tuple[np.ndarray, float]:
    left = _median_band(temperature, exo, 0.0, 40.0)
    right = _median_band(temperature, exo, 200.0, 230.0)
    left_t = float(np.median(temperature[(temperature >= 0.0) & (temperature <= 40.0)]))
    right_t = float(np.median(temperature[(temperature >= 200.0) & (temperature <= 230.0)]))
    baseline = left + (right - left) * (temperature - left_t) / (right_t - left_t)
    return exo - baseline, float(right - left)


def _isotherm_excess(exo: np.ndarray) -> tuple[np.ndarray, float]:
    tail = exo[int(len(exo) * 0.9) :]
    baseline = float(np.median(tail))
    return exo - baseline, 0.0


def _median_band(temperature: np.ndarray, values: np.ndarray, low: float, high: float) -> float:
    band = values[(temperature >= low) & (temperature <= high)]
    if len(band) == 0:
        raise RuntimeError(f"no baseline samples between {low} and {high} °C")
    return float(np.median(band))
