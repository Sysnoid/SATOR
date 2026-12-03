"""Read the measured isothermal calorimetry for 65 cements.

Dataset 10.5281/zenodo.15212785, CC BY 4.0, publication date 2025-04-14.
Smilauer, Edelmannova and Reiterman, Ceramics-Silikaty 70 (2026) 16,
https://doi.org/10.13168/cs.2025.0048.

The record also carries affinity and exponential fit archives. Those are the
authors' full-curve approximations and are not loaded. Comment lines inside
each measured file repeat the same fitted coefficients; only the cement
identity and the three measured columns are read. The paste's class is
taken from the archive filename: the header name sometimes names only the
Portland component of a blend, or drops the CEM class.

Columns are hydration time in hours, heat flow in W/g and released heat in
J/g, both per gram of binder. The trailing number in a filename is Blaine
fineness, not a heat.
"""

from __future__ import annotations

import hashlib
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATASET_PAGE = "https://zenodo.org/records/15212785"
DATASET_DOI = "10.5281/zenodo.15212785"
PAPER_DOI = "10.13168/cs.2025.0048"
DOWNLOAD_URL = (
    "https://zenodo.org/api/records/15212785/files/Isothermal%20calorimetry-cements.zip/content"
)
# SHA-256 of the measured zip retrieved on 2026-12-03. The fit archives are excluded.
EXPECTED_SHA256 = "a93f2ca0b6e86087c933a126ff9211c7ebce6a444fb373eb5bb6461176bbe04e"
ARCHIVE_NAME = "isothermal-calorimetry-cements.zip"


@dataclass
class Paste:
    cement_id: str
    filename: str
    name: str
    family: str
    blaine_m2_kg: float
    water_binder: float
    time_h: np.ndarray
    flow_w_g: np.ndarray
    heat_j_g: np.ndarray

    def at(self, hour: float) -> tuple[float, float]:
        """Heat flow and released heat interpolated on this trace.

        The samples on either side of the hour are both used. A forecast
        calls through() first, so a sample after the origin is not here.
        """
        if hour < float(self.time_h[0]) or hour > float(self.time_h[-1]):
            raise RuntimeError(f"{self.cement_id} does not cover {hour:g} h")
        flow = float(np.interp(hour, self.time_h, self.flow_w_g))
        heat = float(np.interp(hour, self.time_h, self.heat_j_g))
        return flow, heat

    def through(self, origin_h: float) -> Paste:
        """Samples at or before origin_h. The last of those samples is the boundary."""
        keep = self.time_h <= origin_h
        if not np.any(keep):
            raise RuntimeError(f"{self.cement_id} has no sample at or before {origin_h:g} h")
        return Paste(
            self.cement_id,
            self.filename,
            self.name,
            self.family,
            self.blaine_m2_kg,
            self.water_binder,
            np.array(self.time_h[keep], copy=True),
            np.array(self.flow_w_g[keep], copy=True),
            np.array(self.heat_j_g[keep], copy=True),
        )


def fetch_archive(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": "sator-materials-hydration/1.0"})
    with urllib.request.urlopen(request, timeout=180) as response, dest.open("wb") as handle:
        handle.write(response.read())


def load_pastes(path: Path) -> tuple[list[Paste], str]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError(f"calorimetry checksum {digest} does not match the recorded Zenodo zip {EXPECTED_SHA256}.")
    with zipfile.ZipFile(path) as archive:
        names = sorted(name for name in archive.namelist() if name.lower().endswith(".csv"))
        pastes = [_load_one(name, archive.read(name)) for name in names]
    if len(pastes) != 65:
        raise RuntimeError(f"expected 65 measured cements, found {len(pastes)}")
    return pastes, digest


def family_of(label: str) -> str:
    text = label.upper()
    if "SORFIX" in text:
        return "alkali-activated"
    if "H-CEMENT" in text:
        return "sulfocalcic"
    if re.search(r"\d+\s*%", text) or "+" in text:
        return "blend"
    if "CEM III" in text or "CEM-III" in text:
        return "CEM III"
    if "CEM V" in text:
        return "CEM V"
    if "CEM II" in text or "CEM-II" in text:
        return "CEM II"
    if "CEM I" in text:
        return "CEM I"
    return "other"


def primary_id(pastes: list[Paste]) -> str:
    """Lower of the two central CEM I identities. Uses the name only."""
    identities = sorted(paste.cement_id for paste in pastes if paste.family == "CEM I")
    if len(identities) < 2:
        raise RuntimeError("primary holdout needs at least two CEM I pastes")
    return identities[(len(identities) - 1) // 2]


def _load_one(filename: str, payload: bytes) -> Paste:
    text = payload.decode("latin-1")
    name = _field(text, r"Cement name:\s*(.+)")
    blaine = float(_field(text, r"Blaine:\s*([0-9.]+)"))
    water = float(_field(text, r"w/b:\s*([0-9.]+)"))
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        try:
            rows.append(tuple(float(part) for part in parts))
        except ValueError:
            continue
    values = np.asarray(rows, dtype=float)
    if len(values) < 10:
        raise RuntimeError(f"{filename} has no measured calorimetry rows")
    order = np.argsort(values[:, 0])
    values = values[order]
    keep = np.concatenate([[True], np.diff(values[:, 0]) > 1e-9])
    values = values[keep]
    identity = re.match(r"(\d+)", Path(filename).name)
    if identity is None:
        raise RuntimeError(f"cannot read a cement id from {filename}")
    label = name or Path(filename).name
    return Paste(
        identity.group(1),
        Path(filename).name,
        label,
        family_of(Path(filename).name),
        blaine,
        water,
        values[:, 0],
        values[:, 1],
        values[:, 2],
    )


def _field(text: str, pattern: str) -> str:
    match = re.search(pattern, text)
    if match is None:
        raise RuntimeError(f"missing header field {pattern}")
    return match.group(1).strip().strip('"')
