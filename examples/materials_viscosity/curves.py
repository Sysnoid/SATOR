"""Read the eleven xanthan flow curves from the Mendeley rheology archive.

Version 4 of 10.17632/ntgfb38k69.4, CC BY 4.0.
Mrokowska and Krztoń-Maziopa, Data in Brief 46 (2023) 108865.
The zip also contains NaCl_0_XG_2019, from their 2019 Scientific Reports
study, and XG_NaCl_0.05, which is not one of the eleven preparations in
the data paper. Neither is a curve in this comparison.
"""

from __future__ import annotations

import csv
import hashlib
import io
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

SOURCE_URL = (
    "https://data.mendeley.com/public-files/datasets/ntgfb38k69/files/"
    "8261e43e-723c-476c-bd0d-fffced563cf0/file_downloaded"
)
DATASET_PAGE = "https://data.mendeley.com/datasets/ntgfb38k69/4"
DATASET_DOI = "10.17632/ntgfb38k69.4"
# SHA-256 of Rheological_data.zip retrieved on 2026-12-03.
EXPECTED_SHA256 = "c50696f0776fba1a721e6a2804480b2d2aa900e232f3e93eacbfd35403c904a4"

# Folder, addition order, NaCl molarity. Order follows the archive names.
PREPARATIONS = (
    ("NaCl_0_XG", "salt_then_polymer", 0.0),
    ("NaCl_0.1_XG", "salt_then_polymer", 0.1),
    ("NaCl_0.3_XG", "salt_then_polymer", 0.3),
    ("NaCl_0.4_XG", "salt_then_polymer", 0.4),
    ("NaCl_0.5_XG", "salt_then_polymer", 0.5),
    ("NaCl_0.7_XG", "salt_then_polymer", 0.7),
    ("XG_NaCl_0.1", "polymer_then_salt", 0.1),
    ("XG_NaCl_0.3", "polymer_then_salt", 0.3),
    ("XG_NaCl_0.5", "polymer_then_salt", 0.5),
    ("XG_NaCl_0.7", "polymer_then_salt", 0.7),
    ("XG_NaCl_0.9", "polymer_then_salt", 0.9),
)
EXCLUDED_FOLDERS = ("NaCl_0_XG_2019", "XG_NaCl_0.05")
PROTOCOL_LABEL = {
    "salt_then_polymer": "NaCl then xanthan",
    "polymer_then_salt": "xanthan then NaCl",
}


@dataclass(frozen=True)
class FlowCurve:
    folder: str
    archive_path: str
    protocol: str
    salt_mol_l: float
    shear_rate: list[float]
    shear_stress: list[float]
    viscosity: list[float]

    @property
    def key(self) -> str:
        return self.folder


@dataclass(frozen=True)
class Archive:
    path: Path
    sha256: str
    curves: list[FlowCurve]
    excluded_present: list[str]


def fetch_archive(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "sator-materials-viscosity/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, dest.open("wb") as handle:
        handle.write(response.read())
    return dest


def load_archive(path: Path) -> Archive:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError(
            f"archive checksum {digest} does not match the recorded rheology zip {EXPECTED_SHA256}. "
            "Refetch with: python examples/materials_viscosity/run.py --fetch"
        )
    wanted = {folder: (protocol, salt) for folder, protocol, salt in PREPARATIONS}
    curves: list[FlowCurve] = []
    excluded: list[str] = []
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        for name in package.namelist():
            folder = _folder_name(name)
            if folder is None:
                continue
            if folder in EXCLUDED_FOLDERS:
                excluded.append(folder)
                continue
            if folder not in wanted:
                raise RuntimeError(f"unexpected flow curve folder {folder}")
            protocol, salt = wanted[folder]
            shear, stress, viscosity = _read_flow(package.read(name).decode("utf-8"))
            curves.append(
                FlowCurve(
                    folder=folder,
                    archive_path=name,
                    protocol=protocol,
                    salt_mol_l=salt,
                    shear_rate=shear,
                    shear_stress=stress,
                    viscosity=viscosity,
                )
            )
    found = {curve.folder for curve in curves}
    missing = [folder for folder, _, _ in PREPARATIONS if folder not in found]
    if missing:
        raise RuntimeError(f"archive is missing preparations: {', '.join(missing)}")
    order = {folder: index for index, (folder, _, _) in enumerate(PREPARATIONS)}
    curves.sort(key=lambda curve: order[curve.folder])
    return Archive(path, digest, curves, sorted(set(excluded)))


def _folder_name(name: str) -> str | None:
    parts = name.replace("\\", "/").split("/")
    if len(parts) < 2 or parts[-1] != "flow_data.csv":
        return None
    return parts[-2]


def _read_flow(text: str) -> tuple[list[float], list[float], list[float]]:
    rows = list(csv.reader(io.StringIO(text)))
    header = next(index for index, row in enumerate(rows) if row and "shear rate" in row[0].lower())
    shear: list[float] = []
    stress: list[float] = []
    viscosity: list[float] = []
    for row in rows[header + 1 :]:
        if len(row) < 3 or not row[0]:
            continue
        shear.append(float(row[0]))
        stress.append(float(row[1]))
        viscosity.append(float(row[2]))
    if len(shear) < 2:
        raise RuntimeError("flow curve has fewer than two samples")
    return shear, stress, viscosity
