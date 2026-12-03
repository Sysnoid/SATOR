"""Read the PLOS ONE drying-kinetics workbook without adding a spreadsheet dependency.

The published file is supplementary s011 of
https://doi.org/10.1371/journal.pone.0341428
(Predictive modeling of apple slice drying, Golden Delicious).
It contains the sheet ``Drying Kinetics`` and a separate ``Drying Time`` sheet.
Only the kinetics sheet supplies moisture curves. Column letters and header
text are kept so the long-form table still identifies the original cells.
"""

from __future__ import annotations

import hashlib
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

SOURCE_URL = "https://doi.org/10.1371/journal.pone.0341428.s011"
SOURCE_PAGE = "https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0341428"
# SHA-256 of the file retrieved from SOURCE_URL on 2026-12-03.
EXPECTED_SHA256 = "b2f7d0129b640670cae12e781556675646f14d43f37f887cd9db3bfe66f812b6"

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
REL_NS = {"r": "http://schemas.openxmlformats.org/package/2006/relationships"}
CORE_NS = {
    "cp": "http://schemas.openxmlformats.org/package/2006/metadata/core-properties",
    "dcterms": "http://purl.org/dc/terms/",
}


@dataclass(frozen=True)
class Curve:
    sheet: str
    column: str
    header: str
    time_column: str
    time_header: str
    temperature_c: float
    thickness_mm: float
    time_min: list[float]
    moisture: list[float]

    @property
    def key(self) -> tuple[float, float]:
        return (self.temperature_c, self.thickness_mm)


@dataclass(frozen=True)
class Workbook:
    path: Path
    sha256: str
    created: str
    modified: str
    curves: list[Curve]
    drying_time_min: dict[tuple[float, float], float]


def fetch_workbook(dest: Path) -> Path:
    """Download s011. The DOI redirects to the PLOS spreadsheet."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "sator-materials-drying/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response, dest.open("wb") as handle:
        handle.write(response.read())
    return dest


def load_workbook(path: Path) -> Workbook:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError(
            f"workbook checksum {digest} does not match the recorded s011 file {EXPECTED_SHA256}. "
            "Refetch with: python examples/materials_drying/run.py --fetch"
        )
    with zipfile.ZipFile(path) as package:
        created, modified = _core_times(package)
        sheets = _sheet_paths(package)
        kinetics = _sheet_rows(package, sheets["Drying Kinetics"])
        curves = _kinetics_curves(kinetics)
        drying_time = _drying_time(package, sheets["Drying Time"])
    if len(curves) != 9:
        raise RuntimeError(f"expected 9 condition curves, found {len(curves)}")
    return Workbook(path, digest, created, modified, curves, drying_time)


def _core_times(package: zipfile.ZipFile) -> tuple[str, str]:
    root = ElementTree.fromstring(package.read("docProps/core.xml"))
    created = root.find("dcterms:created", CORE_NS)
    modified = root.find("dcterms:modified", CORE_NS)
    return (
        created.text if created is not None and created.text else "",
        modified.text if modified is not None and modified.text else "",
    )


def _sheet_paths(package: zipfile.ZipFile) -> dict[str, str]:
    workbook = ElementTree.fromstring(package.read("xl/workbook.xml"))
    rels = ElementTree.fromstring(package.read("xl/_rels/workbook.xml.rels"))
    targets = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels.findall("r:Relationship", REL_NS)}
    paths: dict[str, str] = {}
    for sheet in workbook.findall("m:sheets/m:sheet", NS):
        rel_id = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
        target = targets[rel_id]
        if not target.startswith("xl/"):
            target = "xl/" + target.lstrip("/")
        paths[sheet.attrib["name"]] = target
    return paths


def _sheet_rows(package: zipfile.ZipFile, internal_path: str) -> dict[tuple[str, int], str | float]:
    shared = _shared_strings(package)
    root = ElementTree.fromstring(package.read(internal_path))
    rows: dict[tuple[str, int], str | float] = {}
    for cell in root.findall("m:sheetData/m:row/m:c", NS):
        ref = cell.attrib.get("r", "")
        match = re.fullmatch(r"([A-Z]+)(\d+)", ref)
        value = cell.find("m:v", NS)
        if match is None or value is None or value.text is None:
            continue
        column, row_number = match.group(1), int(match.group(2))
        raw = value.text
        if cell.attrib.get("t") == "s":
            rows[(column, row_number)] = shared[int(raw)]
        else:
            rows[(column, row_number)] = float(raw)
    return rows


def _shared_strings(package: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in package.namelist():
        return []
    root = ElementTree.fromstring(package.read("xl/sharedStrings.xml"))
    strings: list[str] = []
    for item in root.findall("m:si", NS):
        strings.append("".join(node.text or "" for node in item.findall(".//m:t", NS)))
    return strings


def _header_map(rows: dict[tuple[str, int], str | float]) -> dict[str, str]:
    headers: dict[str, str] = {}
    for (column, row_number), value in rows.items():
        if row_number == 1 and isinstance(value, str):
            headers[column] = value.strip()
    return headers


def _kinetics_curves(rows: dict[tuple[str, int], str | float]) -> list[Curve]:
    headers = _header_map(rows)
    time_columns = [column for column, header in headers.items() if "time" in header.lower()]
    curves: list[Curve] = []
    for column, header in headers.items():
        if column in time_columns:
            continue
        temperature, thickness = _condition(header)
        time_column = _time_column_on_the_left(column, time_columns)
        time_header = headers[time_column]
        times: list[float] = []
        moistures: list[float] = []
        for (cell_column, row_number), value in sorted(rows.items(), key=lambda item: (item[0][1], item[0][0])):
            if cell_column != column or row_number == 1 or isinstance(value, str):
                continue
            time_value = rows.get((time_column, row_number))
            if not isinstance(time_value, float):
                raise RuntimeError(f"moisture cell {column}{row_number} has no time in column {time_column}")
            times.append(time_value)
            moistures.append(float(value))
        order = sorted(range(len(times)), key=times.__getitem__)
        curves.append(
            Curve(
                sheet="Drying Kinetics",
                column=column,
                header=header,
                time_column=time_column,
                time_header=time_header,
                temperature_c=temperature,
                thickness_mm=thickness,
                time_min=[times[index] for index in order],
                moisture=[moistures[index] for index in order],
            )
        )
    return sorted(curves, key=lambda curve: (curve.temperature_c, curve.thickness_mm, curve.column))


def _time_column_on_the_left(column: str, time_columns: list[str]) -> str:
    column_index = _column_index(column)
    candidates = [item for item in time_columns if _column_index(item) < column_index]
    if not candidates:
        raise RuntimeError(f"moisture column {column} has no time column to its left")
    return max(candidates, key=_column_index)


def _column_index(column: str) -> int:
    index = 0
    for character in column:
        index = index * 26 + (ord(character) - ord("A") + 1)
    return index


def _condition(header: str) -> tuple[float, float]:
    thickness = re.search(r"(\d+(?:\.\d+)?)\s*mm", header, flags=re.IGNORECASE)
    temperature = re.search(r"(\d+(?:\.\d+)?)\s*C", header, flags=re.IGNORECASE)
    if thickness is None or temperature is None:
        raise RuntimeError(f"cannot read temperature and thickness from header {header!r}")
    return float(temperature.group(1)), float(thickness.group(1))


def _drying_time(package: zipfile.ZipFile, internal_path: str) -> dict[tuple[float, float], float]:
    """Published duration table. It is not a fitting target."""
    rows = _sheet_rows(package, internal_path)
    headers = _header_map(rows)
    label_column = next(column for column, header in headers.items() if header.strip().upper() == "T")
    value_column = next(column for column, header in headers.items() if "drying time" in header.lower())
    published: dict[tuple[float, float], float] = {}
    for (column, row_number), value in rows.items():
        if column != label_column or row_number == 1 or not isinstance(value, str):
            continue
        minutes = rows.get((value_column, row_number))
        if isinstance(minutes, float):
            published[_condition(value)] = minutes
    return published
