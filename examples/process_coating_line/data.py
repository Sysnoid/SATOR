"""Load the Warwick Manufacturing Group comma-coater archive.

The numeric source is sheet ``Design matrix and Responses`` in
``Operating variables and responses.xlsx``. The zip is checked against the
published size and SHA-256 before it is read.
"""

from __future__ import annotations

import hashlib
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from io import BytesIO
from pathlib import Path

ZIP_URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC8703052.1/mmc1.zip"
ZIP_SHA256 = "1697536c8db4c225c6149c461684707444251a15531ae0a966843001e99ddad0"
ZIP_BYTES = 41_540_212
WORKBOOK = "Operating variables and responses.xlsx"
SHEET = "Design matrix and Responses"
FACTOR_SHEET = "Factors and levels"
DATA_DIR = Path(__file__).resolve().parent / "data"
ZIP_PATH = DATA_DIR / "mmc1.zip"

_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_DISPLAY_SUFFIXES = {f"{number:02d}" for number in range(7, 15)}
_ID_BATCH = re.compile(r"NEX_CAT(\d+)_")

OPERATOR_COLUMNS = (
    "comma_bar_gap_um",
    "web_speed_m_min",
    "oven_temperature_C",
    "air_speed_m_s",
    "coating_ratio_percent",
)
PLANNING_COLUMNS = OPERATOR_COLUMNS + ("solids_percent",)


def ensure_zip() -> Path:
    """Download the archive when the local file does not match the checksum."""
    if ZIP_PATH.is_file() and _checksum_ok(ZIP_PATH):
        return ZIP_PATH
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(ZIP_URL, ZIP_PATH)
    if not _checksum_ok(ZIP_PATH):
        raise RuntimeError(f"{ZIP_PATH} does not match the published SHA-256 or size")
    return ZIP_PATH


def load_study() -> dict:
    """Return development runs, validation runs, factor limits, and the audit."""
    archive = ensure_zip()
    with zipfile.ZipFile(archive) as outer, zipfile.ZipFile(BytesIO(outer.read(WORKBOOK))) as book:
        strings = _shared_strings(book)
        factors = _factor_limits(_sheet_rows(book, FACTOR_SHEET, strings))
        runs = _runs(_sheet_rows(book, SHEET, strings))
    development = tuple(run for run in runs if run["split"] == "development")
    validation = tuple(run for run in runs if run["split"] == "validation")
    if len(development) != 12 or len(validation) != 3:
        raise RuntimeError(
            f"expected 12 development and 3 validation runs, got {len(development)} and {len(validation)}"
        )
    return {
        "source": {
            "url": ZIP_URL,
            "sha256": ZIP_SHA256,
            "bytes": ZIP_BYTES,
            "workbook": WORKBOOK,
            "sheet": SHEET,
            "doi": "10.1016/j.jpowsour.2021.230689",
            "foil_basis": (
                "The sheet reports coating areal density in g/m2. "
                "Foil mass is not a column, so this pilot does not re-estimate it."
            ),
        },
        "factor_limits": factors,
        "development": development,
        "validation": validation,
        "audit": _audit(),
    }


def _checksum_ok(path: Path) -> bool:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return path.stat().st_size == ZIP_BYTES and digest == ZIP_SHA256


def _shared_strings(book: zipfile.ZipFile) -> list[str]:
    root = ET.fromstring(book.read("xl/sharedStrings.xml"))
    return ["".join((node.text or "") for node in item.iter(f"{_NS}t")) for item in root.findall(f"{_NS}si")]


def _sheet_rows(book: zipfile.ZipFile, sheet_name: str, strings: list[str]) -> list[dict[int, str]]:
    rels = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
    workbook = ET.fromstring(book.read("xl/workbook.xml"))
    relation = None
    for sheet in workbook.findall(f"{_NS}sheets/{_NS}sheet"):
        if sheet.attrib.get("name") == sheet_name:
            relation = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
    target = next(rel.attrib["Target"] for rel in rels if rel.attrib.get("Id") == relation)
    path = target if target.startswith("xl/") else f"xl/{target}"
    root = ET.fromstring(book.read(path))
    rows: dict[int, dict[int, str]] = {}
    for cell in root.iter(f"{_NS}c"):
        ref = cell.attrib.get("r")
        if not ref:
            continue
        column, row_number = _cell_ref(ref)
        rows.setdefault(row_number, {})[column] = _cell_text(cell, strings)
    return [rows[number] for number in sorted(rows)]


def _cell_ref(ref: str) -> tuple[int, int]:
    letters = "".join(char for char in ref if char.isalpha())
    digits = "".join(char for char in ref if char.isdigit())
    column = 0
    for char in letters:
        column = column * 26 + ord(char) - 64
    return column, int(digits)


def _cell_text(cell: ET.Element, strings: list[str]) -> str:
    kind = cell.attrib.get("t")
    value = cell.find(f"{_NS}v")
    if kind == "s" and value is not None and value.text:
        return strings[int(value.text)]
    if kind == "inlineStr":
        return "".join((node.text or "") for node in cell.iter(f"{_NS}t"))
    if value is not None and value.text:
        return value.text
    return ""


def _factor_limits(rows: list[dict[int, str]]) -> dict[str, dict[str, float]]:
    found: dict[str, dict[str, float]] = {}
    labels = {
        "comma": "comma_bar_gap_um",
        "web speed": "web_speed_m_min",
        "temperature": "oven_temperature_C",
        "air speed": "air_speed_m_s",
        "coating ratio": "coating_ratio_percent",
    }
    for row in rows:
        text = " ".join(row.values()).lower()
        for label, name in labels.items():
            if label in text:
                numbers = [_number(value) for value in row.values()]
                numeric = [value for value in numbers if value is not None]
                if len(numeric) >= 2:
                    found[name] = {"low": numeric[-2], "high": numeric[-1]}
    missing = [name for name in OPERATOR_COLUMNS if name not in found]
    if missing:
        raise RuntimeError(f"factor sheet is missing {missing}")
    return found


def _runs(rows: list[dict[int, str]]) -> list[dict]:
    split = "development"
    header: dict[str, int] | None = None
    parsed: list[dict] = []
    for row in rows:
        text = " ".join(row.values())
        if "Validation experiments" in text:
            split = "validation"
            header = None
            continue
        if "Experiment ID" in text:
            header = _header_map(row)
            continue
        if header is None:
            continue
        experiment = row.get(header["experiment_id"], "")
        if not experiment.startswith("NEX_"):
            continue
        parsed.append(_one_run(row, header, experiment, split))
    return parsed


def _header_map(row: dict[int, str]) -> dict[str, int]:
    wanted = {
        "experiment_id": "experiment id",
        "comma_bar_gap_um": "comma bar gap",
        "web_speed_m_min": "web speed",
        "oven_temperature_C": "temperature",
        "air_speed_m_s": "air speed",
        "coating_ratio_percent": "coating ratio",
        "defects": "visual coating defects",
        "wet_loading_g_m2": "mass loading wet",
        "dry_loading_g_m2": "mass loading dry",
        "solids_percent": "slurry solid content",
        "viscosity_pa_s": "slurry viscosity",
        "room_temperature_C": "temperature during coating",
        "humidity_percent": "humidity during coating",
    }
    found: dict[str, int] = {}
    for column, value in row.items():
        lowered = value.lower()
        for name, label in wanted.items():
            if label in lowered and name not in found:
                found[name] = column
    missing = [name for name in wanted if name not in found]
    if missing:
        raise RuntimeError(f"response sheet is missing {missing}")
    return found


def _one_run(row: dict[int, str], header: dict[str, int], experiment: str, split: str) -> dict:
    suffix = experiment.rsplit("_", 1)[-1]
    display = split == "development" and suffix in _DISPLAY_SUFFIXES
    batch_match = _ID_BATCH.search(experiment)
    if batch_match is None:
        raise RuntimeError(f"cannot read the batch from {experiment}")
    values = {name: _number(row.get(column, "")) for name, column in header.items() if name != "experiment_id"}
    return {
        "experiment_id": experiment,
        "split": split,
        "batch": int(batch_match.group(1)),
        "wet_loading_role": "display" if display else "measured",
        "defects": row.get(header["defects"], "") or "",
        **values,
    }


def _number(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _audit() -> list[dict[str, str]]:
    return [
        {"column": "comma bar gap", "unit": "um", "when_known": "operator sets it"},
        {"column": "web speed", "unit": "m/min", "when_known": "operator sets it"},
        {
            "column": "first oven temperature",
            "unit": "C",
            "when_known": "operator sets it; other zones stay at 110 C and 95 C",
        },
        {"column": "air speed", "unit": "m/s", "when_known": "operator sets it"},
        {"column": "coating ratio", "unit": "%", "when_known": "operator sets it"},
        {"column": "slurry solid content", "unit": "%", "when_known": "known before coating; follows the slurry batch"},
        {"column": "slurry viscosity", "unit": "Pa s", "when_known": "known before coating"},
        {"column": "room temperature and humidity", "unit": "C and %", "when_known": "scenario, not an operator knob"},
        {
            "column": "mass loading wet",
            "unit": "g/m2",
            "when_known": "oven inlet; design runs 07-14 are display readings",
        },
        {"column": "mass loading dry", "unit": "g/m2", "when_known": "downstream coating areal density"},
        {"column": "visual coating defects", "unit": "", "when_known": "downstream observation"},
        {
            "column": "cell capacity and thickness",
            "unit": "mixed",
            "when_known": "downstream; not used to choose the web speed",
        },
    ]
