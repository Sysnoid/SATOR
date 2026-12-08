"""Read the UCI concrete compressive-strength table.

Yeh, I-Cheng, Cement and Concrete Research 28 (1998) 1797.
Dataset 10.24432/C5PK67, donated 2007-08-02, 1030 rows and no missing values.
https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength

A mix is one combination of the seven ingredient quantities. Age is days,
strength is MPa. Exact duplicate rows are one specimen recorded twice.
The same mix at the same age with two different strengths is kept, and the
scored value is their mean.
"""

from __future__ import annotations

import csv
import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DATASET_PAGE = "https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength"
DATASET_DOI = "10.24432/C5PK67"
DOWNLOAD_URL = "https://archive.ics.uci.edu/static/public/165/data.csv"
# SHA-256 of data.csv retrieved on 2026-12-03.
EXPECTED_SHA256 = "8d4b15b6fc68cd932d745cbd663d5ceae66dd54422e99c1e4865f2936ab7e2af"
INGREDIENTS = (
    "Cement",
    "Blast Furnace Slag",
    "Fly Ash",
    "Water",
    "Superplasticizer",
    "Coarse Aggregate",
    "Fine Aggregate",
)
AGE = "Age"
STRENGTH = "Concrete compressive strength"


@dataclass(frozen=True)
class Mix:
    ingredients: tuple[float, ...]
    strengths_by_age: tuple[tuple[int, tuple[float, ...]], ...]

    def ages(self) -> tuple[int, ...]:
        return tuple(age for age, _ in self.strengths_by_age)

    def mean_at(self, age: int) -> float | None:
        for stored, values in self.strengths_by_age:
            if stored == age:
                return sum(values) / len(values)
        return None

    def span_at(self, age: int) -> float:
        for stored, values in self.strengths_by_age:
            if stored == age and len(values) > 1:
                return max(values) - min(values)
        return 0.0


def fetch_table(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": "sator-materials-strength/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response, dest.open("wb") as handle:
        handle.write(response.read())


def load_mixes(path: Path) -> tuple[list[Mix], str, int]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError(f"strength-table checksum {digest} does not match the recorded UCI file {EXPECTED_SHA256}.")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    grouped: dict[tuple[float, ...], dict[int, list[float]]] = {}
    seen: set[tuple[float, ...]] = set()
    duplicates = 0
    for row in rows:
        ingredients = tuple(round(float(row[name]), 4) for name in INGREDIENTS)
        age = int(float(row[AGE]))
        strength = float(row[STRENGTH])
        identity = (*ingredients, float(age), round(strength, 6))
        if identity in seen:
            duplicates += 1
            continue
        seen.add(identity)
        grouped.setdefault(ingredients, {}).setdefault(age, []).append(strength)
    mixes = [
        Mix(ingredients, tuple((age, tuple(values)) for age, values in sorted(by_age.items())))
        for ingredients, by_age in sorted(grouped.items())
    ]
    return mixes, digest, duplicates
