"""Ingredient groups for the frozen day-7 strength split.

A group is a connected component at an L-infinity link. Roles follow the
seeded SHA-256 order in the 8 December protocol: ``n // 5`` final, ``n // 5``
calibration, and the rest development.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass

SPLIT_SEED = "20261208"
LINK_KG_M3 = 1.0


@dataclass(frozen=True)
class AssignedGroup:
    group_id: str
    role: str
    mixes: tuple

    @property
    def mix_count(self) -> int:
        return len(self.mixes)

    @property
    def specimen_count(self) -> int:
        return sum(len(values) for mix in self.mixes for _age, values in mix.strengths_by_age)


@dataclass(frozen=True)
class Split:
    seed_label: str
    link_kg_m3: float
    groups: tuple[AssignedGroup, ...]

    def counts(self) -> dict[str, dict[str, int]]:
        found = {}
        for role in ("development", "calibration", "final"):
            chosen = [group for group in self.groups if group.role == role]
            found[role] = {
                "groups": len(chosen),
                "mixes": sum(group.mix_count for group in chosen),
                "specimens": sum(group.specimen_count for group in chosen),
            }
        return found

    def group_of(self, mix) -> AssignedGroup:
        key = _key(mix.ingredients)
        for group in self.groups:
            for member in group.mixes:
                if _key(member.ingredients) == key:
                    return group
        raise KeyError(key)

    def identity(self) -> str:
        rows = [[group.group_id, group.role] for group in sorted(self.groups, key=lambda group: group.group_id)]
        return _digest(rows)


def assign_split(mixes: list, *, link_kg_m3: float = LINK_KG_M3, seed_label: str = SPLIT_SEED) -> Split:
    components = _components(mixes, link_kg_m3)
    ordered = sorted(components, key=lambda group: (_order_key(seed_label, group[0]), group[0]))
    count = len(ordered)
    final_count = count // 5
    calibration_count = count // 5
    development_count = count - calibration_count - final_count
    roles = (["development"] * development_count) + (["calibration"] * calibration_count) + (["final"] * final_count)
    groups = tuple(
        AssignedGroup(group_id, role, tuple(members)) for role, (group_id, members) in zip(roles, ordered, strict=True)
    )
    return Split(seed_label, link_kg_m3, groups)


def component_sizes(mixes: list, link_kg_m3: float) -> list[int]:
    return [len(members) for _group_id, members in _components(mixes, link_kg_m3)]


def evaluation_distances(split: Split) -> list[dict[str, float | str | None]]:
    """L-infinity distance from each final mix to the nearest development mix."""
    development = [mix.ingredients for group in split.groups if group.role == "development" for mix in group.mixes]
    rows = []
    for group in split.groups:
        if group.role != "final":
            continue
        for mix in group.mixes:
            distance = None if not development else min(_linf(mix.ingredients, other) for other in development)
            rows.append(
                {
                    "group_id": group.group_id,
                    "mix_key": _key(mix.ingredients),
                    "nearest_development_linf": distance,
                }
            )
    return rows


def _components(mixes: list, limit: float) -> list[tuple[str, list]]:
    parent = list(range(len(mixes)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for left in range(len(mixes)):
        for right in range(left + 1, len(mixes)):
            if _linf(mixes[left].ingredients, mixes[right].ingredients) <= limit:
                union(left, right)
    members: dict[int, list] = defaultdict(list)
    for index, mix in enumerate(mixes):
        members[find(index)].append(mix)
    groups = []
    for bucket in members.values():
        anchor = min(bucket, key=lambda mix: mix.ingredients)
        ordered = sorted(bucket, key=lambda mix: mix.ingredients)
        groups.append((_key(anchor.ingredients), ordered))
    return groups


def _key(ingredients) -> str:
    return "|".join(f"{float(value):.4f}" for value in ingredients)


def _order_key(seed_label: str, group_id: str) -> str:
    return hashlib.sha256(f"{seed_label}|{group_id}".encode()).hexdigest()


def _linf(left, right) -> float:
    return max(abs(float(a) - float(b)) for a, b in zip(left, right, strict=True))


def _digest(payload) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
