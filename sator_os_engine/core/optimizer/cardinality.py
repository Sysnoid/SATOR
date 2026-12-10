"""At most K non-zero ingredients, and a minimum dose when an ingredient is used."""

from __future__ import annotations

from itertools import combinations, product
from typing import Any

import numpy as np

from .project import physical_violations, project_to_feasible
from .utils import ratio_min_denominator

_SUPPORT_LIMIT = 64


def _supports(groups: list[dict[str, Any]], dim: int) -> list[list[int]]:
    if groups:
        return [list(group["indices"]) for group in groups]
    return [list(range(dim))]


def sparsify(
    x: np.ndarray,
    groups: list[dict[str, Any]],
    *,
    max_nonzero: int | None,
    min_dose: float | None,
) -> np.ndarray:
    y = np.asarray(x, dtype=float).reshape(-1).copy()
    for idxs in _supports(groups, y.size):
        if min_dose is not None:
            for i in idxs:
                if 0.0 < y[i] < float(min_dose):
                    y[i] = 0.0
        if max_nonzero is None:
            continue
        positive = [i for i in idxs if y[i] > 1e-12]
        while len(positive) > int(max_nonzero):
            smallest = min(positive, key=lambda i: y[i])
            y[smallest] = 0.0
            positive.remove(smallest)
    return y


def lock_zeros(
    x: np.ndarray,
    bounds: list[tuple[float, float]],
    groups: list[dict[str, Any]],
    max_nonzero: int | None,
    min_dose: float | None,
) -> list[tuple[float, float]]:
    if max_nonzero is None and min_dose is None:
        return bounds
    locked = list(bounds)
    for idxs in _supports(groups, len(x)):
        for i in idxs:
            if float(x[i]) <= 1e-12:
                locked[i] = (0.0, 0.0)
    return locked


def apply_cardinality(
    x: np.ndarray,
    bounds: list[tuple[float, float]],
    groups: list[dict[str, Any]] | None,
    ratios: list[dict[str, Any]] | None,
    *,
    max_nonzero: int | None = None,
    min_dose: float | None = None,
    supports: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, bool]:
    """Project onto the feasible set, then enforce cardinality on ``supports``.

    ``supports`` defaults to the sum groups. Pass a different list when the
    cardinality limit covers ingredients that are not tied to a sum constraint.
    """
    groups = list(groups or [])
    limited = groups if supports is None else list(supports)
    if max_nonzero is None and min_dose is None:
        y = sparsify(x, limited, max_nonzero=max_nonzero, min_dose=min_dose)
        locked = lock_zeros(y, bounds, limited, max_nonzero, min_dose)
        return project_to_feasible(y, locked, groups, ratios)
    target = np.asarray(x, dtype=float).reshape(-1)
    if not physical_violations(
        target,
        bounds,
        groups,
        ratios,
        max_nonzero=max_nonzero,
        min_dose=min_dose,
        supports=limited,
    ):
        return target.copy(), True
    governed = _governed(limited, int(target.shape[0]))
    best: tuple[float, np.ndarray] | None = None
    for active in _active_sets(target, bounds, limited, max_nonzero=max_nonzero, min_dose=min_dose):
        projected = _project_active(target, bounds, groups, ratios, active, governed, min_dose)
        if projected is None:
            continue
        point, _ok = projected
        if physical_violations(
            point,
            bounds,
            groups,
            ratios,
            max_nonzero=max_nonzero,
            min_dose=min_dose,
            supports=limited,
        ):
            continue
        distance = float(np.sum((point - target) ** 2))
        if best is None or distance < best[0]:
            best = (distance, point)
    if best is not None:
        return best[1], True
    y = sparsify(target, limited, max_nonzero=max_nonzero, min_dose=min_dose)
    locked = lock_zeros(y, bounds, limited, max_nonzero, min_dose)
    return project_to_feasible(y, locked, groups, ratios)


def _active_sets(
    x: np.ndarray,
    bounds: list[tuple[float, float]],
    groups: list[dict[str, Any]],
    *,
    max_nonzero: int | None,
    min_dose: float | None,
) -> list[list[int]]:
    """Legal active sets, greedy first, capped so a wide group is not expanded."""
    chosen: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()

    def add(active: list[int]) -> bool:
        key = tuple(sorted(int(index) for index in active))
        if key in seen:
            return True
        if len(chosen) >= _SUPPORT_LIMIT:
            return False
        seen.add(key)
        chosen.append(list(key))
        return True

    greedy = sparsify(x, groups, max_nonzero=max_nonzero, min_dose=min_dose)
    greedy_active: list[int] = []
    for indices in _supports(groups, greedy.size):
        greedy_active.extend(index for index in indices if float(greedy[index]) > 1e-12)
    add(greedy_active)
    per_group: list[list[list[int]]] = []
    for indices in _supports(groups, len(bounds)):
        choices = _choices_for(indices, bounds, max_nonzero)
        if not choices:
            return chosen
        per_group.append(choices)
    total = 1
    for choices in per_group:
        total *= len(choices)
        if total > _SUPPORT_LIMIT:
            return chosen
    for combo in product(*per_group):
        union: list[int] = []
        for part in combo:
            union.extend(part)
        if not add(union):
            return chosen
    return chosen


def _governed(groups: list[dict[str, Any]], dim: int) -> list[int]:
    """Indices whose activity the cardinality rule may change."""
    if not groups:
        return list(range(dim))
    seen: list[int] = []
    for group in groups:
        for raw in group.get("indices", []):
            try:
                index = int(raw)
            except (TypeError, ValueError):
                continue
            if 0 <= index < dim and index not in seen:
                seen.append(index)
    return seen


def _choices_for(
    indices: list[int],
    bounds: list[tuple[float, float]],
    max_nonzero: int | None,
) -> list[list[int]]:
    forced = [index for index in indices if float(bounds[index][0]) > 1e-8]
    optional = [index for index in indices if index not in forced]
    room = len(optional) if max_nonzero is None else int(max_nonzero) - len(forced)
    if room < 0:
        return []
    choices: list[list[int]] = []
    for count in range(min(room, len(optional)) + 1):
        for combo in combinations(optional, count):
            if len(choices) == _SUPPORT_LIMIT:
                # The caller uses the greedy support for groups above the search budget.
                return []
            choices.append(forced + list(combo))
    return choices


def _project_active(
    x: np.ndarray,
    bounds: list[tuple[float, float]],
    groups: list[dict[str, Any]],
    ratios: list[dict[str, Any]] | None,
    active: list[int],
    governed: list[int],
    min_dose: float | None,
) -> tuple[np.ndarray, bool] | None:
    active_set = {int(index) for index in active}
    locked = list(bounds)
    for index in governed:
        low, high = bounds[index]
        if index not in active_set:
            if float(low) > 1e-8:
                return None
            locked[index] = (0.0, 0.0)
            continue
        if min_dose is None:
            continue
        floor = float(min_dose)
        if floor > float(high) + 1e-12:
            return None
        locked[index] = (max(float(low), floor), float(high))
    for ratio in ratios or []:
        floor = ratio_min_denominator(ratio)
        if floor is None:
            continue
        try:
            denominator = int(ratio.get("j", -1))
        except (TypeError, ValueError):
            continue
        if 0 <= denominator < len(locked) and locked[denominator][1] + 1e-12 < float(floor):
            return None
    if any(low > high for low, high in locked):
        return None
    return project_to_feasible(x, locked, groups, ratios)
