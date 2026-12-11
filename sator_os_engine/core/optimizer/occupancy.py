"""Keep a snapped recipe off pending and measured settings unless the study asked."""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from itertools import product
from typing import Any

import numpy as np

from .project import physical_violations
from .space import (
    _resolution_frame,
    balance_resolved_sums,
    encode_dataset,
    resolution_tick_count,
    resolution_ticks,
    snap_numeric,
)

_GRID_LIMIT = 64


def physical_key(row: np.ndarray, *, decimals: int = 8) -> tuple[float, ...]:
    """Identity of a snapped recipe.

    Eight decimals covers an ordinary declared resolution. A finer step keeps
    enough digits that one step does not collapse into its neighbor.
    """
    return tuple(round(float(value), decimals) for value in np.asarray(row, dtype=float).reshape(-1))


def _identity_decimals(params: list[dict[str, Any]]) -> int:
    decimals = 8
    for param in params:
        if param.get("type", "float") in ("int", "categorical"):
            continue
        step = param.get("resolution")
        if step is None:
            continue
        step_f = abs(float(step))
        if not np.isfinite(step_f) or step_f <= 0 or step_f >= 1e-8:
            continue
        decimals = max(decimals, int(np.ceil(-np.log10(step_f))))
    return min(decimals, 15)


def _level_count(param: dict[str, Any]) -> int | None:
    """How many declared levels this factor has, without building them."""
    kind = param.get("type", "float")
    if kind == "int":
        lo = int(param["min"])
        hi = int(param["max"])
        if hi < lo:
            return None
        return hi - lo + 1
    if kind == "categorical":
        count = len(param.get("choices") or [])
        return count if count >= 1 else None
    return resolution_tick_count(param)


def _levels(param: dict[str, Any]) -> list[float] | None:
    kind = param.get("type", "float")
    if kind == "int":
        return [float(value) for value in range(int(param["min"]), int(param["max"]) + 1)]
    if kind == "categorical":
        count = len(param.get("choices") or [])
        if count < 1:
            return None
        return [float(index) for index in range(count)]
    return resolution_ticks(param)


def _keep_feasible(
    raw_rows: list[np.ndarray],
    params: list[dict[str, Any]],
    bounds: list[tuple[float, float]],
    groups: list[dict[str, Any]] | None,
    ratios: list[dict[str, Any]] | None,
    *,
    max_nonzero: int | None = None,
    min_dose: float | None = None,
) -> list[np.ndarray]:
    decimals = _identity_decimals(params)
    rows: list[np.ndarray] = []
    seen: set[tuple[float, ...]] = set()
    for raw in raw_rows:
        snapped = snap_numeric(np.asarray(raw, dtype=float), params)
        snapped = balance_resolved_sums(snapped, params, groups)
        if physical_violations(
            snapped,
            bounds,
            groups,
            ratios,
            params=params,
            max_nonzero=max_nonzero,
            min_dose=min_dose,
        ):
            continue
        key = physical_key(snapped, decimals=decimals)
        if key in seen:
            continue
        seen.add(key)
        rows.append(snapped)
    return rows


def _sum_line(
    params: list[dict[str, Any]],
    bounds: list[tuple[float, float]],
    groups: list[dict[str, Any]] | None,
    ratios: list[dict[str, Any]] | None,
    *,
    max_nonzero: int | None = None,
    min_dose: float | None = None,
) -> list[np.ndarray] | None:
    """Legal ticks on one two-factor sum. A longer line is not built.

    This is the finite-grid rule: both values are resolution ticks, they sum
    to the target, and they pass the ratio band. The full rectangle is not
    allocated. A free factor with more than 64 ticks returns no line.
    """
    if len(params) != 2 or not groups or len(groups) != 1:
        return None
    indices = [int(index) for index in groups[0].get("indices", [])]
    if set(indices) != {0, 1}:
        return None
    counts = [_level_count(param) for param in params]
    if any(count is None or count < 1 for count in counts):
        return None
    free = 0 if counts[0] <= counts[1] else 1
    if counts[free] > _GRID_LIMIT:
        return None
    other = 1 - free
    free_frame = _resolution_frame(params[free])
    other_frame = _resolution_frame(params[other])
    if free_frame is None or other_frame is None:
        return None
    origin, step_d, k_max = free_frame
    other_origin, other_step, other_max = other_frame
    other_step_ratio = Fraction(other_step)
    target = Decimal(str(groups[0].get("target", groups[0].get("target_sum", 1.0))))
    raw_rows: list[np.ndarray] = []
    for index in range(k_max + 1):
        left = origin + index * step_d
        right = target - left
        other_index = Fraction(right - other_origin) / other_step_ratio
        if other_index.denominator != 1 or not 0 <= other_index <= other_max:
            continue
        raw = np.zeros(2, dtype=float)
        raw[free] = float(left)
        raw[other] = float(right)
        raw_rows.append(raw)
    return _keep_feasible(
        raw_rows,
        params,
        bounds,
        groups,
        ratios,
        max_nonzero=max_nonzero,
        min_dose=min_dose,
    )


def feasible_grid(
    params: list[dict[str, Any]],
    bounds: list[tuple[float, float]],
    groups: list[dict[str, Any]] | None,
    ratios: list[dict[str, Any]] | None,
    *,
    max_nonzero: int | None = None,
    min_dose: float | None = None,
) -> tuple[list[np.ndarray] | None, str | None]:
    """Physical grid when the declared domain is small enough to list.

    Level counts are multiplied first. A product above 64 does not allocate
    that rectangle. A two-factor sum whose free factor has at most 64 ticks
    is listed instead. Anything larger stays unenumerated.
    """
    total = 1
    for param in params:
        count = _level_count(param)
        if not count:
            return None, None
        total *= count
        if total > _GRID_LIMIT:
            line = _sum_line(params, bounds, groups, ratios, max_nonzero=max_nonzero, min_dose=min_dose)
            if line is None:
                return None, None
            return line, "sum_line"
    columns: list[list[float]] = []
    for param in params:
        levels = _levels(param)
        if not levels:
            return None, None
        columns.append(levels)
    raw_rows = [np.asarray(raw, dtype=float) for raw in product(*columns)]
    return (
        _keep_feasible(
            raw_rows,
            params,
            bounds,
            groups,
            ratios,
            max_nonzero=max_nonzero,
            min_dose=min_dose,
        ),
        "cartesian",
    )


def _snap_rows(raw: Any, params: list[dict[str, Any]]) -> list[np.ndarray]:
    if raw is None:
        return []
    if isinstance(raw, np.ndarray):
        encoded = np.asarray(raw, dtype=float)
    elif isinstance(raw, (list, tuple)) and len(raw) == 0:
        return []
    else:
        encoded = encode_dataset(raw, params)
    if encoded.ndim != 2 or encoded.shape[0] == 0:
        return []
    return [snap_numeric(encoded[index], params) for index in range(encoded.shape[0])]


def select_physical_batch(
    proposed: list[np.ndarray],
    measured: Any,
    pending: Any,
    planned: Any,
    params: list[dict[str, Any]],
    bounds: list[tuple[float, float]],
    groups: list[dict[str, Any]] | None,
    ratios: list[dict[str, Any]] | None,
    batch_size: int,
    rank: Callable[[np.ndarray], float] | None = None,
    *,
    fresh_setting: bool = False,
    max_nonzero: int | None = None,
    min_dose: float | None = None,
    score_pool: Callable[[list[np.ndarray], list[np.ndarray]], list[float]] | None = None,
    acquisition: str | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    """Return new physical recipes and the study's planned replicates.

    A one-shot call leaves the proposed batch unchanged. ``fresh_setting`` asks
    for an untried setting, and an omitted pending list matches an empty one.
    A pending or measured setting is not returned as a new recipe. ``planned``
    is returned separately because the study named those replicates. ``rank``
    scores one free grid point, higher meaning better. ``score_pool`` scores
    the whole remaining pool in one call, which is how a sampler is shared.
    Equal scores keep the order in which the grid was enumerated, including
    after an earlier pick has reordered the pool. Without a score, tick order
    is the fallback. ``acquisition`` is the name already chosen for the ask.
    """

    def _with_acquisition(report: dict[str, Any]) -> dict[str, Any]:
        if acquisition is not None:
            report["acquisition"] = acquisition
        return report

    proposed_rows = [np.asarray(row, dtype=float).reshape(-1) for row in proposed]
    decimals = _identity_decimals(params)
    if not fresh_setting and not pending and not planned:
        return (
            proposed_rows[:batch_size],
            [],
            _with_acquisition(
                {
                    "status": "unchanged",
                    "grid_enumerated": False,
                    "grid_source": None,
                    "collisions_removed": 0,
                    "returned_new": min(len(proposed_rows), batch_size),
                    "planned_replicates": 0,
                }
            ),
        )
    occupied = {physical_key(row, decimals=decimals) for row in _snap_rows(measured, params)}
    occupied.update(physical_key(row, decimals=decimals) for row in _snap_rows(pending, params))
    planned_rows = _snap_rows(planned, params)
    rejected = 0
    legal_planned: list[np.ndarray] = []
    for row in planned_rows:
        if physical_violations(
            row,
            bounds,
            groups,
            ratios,
            params=params,
            max_nonzero=max_nonzero,
            min_dose=min_dose,
        ):
            rejected += 1
            continue
        legal_planned.append(row)
    planned_rows = legal_planned
    planned_keys = {physical_key(row, decimals=decimals) for row in planned_rows}
    fresh: list[np.ndarray] = []
    fresh_keys: set[tuple[float, ...]] = set()
    collisions = 0
    for row in proposed_rows:
        key = physical_key(row, decimals=decimals)
        illegal = bool(
            physical_violations(
                row,
                bounds,
                groups,
                ratios,
                params=params,
                max_nonzero=max_nonzero,
                min_dose=min_dose,
            )
        )
        if illegal or key in occupied or key in planned_keys or key in fresh_keys:
            collisions += 1
            continue
        fresh.append(row)
        fresh_keys.add(key)
        if len(fresh) >= batch_size:
            break
    grid, source = feasible_grid(params, bounds, groups, ratios, max_nonzero=max_nonzero, min_dose=min_dose)
    grid_index = {physical_key(point, decimals=decimals): index for index, point in enumerate(grid or [])}

    def _by_enumerated_order(pool: list[np.ndarray], values: list[float]) -> list[np.ndarray]:
        order = sorted(
            range(len(pool)),
            key=lambda index: (
                -float(values[index]),
                grid_index[physical_key(pool[index], decimals=decimals)],
            ),
        )
        return [pool[index] for index in order]

    if grid is not None and len(fresh) < batch_size:
        taken = occupied | planned_keys | fresh_keys
        pool = [point for point in grid if physical_key(point, decimals=decimals) not in taken]
        if score_pool is not None and len(pool) > 1:
            pool = _by_enumerated_order(pool, list(score_pool(pool, list(fresh))))
        elif rank is not None and len(pool) > 1:
            pool = _by_enumerated_order(pool, [float(rank(point)) for point in pool])
        while pool and len(fresh) < batch_size:
            point = pool.pop(0)
            key = physical_key(point, decimals=decimals)
            fresh.append(point)
            fresh_keys.add(key)
            if len(fresh) >= batch_size or not pool:
                continue
            if score_pool is not None and len(pool) > 1:
                pool = _by_enumerated_order(pool, list(score_pool(pool, list(fresh))))
    free = None if grid is None else sum(1 for point in grid if physical_key(point, decimals=decimals) not in occupied)
    if grid is not None and free == 0:
        status = "exhausted"
    elif collisions and fresh:
        status = "alternative"
    elif collisions:
        status = "exhausted" if grid is not None else "unresolved"
    else:
        status = "unchanged"
    return (
        fresh,
        planned_rows,
        _with_acquisition(
            {
                "status": status,
                "grid_enumerated": grid is not None,
                "grid_source": None if grid is None else source,
                "feasible_grid": None if grid is None else len(grid),
                "occupied": len(occupied),
                "free_feasible": free,
                "collisions_removed": collisions,
                "returned_new": len(fresh),
                "planned_replicates": len(planned_rows),
                "planned_rejected": rejected,
            }
        ),
    )
