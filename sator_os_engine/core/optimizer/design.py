"""Space-filling initial designs that respect bounds, sums, ratios, and cardinality."""

from __future__ import annotations

import math
from decimal import ROUND_FLOOR, Decimal
from itertools import product
from typing import Any

import numpy as np
import torch
from torch.quasirandom import SobolEngine

from .cardinality import apply_cardinality
from .project import _FEAS_ATOL, is_feasible
from .space import candidate_by_name, snap_numeric
from .utils import resolve_seed


class DesignCapacityError(ValueError):
    """The batch was not filled. Nothing is booked.

    ``exhaustive`` is true only when every declared grid point was checked.
    A bounded search that came back short leaves ``exhaustive`` false, and
    ``available`` is then how many settings that search found, not the size
    of the legal set.
    """

    def __init__(self, requested: int, available: int, *, exhaustive: bool) -> None:
        self.requested = requested
        self.available = available
        self.exhaustive = exhaustive
        if exhaustive:
            message = f"cannot provide {requested} distinct legal runs"
        else:
            message = f"search did not find {requested} distinct legal runs"
        super().__init__(message)

    def detail(self) -> dict[str, Any]:
        """HTTP body for this shortage. A search does not report ``available``."""
        if self.exhaustive:
            return {
                "reason": f"cannot provide {self.requested} distinct legal runs",
                "requested": self.requested,
                "available": self.available,
                "exhaustive": True,
            }
        return {
            "reason": f"search did not find {self.requested} distinct legal runs",
            "requested": self.requested,
            "found": self.available,
            "exhaustive": False,
        }


def _json_safe(value: Any) -> Any:
    """Copy a validation body so it can be rendered as JSON.

    A non-finite float becomes the string ``inf``, ``-inf``, or ``nan``. An
    integer that is too large to convert stays an integer.
    """
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        if math.isnan(value):
            return "nan"
        return "inf" if value > 0 else "-inf"
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


class SumBoundError(ValueError):
    """The declared sum cannot be met from the factor bounds. Nothing was sampled."""

    def __init__(self, detail: dict[str, Any]) -> None:
        self._detail = detail
        super().__init__(str(detail.get("reason")))

    def detail(self) -> dict[str, Any]:
        """HTTP body naming the target and the attainable range."""
        body = _json_safe(self._detail)
        return body if isinstance(body, dict) else {"reason": str(self)}


class SumConstraintError(ValueError):
    """The sum group is not a well-formed constraint. Nothing was sampled."""

    def __init__(self, detail: dict[str, Any]) -> None:
        self._detail = detail
        super().__init__(str(detail.get("reason")))

    def detail(self) -> dict[str, Any]:
        """HTTP body for a malformed group. It does not name an attainable range."""
        body = _json_safe(self._detail)
        return body if isinstance(body, dict) else {"reason": str(self)}


def _bounds(params: list[dict[str, Any]]) -> list[tuple[float, float]]:
    bounds: list[tuple[float, float]] = []
    for param in params:
        if param.get("type") == "categorical":
            n_choices = max(len(param.get("choices") or []), 1)
            bounds.append((0.0, float(n_choices - 1)))
        else:
            bounds.append((float(param["min"]), float(param["max"])))
    return bounds


def _groups(sum_constraints: list[dict[str, Any]] | None, dim: int) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for item in sum_constraints or []:
        idxs = [int(i) for i in item.get("indices", []) if 0 <= int(i) < dim]
        if not idxs:
            continue
        target = item.get("target", item.get("target_sum", 1.0))
        groups.append({"indices": idxs, "target": float(1.0 if target is None else target)})
    return groups


def _reject_impossible_sums(params: list[dict[str, Any]], sum_constraints: list[dict[str, Any]] | None) -> None:
    """Refuse a target the declared bounds cannot reach.

    The tolerance is the same absolute tolerance used when a finished row is
    checked. A target on the attainable boundary stays searchable. A group
    that contains a categorical factor is not decided here.
    """
    dim = len(params)
    for item in sum_constraints or []:
        raw_indices = item.get("indices", [])
        if isinstance(raw_indices, (str, bytes)) or not isinstance(raw_indices, list):
            raise SumConstraintError({"reason": "sum group indices must be a list of integers", "indices": raw_indices})
        indices: list[int] = []
        for index in raw_indices:
            if isinstance(index, bool) or not isinstance(index, int):
                raise SumConstraintError({"reason": "sum group index is not an integer", "indices": raw_indices})
            indices.append(index)
        if any(index < 0 or index >= dim for index in indices):
            raise SumConstraintError(
                {
                    "reason": "sum group index is outside the factor list",
                    "indices": indices,
                    "factor_count": dim,
                }
            )
        if not indices:
            continue
        members = [params[index] for index in indices]
        if any(str(param.get("type", "float")) == "categorical" for param in members):
            continue
        units = [param.get("unit") for param in members]
        named = [str(unit) for unit in units if unit not in (None, "")]
        if named and (len(named) != len(units) or len(set(named)) != 1):
            raise SumConstraintError(
                {
                    "reason": "sum group mixes units",
                    "indices": indices,
                    "units": [None if unit in (None, "") else str(unit) for unit in units],
                }
            )
        low = float(sum(float(param["min"]) for param in members))
        high = float(sum(float(param["max"]) for param in members))
        if "target" in item:
            raw_target = item["target"]
        elif "target_sum" in item:
            raw_target = item["target_sum"]
        else:
            raw_target = 1.0
        if isinstance(raw_target, bool) or not isinstance(raw_target, (int, float)):
            raise SumConstraintError({"reason": "sum target is not a finite number", "target": raw_target})
        try:
            target = float(raw_target)
        except OverflowError as exc:
            raise SumConstraintError({"reason": "sum target is not a finite number", "target": raw_target}) from exc
        if not math.isfinite(target):
            raise SumConstraintError({"reason": "sum target is not a finite number", "target": _json_safe(raw_target)})
        if target > high + _FEAS_ATOL:
            bound, side = high, "maximum"
        elif target < low - _FEAS_ATOL:
            bound, side = low, "minimum"
        else:
            continue
        raise SumBoundError(
            {
                "reason": "sum target is outside the attainable range",
                "target": target,
                "minimum": low,
                "maximum": high,
                "bound": bound,
                "side": side,
                "indices": indices,
                "factors": [str(param.get("name")) for param in members],
            }
        )


def initial_design(
    params: list[dict[str, Any]],
    n: int,
    *,
    seed: int | None = None,
    sum_constraints: list[dict[str, Any]] | None = None,
    ratio_constraints: list[dict[str, Any]] | None = None,
    max_nonzero: int | None = None,
    min_dose: float | None = None,
) -> dict[str, Any]:
    """Refuse an impossible sum, then place ``n`` distinct legal settings.

    A numeric sum whose target is outside the attainable range is refused
    before any draw. A malformed group is a separate refusal. A small declared
    grid is enumerated from each factor's minimum in steps of its resolution.
    Otherwise a bounded Sobol search is used, and a short result is not
    reported as the size of the legal set.
    """
    if not params:
        raise ValueError("search_space.parameters must be a non-empty list")
    _reject_impossible_sums(params, sum_constraints)
    bounds = _bounds(params)
    groups = _groups(sum_constraints, len(params))
    resolved = resolve_seed(seed)
    enumerated = _legal_grid(params, bounds, groups, ratio_constraints, max_nonzero, min_dose)
    if enumerated is None:
        distinct = _distinct(
            _sobol_rows(
                params,
                bounds,
                groups,
                ratio_constraints,
                n,
                resolved,
                max_nonzero=max_nonzero,
                min_dose=min_dose,
            )
        )
        exhaustive = False
    else:
        distinct = enumerated
        exhaustive = True
    if len(distinct) < n:
        raise DesignCapacityError(n, len(distinct), exhaustive=exhaustive)
    order = np.random.default_rng(resolved).permutation(len(distinct))
    rows = np.stack([distinct[int(index)] for index in order[:n]], axis=0)
    return {
        "candidates": [candidate_by_name(row, params, snap=False) for row in rows],
        "X": rows.tolist(),
        "diagnostics": {"seed": resolved, "n": n},
    }


def space_filling_sheet(
    params: list[dict[str, Any]],
    produced: dict[str, Any],
    *,
    measure: str | None,
    outcome_unit: str | None,
) -> dict[str, Any]:
    """Turn a complete space-filling batch into bookable runs. An empty batch is not ready."""
    candidates = list(produced.get("candidates") or [])
    requested = int((produced.get("diagnostics") or {}).get("n") or 0)
    if len(candidates) != requested or requested < 1:
        raise DesignCapacityError(requested, len(candidates), exhaustive=False)
    measure_text = measure or "record the declared endpoint"
    sheet = []
    for position, settings in enumerate(candidates, start=1):
        sheet.append(
            {
                "run_id": f"R{position:02d}",
                "run_order": position,
                "role": "design",
                "replicate_group": "design",
                "replicate_index": 1,
                "replicate_count": 1,
                "settings": {str(name): value for name, value in settings.items()},
                "units": {str(param["name"]): str(param.get("unit") or "") for param in params},
                "coded": {},
                "measure": measure_text,
                "outcome_unit": outcome_unit,
                "outcome": None,
            }
        )
    return {
        "intent": "space_filling",
        "status": "ready",
        "candidates": candidates,
        "X": produced.get("X"),
        "run_sheet": sheet,
        "measure": measure_text,
        "outcome_unit": outcome_unit,
        "diagnostics": dict(produced.get("diagnostics") or {}),
    }


def resolution_value(value: float, param: dict[str, Any]) -> float | None:
    """Serialized grid point nearest to ``value``, measured from the factor minimum.

    Returns none when the factor has no positive resolution. The point is the
    decimal ``minimum + index * resolution`` and never passes the maximum.
    """
    step = param.get("resolution")
    if str(param.get("type", "float")) != "float" or step in (None, 0, 0.0):
        return None
    step_d = Decimal(str(step))
    if step_d <= 0:
        return None
    origin = Decimal(str(param["min"]))
    limit = Decimal(str(param["max"]))
    if limit < origin:
        return None
    k_max = int(((limit - origin) / step_d).to_integral_value(rounding=ROUND_FLOOR))
    while k_max >= 0 and origin + k_max * step_d > limit:
        k_max -= 1
    index = int(round((float(value) - float(param["min"])) / float(step)))
    index = min(max(index, 0), max(k_max, 0))
    return float(origin + index * step_d)


def _legal_grid(
    params: list[dict[str, Any]],
    bounds: list[tuple[float, float]],
    groups: list[dict[str, Any]],
    ratios: list[dict[str, Any]] | None,
    max_nonzero: int | None,
    min_dose: float | None,
) -> list[np.ndarray] | None:
    axes: list[list[tuple[int, float]]] = []
    for param in params:
        levels = _axis(param)
        if levels is None:
            return None
        axes.append(levels)
    total = 1
    for axis in axes:
        total *= len(axis)
    if total > 20000:
        return None
    legal = []
    for combo in product(*axes):
        row = np.asarray([level[1] for level in combo], dtype=float)
        if _allowed(row, params, bounds, groups, ratios, max_nonzero, min_dose):
            legal.append(row)
    return legal


def _axis(param: dict[str, Any]) -> list[tuple[int, float]] | None:
    """Grid indexes and serialized values, or none when this factor is not enumerated."""
    if str(param.get("type", "float")) in {"categorical", "int"}:
        return None
    step = param.get("resolution")
    if step in (None, 0, 0.0):
        return None
    step_d = Decimal(str(step))
    if step_d <= 0:
        return None
    origin = Decimal(str(param["min"]))
    limit = Decimal(str(param["max"]))
    if limit < origin:
        return None
    k_max = int(((limit - origin) / step_d).to_integral_value(rounding=ROUND_FLOOR))
    while k_max >= 0 and origin + k_max * step_d > limit:
        k_max -= 1
    if k_max < 1 or k_max > 400:
        return None
    return [(index, float(origin + index * step_d)) for index in range(k_max + 1)]


def _sobol_rows(
    params: list[dict[str, Any]],
    bounds: list[tuple[float, float]],
    groups: list[dict[str, Any]],
    ratios: list[dict[str, Any]] | None,
    n: int,
    seed: int,
    *,
    max_nonzero: int | None,
    min_dose: float | None,
) -> list[np.ndarray]:
    lo = np.array([bound[0] for bound in bounds], dtype=float)
    hi = np.array([bound[1] for bound in bounds], dtype=float)
    engine = SobolEngine(dimension=len(params), scramble=True, seed=seed % (2**31 - 1) or 1)
    draw = engine.draw(max(n * 64, 256), dtype=torch.double).cpu().numpy()
    kept: list[np.ndarray] = []
    for unit in draw:
        row = lo + (hi - lo) * np.asarray(unit, dtype=float)
        projected, ok = apply_cardinality(row, bounds, groups, ratios, max_nonzero=max_nonzero, min_dose=min_dose)
        if not ok:
            continue
        projected = snap_numeric(projected, params)
        if not _allowed(projected, params, bounds, groups, ratios, max_nonzero, min_dose):
            continue
        kept.append(projected)
    return kept


def _allowed(
    row: np.ndarray,
    params: list[dict[str, Any]],
    bounds: list[tuple[float, float]],
    groups: list[dict[str, Any]],
    ratios: list[dict[str, Any]] | None,
    max_nonzero: int | None,
    min_dose: float | None,
) -> bool:
    values = np.asarray(row, dtype=float).reshape(-1)
    if not is_feasible(values, bounds, groups, ratios):
        return False
    if max_nonzero is None and min_dose is None:
        return True
    supports = [list(group["indices"]) for group in groups] or [list(range(values.size))]
    for indices in supports:
        positive = [index for index in indices if values[index] > 1e-12]
        if max_nonzero is not None and len(positive) > int(max_nonzero):
            return False
        if min_dose is None:
            continue
        floor = float(min_dose)
        if any(1e-12 < values[index] < floor - 1e-6 for index in indices):
            return False
    return True


def _distinct(rows: list[np.ndarray]) -> list[np.ndarray]:
    kept: list[np.ndarray] = []
    seen: set[tuple[float, ...]] = set()
    for row in rows:
        key = tuple(round(float(value), 8) for value in np.asarray(row, dtype=float).reshape(-1))
        if key in seen:
            continue
        seen.add(key)
        kept.append(np.asarray(row, dtype=float).reshape(-1))
    return kept
