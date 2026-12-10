"""Space-filling initial designs that respect bounds, sums, ratios, and cardinality."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch.quasirandom import SobolEngine

from .cardinality import apply_cardinality
from .project import _FEAS_ATOL
from .space import candidate_by_name, snap_numeric
from .utils import resolve_seed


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
    """Refuse an impossible sum, then draw a Sobol design and project every row.

    A numeric sum whose target is outside the attainable range is refused
    before any draw. A malformed group is a separate refusal.
    """
    if not params:
        raise ValueError("search_space.parameters must be a non-empty list")
    _reject_impossible_sums(params, sum_constraints)
    bounds = _bounds(params)
    groups = _groups(sum_constraints, len(params))
    resolved = resolve_seed(seed)
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    engine = SobolEngine(dimension=len(params), scramble=True, seed=resolved % (2**31 - 1) or 1)
    draw = engine.draw(max(n * 8, 32), dtype=torch.double).cpu().numpy()
    kept: list[np.ndarray] = []
    seen: list[np.ndarray] = []
    span = np.maximum(hi - lo, 1e-12)
    for unit in draw:
        row = lo + (hi - lo) * np.asarray(unit, dtype=float)
        projected, ok = apply_cardinality(
            row, bounds, groups, ratio_constraints, max_nonzero=max_nonzero, min_dose=min_dose
        )
        if not ok:
            continue
        projected = snap_numeric(projected, params)
        projected, ok = apply_cardinality(
            projected, bounds, groups, ratio_constraints, max_nonzero=max_nonzero, min_dose=min_dose
        )
        if not ok:
            continue
        norm = (projected - lo) / span
        if any(float(np.linalg.norm(norm - prev)) < 1e-6 for prev in seen):
            continue
        kept.append(projected)
        seen.append(norm)
        if len(kept) >= n:
            break
    if len(kept) < n:
        raise ValueError(f"could only place {len(kept)} of {n} feasible design points")
    rows = np.stack(kept[:n], axis=0)
    return {
        "candidates": [candidate_by_name(row, params) for row in rows],
        "X": rows.tolist(),
        "diagnostics": {"seed": resolved, "n": n},
    }
