"""Encode mixed search-space rows and snap optimizer output back to types."""

from __future__ import annotations

from decimal import ROUND_FLOOR, Decimal
from typing import Any

import numpy as np


def _choices(param: dict[str, Any]) -> list[Any]:
    return list(param.get("choices") or [])


def encode_value(value: Any, param: dict[str, Any]) -> float:
    ptype = param.get("type", "float")
    if ptype == "categorical":
        choices = _choices(param)
        labels = [str(c) for c in choices]
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            idx = int(value)
        else:
            try:
                idx = labels.index(str(value))
            except ValueError as exc:
                raise ValueError(f"parameter {param.get('name')!r}: {value!r} is not one of {labels}") from exc
        if idx < 0 or idx >= len(choices):
            raise ValueError(f"parameter {param.get('name')!r}: index {idx} is outside 0..{len(choices) - 1}")
        return float(idx)
    return float(value)


def encode_dataset(rows: list[Any], params: list[dict[str, Any]]) -> np.ndarray:
    encoded: list[list[float]] = []
    n = len(params)
    for r, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise ValueError(f"dataset.X[{r}] must have length {n}")
        encoded.append([encode_value(row[j], params[j]) for j in range(n)])
    return np.asarray(encoded, dtype=float)


def _resolution_frame(param: dict[str, Any]) -> tuple[Decimal, Decimal, int] | None:
    """Origin, step and last index, measured from the factor minimum.

    The last tick is the greatest ``minimum + index * resolution`` that does
    not pass the maximum. An upper bound between ticks is not itself a level.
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
    if k_max < 0:
        return None
    return origin, step_d, k_max


def resolution_tick_count(param: dict[str, Any]) -> int | None:
    """How many minimum-anchored ticks this factor has, without building them."""
    frame = _resolution_frame(param)
    if frame is None:
        return None
    return frame[2] + 1


def resolution_ticks(param: dict[str, Any]) -> list[float] | None:
    """Declared ticks ``minimum + index * resolution``, or none without a step."""
    frame = _resolution_frame(param)
    if frame is None:
        return None
    origin, step_d, k_max = frame
    return [float(origin + index * step_d) for index in range(k_max + 1)]


def snap_numeric(x: np.ndarray, params: list[dict[str, Any]]) -> np.ndarray:
    """Round ints, snap categoricals to a level, and snap floats to the declared ticks."""
    y = np.asarray(x, dtype=float).reshape(-1).copy()
    for j, param in enumerate(params):
        ptype = param.get("type", "float")
        if ptype == "int":
            lo, hi = int(param["min"]), int(param["max"])
            y[j] = float(min(max(int(np.rint(y[j])), lo), hi))
        elif ptype == "categorical":
            n = max(len(_choices(param)), 1)
            y[j] = float(min(max(int(np.rint(y[j])), 0), n - 1))
        else:
            frame = _resolution_frame(param)
            if frame is None:
                y[j] = float(np.clip(y[j], float(param["min"]), float(param["max"])))
                continue
            origin, step_d, k_max = frame
            index = int(round((float(y[j]) - float(origin)) / float(step_d)))
            index = min(max(index, 0), k_max)
            y[j] = float(origin + index * step_d)
    return y


def balance_resolved_sums(
    x: np.ndarray,
    params: list[dict[str, Any]],
    groups: list[dict[str, Any]] | None,
) -> np.ndarray:
    """Put the rounding remainder on the largest ingredient so each sum stays exact."""
    y = np.asarray(x, dtype=float).reshape(-1).copy()
    for group in groups or []:
        indices = [int(i) for i in group.get("indices", []) if 0 <= int(i) < y.shape[0]]
        if len(indices) < 2:
            continue
        if not any(params[i].get("resolution") not in (None, 0, 0.0) for i in indices):
            continue
        target = float(group.get("target", group.get("target_sum", 1.0)))
        carrier = max(indices, key=lambda i: y[i])
        others = [i for i in indices if i != carrier]
        remainder = target - float(np.sum(y[others]))
        lo, hi = float(params[carrier]["min"]), float(params[carrier]["max"])
        y[carrier] = float(min(max(remainder, lo), hi))
    return y


def candidate_by_name(x: np.ndarray, params: list[dict[str, Any]], *, snap: bool = True) -> dict[str, Any]:
    values = snap_numeric(x, params) if snap else np.asarray(x, dtype=float).reshape(-1)
    out: dict[str, Any] = {}
    for j, param in enumerate(params):
        name = str(param["name"])
        ptype = param.get("type", "float")
        if ptype == "categorical":
            choices = _choices(param)
            out[name] = choices[int(values[j])] if choices else None
        elif ptype == "int":
            out[name] = int(values[j])
        else:
            out[name] = float(values[j])
    return out


def clip_to_bounds(x: np.ndarray, params: list[dict[str, Any]]) -> tuple[np.ndarray, int]:
    """Clip float/int columns into their bounds. Returns ``(X, n_clipped_entries)``."""
    out = np.asarray(x, dtype=float).copy()
    n_clip = 0
    for j, param in enumerate(params):
        if param.get("type", "float") == "categorical":
            continue
        lo, hi = float(param["min"]), float(param["max"])
        col = out[:, j]
        outside = (col < lo) | (col > hi)
        n_clip += int(np.sum(outside))
        out[:, j] = np.clip(col, lo, hi)
    return out, n_clip
