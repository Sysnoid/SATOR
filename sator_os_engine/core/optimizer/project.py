"""Euclidean projection onto bounds, sum groups, and ratio inequalities."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from .space import _resolution_frame
from .utils import ratio_min_denominator

_FEAS_ATOL = 1e-6


def _ratio_constraints(ratio_constraints: list[dict[str, Any]] | None, dim: int) -> list[LinearConstraint]:
    cons: list[LinearConstraint] = []
    for rc in ratio_constraints or []:
        try:
            i = int(rc.get("i", -1))
            j = int(rc.get("j", -1))
        except (TypeError, ValueError):
            continue
        if i < 0 or j < 0 or i == j or i >= dim or j >= dim:
            continue
        if rc.get("max_ratio") is not None:
            a = np.zeros((1, dim))
            a[0, i] = 1.0
            a[0, j] = -float(rc["max_ratio"])
            cons.append(LinearConstraint(a, -np.inf, 0.0))
        if rc.get("min_ratio") is not None:
            a = np.zeros((1, dim))
            a[0, i] = -1.0
            a[0, j] = float(rc["min_ratio"])
            cons.append(LinearConstraint(a, -np.inf, 0.0))
    return cons


def _sum_constraints(sum_groups: list[dict[str, Any]] | None, dim: int) -> list[LinearConstraint]:
    cons: list[LinearConstraint] = []
    for group in sum_groups or []:
        idxs = [int(i) for i in group.get("indices", []) if 0 <= int(i) < dim]
        if not idxs:
            continue
        target = float(group.get("target", group.get("target_sum", 1.0)))
        a = np.zeros((1, dim))
        for i in idxs:
            a[0, i] = 1.0
        cons.append(LinearConstraint(a, target, target))
    return cons


def is_feasible(
    x: np.ndarray,
    bounds: list[tuple[float, float]],
    sum_groups: list[dict[str, Any]] | None = None,
    ratio_constraints: list[dict[str, Any]] | None = None,
    atol: float = _FEAS_ATOL,
) -> bool:
    v = np.asarray(x, dtype=float).reshape(-1)
    lb = np.array([b[0] for b in bounds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)
    if v.shape[0] != lb.shape[0]:
        return False
    if np.any(v < lb - atol) or np.any(v > ub + atol):
        return False
    for group in sum_groups or []:
        idxs = [int(i) for i in group.get("indices", []) if 0 <= int(i) < v.shape[0]]
        if not idxs:
            continue
        target = float(group.get("target", group.get("target_sum", 1.0)))
        if abs(float(np.sum(v[idxs])) - target) > atol:
            return False
    for rc in ratio_constraints or []:
        try:
            i = int(rc.get("i", -1))
            j = int(rc.get("j", -1))
        except (TypeError, ValueError):
            continue
        if i < 0 or j < 0 or i == j or i >= v.shape[0] or j >= v.shape[0]:
            continue
        denom = max(float(v[j]), 1e-12)
        ratio = float(v[i]) / denom
        floor = ratio_min_denominator(rc)
        if floor is not None and float(v[j]) + atol < floor:
            return False
        if rc.get("min_ratio") is not None and ratio < float(rc["min_ratio"]) - atol:
            return False
        if rc.get("max_ratio") is not None and ratio > float(rc["max_ratio"]) + atol:
            return False
    return True


def feasibility_violations(
    x: np.ndarray,
    bounds: list[tuple[float, float]],
    sum_groups: list[dict[str, Any]] | None = None,
    ratio_constraints: list[dict[str, Any]] | None = None,
    atol: float = _FEAS_ATOL,
) -> list[str]:
    """Names of the bounds, sums and ratios a recipe breaks. Empty means feasible."""
    v = np.asarray(x, dtype=float).reshape(-1)
    messages: list[str] = []
    if v.shape[0] != len(bounds):
        return [f"width {v.shape[0]} does not match {len(bounds)} parameters"]
    for index, (lo, hi) in enumerate(bounds):
        if v[index] < float(lo) - atol:
            messages.append(f"bounds[{index}] {v[index]:.6g} is below {lo}")
        elif v[index] > float(hi) + atol:
            messages.append(f"bounds[{index}] {v[index]:.6g} is above {hi}")
    for group in sum_groups or []:
        idxs = [int(i) for i in group.get("indices", []) if 0 <= int(i) < v.shape[0]]
        if not idxs:
            continue
        target = float(group.get("target", group.get("target_sum", 1.0)))
        total = float(np.sum(v[idxs]))
        if abs(total - target) > atol:
            messages.append(f"sum {idxs} is {total:.6g}, target {target}")
    for rc in ratio_constraints or []:
        try:
            i = int(rc.get("i", -1))
            j = int(rc.get("j", -1))
        except (TypeError, ValueError):
            continue
        if i < 0 or j < 0 or i == j or i >= v.shape[0] or j >= v.shape[0]:
            continue
        floor = ratio_min_denominator(rc)
        if floor is not None and float(v[j]) + atol < floor:
            messages.append(f"ratio denominator x[{j}] is {v[j]:.6g}, minimum {floor}")
            continue
        denom = max(float(v[j]), 1e-12)
        ratio = float(v[i]) / denom
        if rc.get("min_ratio") is not None and ratio < float(rc["min_ratio"]) - atol:
            messages.append(f"ratio x[{i}]/x[{j}] is {ratio:.6g}, minimum {rc['min_ratio']}")
        if rc.get("max_ratio") is not None and ratio > float(rc["max_ratio"]) + atol:
            messages.append(f"ratio x[{i}]/x[{j}] is {ratio:.6g}, maximum {rc['max_ratio']}")
    return messages


def _on_declared_tick(value: float, param: dict[str, Any], atol: float) -> bool:
    frame = _resolution_frame(param)
    if frame is None:
        return True
    origin, step, k_max = frame
    if step == 0:
        return True
    nearest = int(round((float(value) - float(origin)) / float(step)))
    nearest = min(max(nearest, 0), k_max)
    return abs(float(value) - float(origin + nearest * step)) <= atol


def ingredient_supports(params: list[dict[str, Any]], groups: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if groups:
        return groups
    indices = [
        i for i, param in enumerate(params) if param.get("type", "float") == "float" and float(param.get("min", 0)) <= 0
    ]
    return [{"indices": indices}] if indices else []


def physical_violations(
    x: np.ndarray,
    bounds: list[tuple[float, float]],
    sum_groups: list[dict[str, Any]] | None = None,
    ratio_constraints: list[dict[str, Any]] | None = None,
    *,
    params: list[dict[str, Any]] | None = None,
    max_nonzero: int | None = None,
    min_dose: float | None = None,
    supports: list[dict[str, Any]] | None = None,
    atol: float = _FEAS_ATOL,
) -> list[str]:
    """Bounds, ticks, sums, ratios, active count, and minimum dose.

    A coordinate at zero is inactive. A positive amount below the minimum dose
    is not a legal inactive ingredient. An at-most-K rule allows zero active
    coordinates. An off-tick value is named only when the factor declares a step.
    """
    values = np.asarray(x, dtype=float).reshape(-1)
    messages = feasibility_violations(values, bounds, sum_groups, ratio_constraints, atol=atol)
    if params is not None:
        for index, param in enumerate(params[: values.shape[0]]):
            if str(param.get("type", "float")) != "float":
                continue
            if not _on_declared_tick(float(values[index]), param, atol):
                messages.append(f"x[{index}] {values[index]:.6g} is off the declared ticks")
    if max_nonzero is None and not (min_dose is not None and float(min_dose) > 0):
        return messages
    groups = supports if supports is not None else ingredient_supports(params or [], sum_groups)
    index_sets = [list(group.get("indices", [])) for group in groups] or [list(range(values.shape[0]))]
    dose = None if min_dose is None else float(min_dose)
    for indices in index_sets:
        usable = [index for index in indices if 0 <= int(index) < values.shape[0]]
        active = [index for index in usable if float(values[index]) > atol]
        if max_nonzero is not None and len(active) > int(max_nonzero):
            messages.append(f"active count {len(active)} exceeds {int(max_nonzero)} on {usable}")
        if dose is None:
            continue
        for index in usable:
            amount = float(values[index])
            if atol < amount < dose - atol:
                messages.append(f"x[{index}] {amount:.6g} is below the minimum dose {dose}")
    return messages


def project_to_feasible(
    x_hat: np.ndarray,
    bounds: list[tuple[float, float]],
    sum_groups: list[dict[str, Any]] | None = None,
    ratio_constraints: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, bool]:
    """Closest point in the feasible polytope to ``x_hat`` (squared Euclidean)."""
    target = np.asarray(x_hat, dtype=float).reshape(-1)
    lb = np.array([lo for lo, _ in bounds], dtype=float)
    ub = np.array([hi for _, hi in bounds], dtype=float)
    for rc in ratio_constraints or []:
        floor = ratio_min_denominator(rc)
        if floor is None:
            continue
        try:
            j = int(rc.get("j", -1))
        except (TypeError, ValueError):
            continue
        if 0 <= j < lb.shape[0]:
            lb[j] = max(float(lb[j]), floor)
    dim = int(target.shape[0])
    cons = _sum_constraints(sum_groups, dim) + _ratio_constraints(ratio_constraints, dim)

    def objective(x: np.ndarray) -> float:
        d = np.asarray(x, dtype=float) - target
        return 0.5 * float(np.dot(d, d))

    x0 = np.clip(target, lb, ub)
    for group in sum_groups or []:
        idxs = [int(i) for i in group.get("indices", []) if 0 <= int(i) < dim]
        if not idxs:
            continue
        want = float(group.get("target", group.get("target_sum", 1.0)))
        total = float(np.sum(x0[idxs]))
        if total > 0.0:
            x0[idxs] = x0[idxs] * (want / total)
    x0 = np.clip(x0, lb, ub)

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=list(zip(lb.tolist(), ub.tolist(), strict=True)),
        constraints=cons,
        options={"ftol": 1e-12, "maxiter": 250, "disp": False},
    )
    x = np.clip(np.asarray(result.x, dtype=float), lb, ub)
    ok = is_feasible(x, bounds, sum_groups, ratio_constraints)
    if not ok:
        # The repair can leave a sum slightly off after the bound clip. Try once more
        # from that point so a feasible polytope is not reported as infeasible.
        result2 = minimize(
            objective,
            x,
            method="SLSQP",
            bounds=list(zip(lb.tolist(), ub.tolist(), strict=True)),
            constraints=cons,
            options={"ftol": 1e-14, "maxiter": 250, "disp": False},
        )
        x = np.clip(np.asarray(result2.x, dtype=float), lb, ub)
        ok = is_feasible(x, bounds, sum_groups, ratio_constraints)
    return x, bool(ok)
