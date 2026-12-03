"""Isometric log-ratio coordinates for sum-constrained ingredient blocks."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np


def _contrast(d: int) -> np.ndarray:
    """Orthonormal Helmert contrasts, shape ``(d - 1, d)``."""
    v = np.zeros((d - 1, d), dtype=float)
    for i in range(d - 1):
        scale = np.sqrt(1.0 / ((i + 1) * (i + 2)))
        v[i, : i + 1] = scale
        v[i, i + 1] = -np.sqrt((i + 1) / (i + 2.0))
    return v


def ilr_forward(composition: np.ndarray) -> np.ndarray:
    """Map positive rows that sum to one onto ``d - 1`` ILR coordinates."""
    x = np.asarray(composition, dtype=float)
    single = x.ndim == 1
    if single:
        x = x.reshape(1, -1)
    x = np.clip(x, 1e-12, None)
    x = x / x.sum(axis=1, keepdims=True)
    clr = np.log(x) - np.log(x).mean(axis=1, keepdims=True)
    z = clr @ _contrast(x.shape[1]).T
    return z.reshape(-1) if single else z


def restore_sum_scale(composition: np.ndarray, groups: list[dict[str, Any]]) -> np.ndarray:
    """Put each ILR block back on its declared sum before projection.

    ``ilr_inverse`` always sums to one. Euclidean projection of that point onto
    a larger target adds the same offset to every ingredient and wipes out a
    sparse blend. Scaling first leaves projection to repair bounds only.
    """
    rows = np.atleast_2d(np.asarray(composition, dtype=float)).copy()
    single = np.asarray(composition, dtype=float).ndim == 1
    width = rows.shape[1]
    for group in groups:
        indices = [int(i) for i in group.get("indices", []) if 0 <= int(i) < width]
        if len(indices) < 2:
            continue
        target = float(group.get("target", group.get("target_sum", 1.0)))
        totals = rows[:, indices].sum(axis=1, keepdims=True)
        rows[:, indices] *= target / np.where(totals > 0.0, totals, 1.0)
    return rows.reshape(-1) if single else rows


def ilr_inverse(coordinates: np.ndarray) -> np.ndarray:
    """Inverse ILR. Rows sum to one."""
    z = np.asarray(coordinates, dtype=float)
    single = z.ndim == 1
    if single:
        z = z.reshape(1, -1)
    clr = z @ _contrast(z.shape[1] + 1)
    comp = np.exp(clr - clr.max(axis=1, keepdims=True))
    comp = comp / comp.sum(axis=1, keepdims=True)
    return comp.reshape(-1) if single else comp


class MixtureEncoder:
    """Replace each sum group of size ≥ 2 with its ILR coordinates."""

    def __init__(self, groups: list[dict[str, Any]], dim: int) -> None:
        self.dim = int(dim)
        self.groups = [list(group["indices"]) for group in groups if len(group.get("indices", [])) >= 2]
        if not self.groups:
            raise ValueError("mixture_transform 'ilr' needs a sum group with at least 2 ingredients")
        self._covered = {i for group in self.groups for i in group}

    def forward(self, x: np.ndarray) -> np.ndarray:
        rows = np.atleast_2d(np.asarray(x, dtype=float))
        parts: list[np.ndarray] = []
        emitted: set[int] = set()
        for j in range(self.dim):
            if j in emitted:
                continue
            group = next((g for g in self.groups if j in g), None)
            if group is None:
                parts.append(rows[:, j : j + 1])
                emitted.add(j)
            else:
                parts.append(ilr_forward(rows[:, group]))
                emitted.update(group)
        return np.hstack(parts)

    def inverse(self, z: np.ndarray) -> np.ndarray:
        rows = np.atleast_2d(np.asarray(z, dtype=float))
        out = np.zeros((rows.shape[0], self.dim), dtype=float)
        cursor = 0
        emitted: set[int] = set()
        for j in range(self.dim):
            if j in emitted:
                continue
            group = next((g for g in self.groups if j in g), None)
            if group is None:
                out[:, j] = rows[:, cursor]
                cursor += 1
                emitted.add(j)
            else:
                width = len(group) - 1
                restored = ilr_inverse(rows[:, cursor : cursor + width])
                for local, index in enumerate(group):
                    out[:, index] = restored[:, local]
                cursor += width
                emitted.update(group)
        return out

    def bounds(self, z_train: np.ndarray, margin: float = 0.2) -> np.ndarray:
        """Search box around the training coordinates, shape ``(2, k)``."""
        z = np.atleast_2d(np.asarray(z_train, dtype=float))
        lo = z.min(axis=0)
        hi = z.max(axis=0)
        span = np.maximum(hi - lo, 1e-3)
        return np.vstack([lo - margin * span, hi + margin * span])


def reserved_face_slots(fraction: float, batch: int, n_rows: int = 0) -> int:
    """Face rows owed by this batch. One interior row remains when ``batch`` > 1.

    The share is counted across the campaign. A share of 0.25 with batch size 2
    reserves a face on every other call, not on every call.
    """
    if fraction <= 0.0 or batch <= 0:
        return 0
    before = int(np.floor(float(fraction) * float(n_rows) + 1e-12))
    after = int(np.floor(float(fraction) * float(n_rows + batch) + 1e-12))
    slots = max(0, after - before)
    cap = batch - 1 if batch > 1 else batch
    return int(min(slots, cap))


def face_candidates(
    bounds: list[tuple[float, float]],
    groups: list[dict[str, Any]],
) -> np.ndarray:
    """Feasible recipes with at least one droppable ingredient on its lower bound.

    An ingredient whose lower bound is positive is never set to zero. Vertices put
    the free mass on one remaining ingredient. Each face also gets the point that
    splits the free mass evenly. The pool is the same for every optimum.
    """
    from .project import is_feasible, project_to_feasible

    dim = len(bounds)
    rows: list[np.ndarray] = []
    for group in groups:
        indices = [int(i) for i in group.get("indices", []) if 0 <= int(i) < dim]
        if len(indices) < 2:
            continue
        target = float(group.get("target", group.get("target_sum", 1.0)))
        lower = np.array([bounds[i][0] for i in indices], dtype=float)
        upper = np.array([bounds[i][1] for i in indices], dtype=float)
        droppable = [k for k in range(len(indices)) if lower[k] <= 1e-12]
        if not droppable:
            continue
        if len(droppable) > 8:
            subsets = [combo for width in (1, 2) for combo in itertools.combinations(droppable, width)]
        else:
            subsets = [
                combo for width in range(1, len(droppable) + 1) for combo in itertools.combinations(droppable, width)
            ]
        for frozen in subsets:
            frozen_set = set(frozen)
            active = [k for k in range(len(indices)) if k not in frozen_set]
            if not active:
                continue
            base = lower.copy()
            if float(base.sum()) > target + 1e-8:
                continue
            for special in active:
                row = base.copy()
                remainder = target - float(row.sum() - row[special])
                if remainder < lower[special] - 1e-8 or remainder > upper[special] + 1e-8:
                    continue
                row[special] = remainder
                rows.append(_embed_group(row, indices, dim))
            row = base.copy()
            slack = target - float(row.sum())
            room = upper - row
            free = [k for k in active if room[k] > 1e-12]
            if slack < -1e-8 or not free or float(room[free].sum()) + 1e-8 < slack:
                continue
            if np.all(room[free] + 1e-8 >= slack / len(free)):
                row[free] += slack / len(free)
            else:
                row[free] += slack * room[free] / float(room[free].sum())
            rows.append(_embed_group(row, indices, dim))
    if not rows:
        return np.zeros((0, dim), dtype=float)
    kept: list[np.ndarray] = []
    for row in rows:
        projected, ok = project_to_feasible(row, bounds, groups, None)
        if not ok or not is_feasible(projected, bounds, groups, None):
            continue
        on_a_face = False
        for group in groups:
            indices = [int(i) for i in group.get("indices", []) if 0 <= int(i) < dim]
            for index in indices:
                if bounds[index][0] <= 1e-12 and abs(float(projected[index]) - bounds[index][0]) <= 1e-4:
                    on_a_face = True
        if not on_a_face:
            continue
        if any(np.max(np.abs(projected - previous)) <= 1e-4 for previous in kept):
            continue
        kept.append(np.asarray(projected, dtype=float))
    if not kept:
        return np.zeros((0, dim), dtype=float)
    return np.vstack(kept)


def _embed_group(local: np.ndarray, indices: list[int], dim: int) -> np.ndarray:
    full = np.zeros(dim, dtype=float)
    for value, index in zip(local, indices, strict=True):
        full[index] = float(value)
    return full
