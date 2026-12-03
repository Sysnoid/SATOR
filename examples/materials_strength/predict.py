"""Predict 28-day strength for one concrete mix.

The withheld age is 28 days. It was fixed before any mix was scored: it is
the specification age, and it is the age other breaks on this table can
bracket. A mix with a younger and an older break is interpolation. A mix
with other breaks only on one side is extrapolation. A mix broken only at
28 days has no age curve of its own.

Within-mix interpolation is linear in the logarithm of age, using the
nearest breaks of that mix. The age curve is the CEB-FIP form
f(t) = A exp(s (1 - sqrt(28/t))). One s is shared by the other mixes; this
mix supplies only its breaks at ages other than 28 days, which set A.
The GP predicts 28-day strength from the seven ingredient quantities,
through SATOR's exact GP. It is refit on eight identity folds: the mixes
are ordered by their ingredients and every eighth mix is hidden together,
so a scored mix is absent from the fit that predicts it. The GP does not
see that mix's other ages.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from records import INGREDIENTS, Mix

from sator_os_engine.core.optimizer.gp import bounds_input, build_models
from sator_os_engine.core.optimizer.replicates import posterior_in_user_units

TARGET_AGE = 28
FOLD_COUNT = 8
_S_BOUNDS = (0.05, 0.80)


@dataclass
class MethodResult:
    name: str
    strength_mpa: float | None
    error_mpa: float | None
    note: str
    ages: np.ndarray | None = None
    curve: np.ndarray | None = None


@dataclass
class HoldoutResult:
    mix: Mix
    support: str
    measured_mpa: float
    replicate_span_mpa: float
    methods: list[MethodResult]


def primary_mix(mixes: list[Mix]) -> Mix:
    """Lower central mix among those whose other ages bracket 28 days."""
    eligible = [mix for mix in mixes if support_of(mix) == "interpolation"]
    if len(eligible) < 2:
        raise RuntimeError("primary holdout needs mixes with ages on both sides of 28 days")
    ordered = sorted(eligible, key=lambda mix: mix.ingredients)
    return ordered[(len(ordered) - 1) // 2]


def support_of(mix: Mix) -> str:
    others = [age for age in mix.ages() if age != TARGET_AGE]
    if TARGET_AGE not in mix.ages():
        return "no 28-day break"
    if not others:
        return "no other age"
    younger = any(age < TARGET_AGE for age in others)
    older = any(age > TARGET_AGE for age in others)
    if younger and older:
        return "interpolation"
    return "extrapolation"


def shape_without(mixes: list[Mix]) -> dict[int, float]:
    """Shared s for each mix held out. Mixes with one age share the full-table s."""
    grid = np.linspace(_S_BOUNDS[0], _S_BOUNDS[1], 751)
    costs: dict[int, np.ndarray] = {}
    for mix in mixes:
        samples = _samples(mix, include_target=True)
        if len(samples) < 2:
            continue
        ages = np.array([age for age, _ in samples], dtype=float)
        strengths = np.array([strength for _, strength in samples], dtype=float)
        costs[id(mix)] = _mix_costs(ages, strengths, grid)
    if len(costs) < 5:
        raise RuntimeError("the age curve needs at least five mixes with two ages")
    total = np.sum(np.vstack(list(costs.values())), axis=0)
    shapes = {}
    for mix in mixes:
        column = costs.get(id(mix))
        remaining = total if column is None else total - column
        shapes[id(mix)] = float(grid[int(np.argmin(remaining))])
    return shapes


def predict_holdout(
    train: list[Mix],
    holdout: Mix,
    shape: float | None = None,
    gp_result: MethodResult | None = None,
) -> HoldoutResult:
    measured = holdout.mean_at(TARGET_AGE)
    if measured is None:
        raise RuntimeError("the holdout has no 28-day strength")
    if shape is None:
        shape = _shared_shape(train)
    if gp_result is None:
        gp_result = _gp(train, holdout, measured)
    methods = [
        _interpolation(holdout, measured),
        _age_curve(holdout, shape, measured),
        gp_result,
    ]
    return HoldoutResult(holdout, support_of(holdout), measured, holdout.span_at(TARGET_AGE), methods)


def gp_folds(mixes: list[Mix]) -> dict[int, MethodResult]:
    """One exact GP per identity fold. The returned map is keyed by id(mix)."""
    scored = [mix for mix in mixes if mix.mean_at(TARGET_AGE) is not None]
    ordered = sorted(scored, key=lambda mix: mix.ingredients)
    found: dict[int, MethodResult] = {}
    for offset in range(FOLD_COUNT):
        fold = ordered[offset::FOLD_COUNT]
        hidden = {id(mix) for mix in fold}
        train = [mix for mix in scored if id(mix) not in hidden]
        model, count = _fit_gp(train)
        for holdout in fold:
            measured = holdout.mean_at(TARGET_AGE)
            if measured is None or model is None:
                found[id(holdout)] = MethodResult("gp", None, None, "fewer than five development mixes")
                continue
            found[id(holdout)] = _gp_query(model, count, holdout, measured)
    return found


def _interpolation(holdout: Mix, measured: float) -> MethodResult:
    others = [(age, holdout.mean_at(age)) for age in holdout.ages() if age != TARGET_AGE]
    others = [(age, strength) for age, strength in others if strength is not None]
    if len(others) < 2:
        return MethodResult("interpolation", None, None, "fewer than two other ages")
    younger = [item for item in others if item[0] < TARGET_AGE]
    older = [item for item in others if item[0] > TARGET_AGE]
    if younger and older:
        left = max(younger, key=lambda item: item[0])
        right = min(older, key=lambda item: item[0])
        kind = "between the neighbouring ages"
    else:
        side = younger or older
        nearest = sorted(side, key=lambda item: abs(np.log(item[0]) - np.log(TARGET_AGE)))[:2]
        left, right = sorted(nearest, key=lambda item: item[0])
        kind = "beyond the measured ages"
    predicted = _log_age_line(left, right)
    ages = np.array([left[0], TARGET_AGE, right[0]], dtype=float)
    curve = np.array([left[1], predicted, right[1]], dtype=float)
    note = f"{kind}: {left[0]} and {right[0]} days"
    return MethodResult("interpolation", predicted, predicted - measured, note, ages, curve)


def _age_curve(holdout: Mix, shape: float | None, measured: float) -> MethodResult:
    if shape is None:
        return MethodResult("age_curve", None, None, "no development mix has two ages")
    samples = [(age, holdout.mean_at(age)) for age in holdout.ages() if age != TARGET_AGE]
    samples = [(age, strength) for age, strength in samples if strength is not None]
    if not samples:
        return MethodResult("age_curve", None, None, "no other age on this mix")
    ages = np.array([age for age, _ in samples], dtype=float)
    strengths = np.array([strength for _, strength in samples], dtype=float)
    level = _scale(ages, strengths, shape)
    bound = " at bound" if shape <= _S_BOUNDS[0] * 1.01 or shape >= _S_BOUNDS[1] / 1.01 else ""
    note = f"s={shape:.3f}{bound}, A={level:.1f} MPa from {len(samples)} other ages"
    ages, curve = curve_points(level, shape)
    return MethodResult("age_curve", level, level - measured, note, ages, curve)


def _gp(train: list[Mix], holdout: Mix, measured: float) -> MethodResult:
    library = [mix for mix in train if mix.mean_at(TARGET_AGE) is not None]
    model, count = _fit_gp(library)
    if model is None:
        return MethodResult("gp", None, None, "fewer than five development mixes")
    return _gp_query(model, count, holdout, measured)


def _fit_gp(library: list[Mix]):
    if len(library) < 5:
        return None, len(library)
    features = [list(mix.ingredients) for mix in library]
    values = [mix.mean_at(TARGET_AGE) for mix in library]
    torch.manual_seed(0)
    train_x = torch.tensor(features, dtype=torch.double)
    train_y = torch.tensor(values, dtype=torch.double).reshape(-1, 1)
    bounds = bounds_input(_bound_rows(features), torch.double, torch.device("cpu"))
    config = SimpleNamespace(model="gp", parameter_scaling="minmax", value_normalization="standardize")
    model = build_models(train_x, train_y, config, bounds=bounds)
    model.eval()
    return model, len(library)


def _gp_query(model, count: int, holdout: Mix, measured: float) -> MethodResult:
    query = torch.tensor([list(holdout.ingredients)], dtype=torch.double)
    means, variances = posterior_in_user_units(model, query, np.array([1.0]), 1)
    predicted = float(means[0])
    deviation = float(np.sqrt(max(float(variances[0]), 0.0)))
    note = f"n={count}, posterior sd {deviation:.1f} MPa, {FOLD_COUNT} identity folds"
    return MethodResult("gp", predicted, predicted - measured, note)


def _samples(mix: Mix, include_target: bool) -> list[tuple[int, float]]:
    ages = mix.ages() if include_target else [age for age in mix.ages() if age != TARGET_AGE]
    samples = [(age, mix.mean_at(age)) for age in ages]
    return [(age, strength) for age, strength in samples if strength is not None]


def _mix_costs(ages: np.ndarray, strengths: np.ndarray, grid: np.ndarray) -> np.ndarray:
    gain = np.exp(grid[:, None] * (1.0 - np.sqrt(TARGET_AGE / ages)))
    level = (gain @ strengths) / np.sum(gain * gain, axis=1)
    residual = level[:, None] * gain - strengths
    return np.mean(residual * residual, axis=1)


def _shared_shape(train: list[Mix]) -> float | None:
    grid = np.linspace(_S_BOUNDS[0], _S_BOUNDS[1], 751)
    columns = []
    for mix in train:
        samples = _samples(mix, include_target=True)
        if len(samples) < 2:
            continue
        ages = np.array([age for age, _ in samples], dtype=float)
        strengths = np.array([strength for _, strength in samples], dtype=float)
        columns.append(_mix_costs(ages, strengths, grid))
    if len(columns) < 5:
        return None
    total = np.sum(np.vstack(columns), axis=0)
    return float(grid[int(np.argmin(total))])


def _scale(ages: np.ndarray, strengths: np.ndarray, shape: float) -> float:
    gain = _gain(ages, shape)
    return float(np.dot(gain, strengths) / np.dot(gain, gain))


def _gain(ages: np.ndarray, shape: float) -> np.ndarray:
    return np.exp(shape * (1.0 - np.sqrt(TARGET_AGE / ages)))


def _log_age_line(left: tuple[int, float], right: tuple[int, float]) -> float:
    span = np.log(right[0]) - np.log(left[0])
    weight = (np.log(TARGET_AGE) - np.log(left[0])) / span
    return float(left[1] + weight * (right[1] - left[1]))


def _bound_rows(features: list[list[float]]) -> list[dict[str, float | str]]:
    columns = np.asarray(features, dtype=float)
    rows = []
    for index, name in enumerate(INGREDIENTS):
        low = float(columns[:, index].min())
        high = float(columns[:, index].max())
        if high <= low:
            high = low + 1.0
        rows.append({"name": name, "type": "float", "min": low, "max": high})
    return rows


def curve_points(level: float, shape: float) -> tuple[np.ndarray, np.ndarray]:
    ages = np.geomspace(1.0, 365.0, 80)
    return ages, level * _gain(ages, shape)
