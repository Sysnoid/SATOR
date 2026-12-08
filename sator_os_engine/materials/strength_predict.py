"""Predict 28-day strength, either as a day-seven forecast or a retrospective reconstruction.

The scored age is 28 days. It was fixed before any mix was scored: it is the
specification age. A forecast origin of 7 days was fixed the same way. On the
query mix a forecast may use the seven ingredient quantities and specimen
results at or before day 7. Day 28 and any later break are used only when the
prediction is scored. Development mixes are finished experiments, so their
full age sets, including day 28, may set a shared parameter.

The retrospective reconstruction answers a different question: a missing
historical break. It may use a later measurement from the same mix. Log-age
interpolation uses the nearest breaks on either side of day 28. The
retrospective age curve is the CEB-FIP form f(t) = A exp(s (1 - sqrt(28/t))).
One s is shared by the other mixes. A is set from this mix's breaks other
than day 28, including breaks after day 28.

The day-7 age curve uses the same shared s, but A is set only from this mix's
breaks at or before day 7. The ratio baseline is the median of f(28)/f(7) on
development mixes that have both ages, multiplied by this mix's 7-day strength.
It is eligible only when this mix has a 7-day break. The GP is the recipe-only
baseline. It sees ingredients and not ages, and it is refit on eight identity
folds so a scored mix is absent from the fit that predicts it.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from sator_os_engine.core.optimizer.gp import bounds_input, build_models
from sator_os_engine.core.optimizer.replicates import posterior_in_user_units
from sator_os_engine.materials import strength_records as _records

INGREDIENTS = _records.INGREDIENTS
Mix = _records.Mix

TARGET_AGE = 28
FORECAST_ORIGIN = 7
FOLD_COUNT = 8
_S_BOUNDS = (0.05, 0.80)
_RATIO_SUPPORT = 5


@dataclass
class MethodResult:
    name: str
    strength_mpa: float | None
    error_mpa: float | None
    note: str
    ages: np.ndarray | None = None
    curve: np.ndarray | None = None
    uncertainty_mpa: float | None = None


@dataclass
class HoldoutResult:
    mix: Mix
    purpose: str
    support: str
    measured_mpa: float | None
    replicate_span_mpa: float
    methods: list[MethodResult]


def primary_mix(mixes: list[Mix]) -> Mix:
    """Lower central mix among those whose other ages bracket 28 days."""
    eligible = [mix for mix in mixes if support_of(mix) == "interpolation"]
    if len(eligible) < 2:
        raise RuntimeError("primary holdout needs mixes with ages on both sides of 28 days")
    ordered = sorted(eligible, key=lambda mix: mix.ingredients)
    return ordered[(len(ordered) - 1) // 2]


def forecast_example(mixes: list[Mix]) -> Mix:
    """Lower central mix broken at exactly 3, 7, 28 and 90 days."""
    eligible = [mix for mix in mixes if mix.ages() == (3, 7, 28, 90)]
    if not eligible:
        raise RuntimeError("forecast example needs a mix broken at 3, 7, 28 and 90 days")
    ordered = sorted(eligible, key=lambda mix: mix.ingredients)
    return ordered[(len(eligible) - 1) // 2]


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


def forecast_group(mix: Mix) -> str:
    """What the day-7 forecast can see on this mix, ignoring the 28-day result."""
    if mix.mean_at(FORECAST_ORIGIN) is not None:
        return "day-7 break"
    if any(age <= FORECAST_ORIGIN for age in mix.ages()):
        return "early break"
    return "no early break"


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


def ratio_without(mixes: list[Mix]) -> dict[int, float | None]:
    """Median f(28)/f(7) on the other development mixes that have both ages."""
    paired = []
    for mix in mixes:
        early = mix.mean_at(FORECAST_ORIGIN)
        later = mix.mean_at(TARGET_AGE)
        if early is None or later is None or early <= 0.0:
            continue
        paired.append((id(mix), later / early))
    found: dict[int, float | None] = {}
    for mix in mixes:
        pool = [value for identity, value in paired if identity != id(mix)]
        found[id(mix)] = None if len(pool) < _RATIO_SUPPORT else _median_value(pool)
    return found


def predict_holdout(
    train: list[Mix],
    holdout: Mix,
    shape: float | None = None,
    gp_result: MethodResult | None = None,
) -> HoldoutResult:
    measured = holdout.mean_at(TARGET_AGE)
    if shape is None:
        shape = _shared_shape(train)
    if gp_result is None:
        gp_result = _gp(train, holdout, measured)
    methods = [
        _interpolation(holdout, measured),
        _age_curve(holdout, shape, measured),
        gp_result,
    ]
    return HoldoutResult(
        holdout,
        "retrospective",
        support_of(holdout),
        measured,
        holdout.span_at(TARGET_AGE),
        methods,
    )


def forecast_holdout(
    train: list[Mix],
    holdout: Mix,
    shape: float | None = None,
    ratio: float | None = None,
    gp_result: MethodResult | None = None,
) -> HoldoutResult:
    """Day-7 forecast. The holdout's day-28 and later breaks are used only as the score."""
    measured = holdout.mean_at(TARGET_AGE)
    if shape is None:
        shape = _shared_shape(train)
    if ratio is None:
        ratio = ratio_without([*train, holdout])[id(holdout)]
    if gp_result is None:
        gp_result = _gp(train, holdout, measured)
    methods = [
        _ratio_method(holdout, ratio, measured),
        _forecast_curve(holdout, shape, measured),
        gp_result,
    ]
    return HoldoutResult(
        holdout,
        "day-7 forecast",
        forecast_group(holdout),
        measured,
        holdout.span_at(TARGET_AGE),
        methods,
    )


def fit_recipe_gp(mixes: list[Mix]):
    """Fit the recipe GP on these mixes. Callers pass development mixes only."""
    library = [mix for mix in mixes if mix.mean_at(TARGET_AGE) is not None]
    return _fit_gp(library)


def recipe_posterior(model, count: int, holdout: Mix) -> MethodResult:
    """Posterior mean and unrounded standard deviation. The holdout label is not used."""
    if model is None:
        return MethodResult("gp", None, None, "fewer than five development mixes")
    return _gp_query(model, count, holdout, None)


def development_shape(mixes: list[Mix]) -> float | None:
    """Shared age-curve shape from this set, including its day-28 means."""
    return _shared_shape(mixes)


def development_ratio(mixes: list[Mix]) -> float | None:
    """Median f(28)/f(7) on this set. A query's own breaks are not included."""
    pool = []
    for mix in mixes:
        early = mix.mean_at(FORECAST_ORIGIN)
        later = mix.mean_at(TARGET_AGE)
        if early is None or later is None or early <= 0.0:
            continue
        pool.append(later / early)
    if len(pool) < _RATIO_SUPPORT:
        return None
    return _median_value(pool)


def day7_baseline(mix: Mix, shape: float | None, ratio: float | None) -> MethodResult:
    """Ratio when the query has a day-7 break, otherwise the day-7 age curve."""
    ratio_result = _ratio_method(mix, ratio, None)
    if ratio_result.strength_mpa is not None:
        return ratio_result
    return _forecast_curve(mix, shape, None)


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


def _interpolation(holdout: Mix, measured: float | None) -> MethodResult:
    others = [(age, holdout.mean_at(age)) for age in holdout.ages() if age != TARGET_AGE]
    others = [(age, strength) for age, strength in others if strength is not None]
    if len(others) < 2:
        return MethodResult("interpolation", None, None, "retrospective, fewer than two other ages")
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
    note = f"retrospective, {kind}: {left[0]} and {right[0]} days"
    return MethodResult("interpolation", predicted, _residual(predicted, measured), note, ages, curve)


def _age_curve(holdout: Mix, shape: float | None, measured: float | None) -> MethodResult:
    if shape is None:
        return MethodResult("age_curve", None, None, "retrospective, no development mix has two ages")
    samples = [(age, holdout.mean_at(age)) for age in holdout.ages() if age != TARGET_AGE]
    samples = [(age, strength) for age, strength in samples if strength is not None]
    if not samples:
        return MethodResult("age_curve", None, None, "retrospective, no other age on this mix")
    ages = np.array([age for age, _ in samples], dtype=float)
    strengths = np.array([strength for _, strength in samples], dtype=float)
    level = _scale(ages, strengths, shape)
    bound = " at bound" if shape <= _S_BOUNDS[0] * 1.01 or shape >= _S_BOUNDS[1] / 1.01 else ""
    note = f"retrospective, s={shape:.3f}{bound}, A={level:.1f} MPa from {len(samples)} other ages"
    ages, curve = curve_points(level, shape)
    return MethodResult("age_curve", level, _residual(level, measured), note, ages, curve)


def _forecast_curve(holdout: Mix, shape: float | None, measured: float | None) -> MethodResult:
    if shape is None:
        return MethodResult("age_curve", None, None, "day-7 forecast, no development mix has two ages")
    samples = [(age, holdout.mean_at(age)) for age in holdout.ages() if age <= FORECAST_ORIGIN]
    samples = [(age, strength) for age, strength in samples if strength is not None]
    if not samples:
        return MethodResult("age_curve", None, None, "day-7 forecast, no break at or before day 7")
    ages = np.array([age for age, _ in samples], dtype=float)
    strengths = np.array([strength for _, strength in samples], dtype=float)
    level = _scale(ages, strengths, shape)
    bound = " at bound" if shape <= _S_BOUNDS[0] * 1.01 or shape >= _S_BOUNDS[1] / 1.01 else ""
    listed = ", ".join(str(age) for age, _ in samples)
    note = f"day-7 forecast, s={shape:.3f}{bound}, A={level:.1f} MPa from breaks at {listed} days"
    ages, curve = curve_points(level, shape)
    return MethodResult("age_curve", level, _residual(level, measured), note, ages, curve)


def _ratio_method(holdout: Mix, ratio: float | None, measured: float | None) -> MethodResult:
    early = holdout.mean_at(FORECAST_ORIGIN)
    if early is None:
        return MethodResult("ratio", None, None, "day-7 forecast, this mix has no 7-day break")
    if ratio is None:
        return MethodResult("ratio", None, None, "day-7 forecast, fewer than five development mixes have both ages")
    predicted = ratio * early
    note = f"day-7 forecast, median f(28)/f(7)={ratio:.3f} on development mixes, times the 7-day strength"
    return MethodResult("ratio", predicted, _residual(predicted, measured), note)


def _gp(train: list[Mix], holdout: Mix, measured: float | None) -> MethodResult:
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


def _gp_query(model, count: int, holdout: Mix, measured: float | None) -> MethodResult:
    query = torch.tensor([list(holdout.ingredients)], dtype=torch.double)
    means, variances = posterior_in_user_units(model, query, np.array([1.0]), 1)
    predicted = float(means[0])
    deviation = float(np.sqrt(max(float(variances[0]), 0.0)))
    note = f"recipe only, n={count}, posterior sd {deviation:.1f} MPa, {FOLD_COUNT} identity folds"
    return MethodResult("gp", predicted, _residual(predicted, measured), note, uncertainty_mpa=deviation)


def _residual(predicted: float | None, measured: float | None) -> float | None:
    if predicted is None or measured is None:
        return None
    return predicted - measured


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


def _median_value(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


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
