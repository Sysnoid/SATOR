"""Frozen stop-time rules and the three predictors.

The threshold and the crossing rule were fixed from the eight development
curves (everything except 60 °C / 4 mm) before that curve was scored.

Moisture in ``Drying Kinetics`` is dry basis, g water / g dry solid. Every
curve starts at 4.714285714, which is 0.825 / 0.175, the dry-basis form of
the paper's 82.5% initial wet-basis moisture. Equation 1 of the paper is a
wet-basis update; the sheet stores the dry-basis result. The paper states a
stop at 12 ± 1% and calls that figure dry basis. No recorded curve reaches
0.12 g/g. The terminal development samples lie between 0.132 and 0.147 g/g
(11.7–12.8% wet basis). The frozen threshold is therefore the top of that
stated band, 13% wet basis, converted onto the sheet scale:

    0.13 / 0.87 = 0.149425287 g water / g dry solid.

Every development curve crosses it, and the crossing falls in the last
10-minute interval of that curve. Runs that do not reach it stay
``threshold unreached``; the threshold is not raised to absorb them.
Weight was recorded every 10 minutes, so a prediction inside the two
samples that bracket the crossing is neither early nor late at the
resolution of the measurement.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from scipy.optimize import least_squares
from workbook import Curve

from sator_os_engine.core.optimizer.gp import bounds_input, build_models
from sator_os_engine.core.optimizer.replicates import posterior_in_user_units

# 13% wet basis, expressed as dry-basis moisture. See the module note.
WET_BASIS_STOP = 0.13
THRESHOLD = WET_BASIS_STOP / (1.0 - WET_BASIS_STOP)
MOISTURE_UNIT = "g water / g dry solid"
PRIMARY = (60.0, 4.0)


@dataclass(frozen=True)
class Passage:
    t_above_min: float
    t_below_min: float
    moisture_above: float
    moisture_below: float
    t_star_min: float


@dataclass(frozen=True)
class Score:
    status: str
    minutes_outside: float | None
    signed_minutes: float | None


@dataclass
class MethodResult:
    name: str
    stop_min: float | None
    curve_time_min: np.ndarray | None
    curve_moisture: np.ndarray | None
    rmse: float | None
    note: str
    score: Score


@dataclass
class HoldoutResult:
    temperature_c: float
    thickness_mm: float
    column: str
    header: str
    support: str
    passage: Passage | None
    methods: list[MethodResult]
    newton_stop_spread_min: float | None


def first_passage(time_min: list[float] | np.ndarray, moisture: list[float] | np.ndarray) -> Passage | None:
    """First time the series falls to the frozen threshold, or None if it never does.

    The crossing time is the linear join of the last sample still above the
    threshold and the first sample at or below it.
    """
    time = np.asarray(time_min, dtype=float)
    values = np.asarray(moisture, dtype=float)
    hits = np.flatnonzero(values <= THRESHOLD)
    if len(hits) == 0 or int(hits[0]) == 0:
        return None
    index = int(hits[0])
    moisture_above = float(values[index - 1])
    moisture_below = float(values[index])
    t_above = float(time[index - 1])
    t_below = float(time[index])
    span = moisture_above - moisture_below
    fraction = 0.0 if span <= 0.0 else (moisture_above - THRESHOLD) / span
    t_star = t_above + (t_below - t_above) * fraction
    return Passage(t_above, t_below, moisture_above, moisture_below, float(t_star))


def score_stop(passage: Passage | None, stop_min: float | None) -> Score:
    """Minutes early or late relative to the bracketing interval.

    ``within`` means the call lands between the two measured samples, so the
    10-minute record cannot resolve it. A numeric stop when the curve never
    arrives, or no stop when it does, is a miss. Positive signed minutes mean
    the call is later than the interpolated crossing.
    """
    if passage is None and stop_min is None:
        return Score("unreached", None, None)
    if passage is None or stop_min is None:
        return Score("miss", None, None)
    signed = float(stop_min) - passage.t_star_min
    if stop_min < passage.t_above_min:
        return Score("early", passage.t_above_min - float(stop_min), signed)
    if stop_min > passage.t_below_min:
        return Score("late", float(stop_min) - passage.t_below_min, signed)
    return Score("within", 0.0, signed)


def predict_holdout(train: list[Curve], holdout: Curve) -> HoldoutResult:
    """Fit on ``train`` only, then reveal ``holdout`` for scoring."""
    initial = float(np.mean([curve.moisture[0] for curve in train]))
    interpolation, support = _interpolate(train, holdout.temperature_c, holdout.thickness_mm, initial)
    newton, spread = _newton(train, holdout.temperature_c, holdout.thickness_mm, initial)
    gp = _gp_stop(train, holdout.temperature_c, holdout.thickness_mm)
    passage = first_passage(holdout.time_min, holdout.moisture)
    methods = [
        _with_curve_score("interpolation", interpolation, holdout, passage),
        _with_curve_score("newton", newton, holdout, passage),
        MethodResult(
            "gp",
            gp[0],
            None,
            None,
            None,
            gp[1],
            score_stop(passage, gp[0]),
        ),
    ]
    return HoldoutResult(
        holdout.temperature_c,
        holdout.thickness_mm,
        holdout.column,
        holdout.header,
        support,
        passage,
        methods,
        spread,
    )


def _with_curve_score(name: str, prediction: _CurveCall, holdout: Curve, passage: Passage | None) -> MethodResult:
    rmse = _curve_rmse(holdout, prediction.time_min, prediction.moisture)
    return MethodResult(
        name,
        prediction.stop_min,
        prediction.time_min,
        prediction.moisture,
        rmse,
        prediction.note,
        score_stop(passage, prediction.stop_min),
    )


@dataclass
class _CurveCall:
    stop_min: float | None
    time_min: np.ndarray | None
    moisture: np.ndarray | None
    note: str


def _passage_time(curve: Curve, moisture: float) -> float | None:
    if moisture > curve.moisture[0]:
        return None
    passage = first_passage(curve.time_min, curve.moisture) if moisture == THRESHOLD else None
    if moisture == THRESHOLD:
        return None if passage is None else passage.t_star_min
    values = np.asarray(curve.moisture, dtype=float)
    time = np.asarray(curve.time_min, dtype=float)
    hits = np.flatnonzero(values <= moisture)
    if len(hits) == 0:
        return None
    index = int(hits[0])
    if index == 0:
        return float(time[0])
    above = float(values[index - 1])
    below = float(values[index])
    if above == below:
        return float(time[index])
    fraction = (above - moisture) / (above - below)
    return float(time[index - 1] + fraction * (time[index] - time[index - 1]))


def _interpolate(
    train: list[Curve], temperature: float, thickness: float, initial: float
) -> tuple[_CurveCall, str]:
    """Linear blend of the orthogonal neighbour curves.

    A direction that still has a neighbour on both sides is interpolation.
    A direction with neighbours on only one side is extrapolation. When one
    direction still interpolates, that direction is used alone and the case
    is marked ``edge``. Corners, where both directions extrapolate, are marked
    ``extrapolation`` and use the average of the two extrapolated curves.
    """
    along_temperature = _direction(train, "thickness_mm", thickness, "temperature_c", temperature)
    along_thickness = _direction(train, "temperature_c", temperature, "thickness_mm", thickness)
    directions = [item for item in (along_temperature, along_thickness) if item is not None]
    if not directions:
        return _CurveCall(None, None, None, "no neighbour curves"), "unavailable"
    interior = [item for item in directions if item[0] == "interpolation"]
    if len(interior) == len(directions) and len(directions) == 2:
        support = "interpolation"
        used = directions
    elif interior:
        support = "edge"
        used = interior
    else:
        support = "extrapolation"
        used = directions
    stop_estimates = [time_at(THRESHOLD) for _, time_at in used]
    stop = None if any(estimate is None for estimate in stop_estimates) else float(np.mean(stop_estimates))
    low = THRESHOLD
    for candidate in np.linspace(THRESHOLD, 0.0, 40):
        estimates = [time_at(float(candidate)) for _, time_at in used]
        if any(estimate is None for estimate in estimates):
            break
        low = float(candidate)
    times: list[float] = []
    kept: list[float] = []
    for moisture in np.linspace(initial, low, 181):
        estimates = [time_at(float(moisture)) for _, time_at in used]
        if any(estimate is None for estimate in estimates):
            continue
        times.append(float(np.mean(estimates)))
        kept.append(float(moisture))
    if not kept:
        return _CurveCall(stop, None, None, support), support
    return _CurveCall(stop, np.asarray(times), np.asarray(kept), support), support


def _direction(
    train: list[Curve],
    shared_name: str,
    shared_value: float,
    varied_name: str,
    query: float,
) -> tuple[str, object] | None:
    pool = [curve for curve in train if getattr(curve, shared_name) == shared_value]
    values = sorted({float(getattr(curve, varied_name)) for curve in pool})
    below = [value for value in values if value < query]
    above = [value for value in values if value > query]
    if below and above:
        kind = "interpolation"
        left, right = below[-1], above[0]
    elif len(values) >= 2:
        kind = "extrapolation"
        left, right = (values[0], values[1]) if not below else (values[-2], values[-1])
    else:
        return None
    left_curve = next(curve for curve in pool if getattr(curve, varied_name) == left)
    right_curve = next(curve for curve in pool if getattr(curve, varied_name) == right)
    weight = (query - left) / (right - left)

    def time_at(moisture: float) -> float | None:
        left_time = _passage_time(left_curve, moisture)
        right_time = _passage_time(right_curve, moisture)
        if left_time is None or right_time is None:
            return None
        return (1.0 - weight) * left_time + weight * right_time

    return kind, time_at


def _newton(
    train: list[Curve], temperature: float, thickness: float, initial: float
) -> tuple[_CurveCall, float | None]:
    """Newton's law with one rate shared across the development runs.

    M(t) = Me + (M0 - Me) exp(-k t),
    ln k = b0 + bT (T - 60)/10 + bL (L - 4)/2.
    Each development curve is weighted equally. Me stays below the threshold
    so the fitted law can still reach the stop target.
    """
    starts = (
        np.array([-3.4, 0.4, -0.5, 0.02]),
        np.array([-3.0, 0.2, -0.3, 0.08]),
        np.array([-4.0, 0.8, -0.8, 0.0]),
        np.array([-2.6, 0.1, -0.2, 0.05]),
    )
    lower = np.array([-8.0, -3.0, -3.0, 0.0])
    upper = np.array([0.0, 3.0, 3.0, 0.12])
    fits = [
        least_squares(_newton_residuals, start, args=(train,), bounds=(lower, upper), method="trf") for start in starts
    ]
    best = min(fits, key=lambda result: result.cost)
    near = [result for result in fits if result.cost <= best.cost * 1.01 + 1e-12]
    stops = [_newton_stop(temperature, thickness, initial, result.x) for result in near]
    finite = [stop for stop in stops if stop is not None]
    spread = None if len(finite) < 2 else float(max(finite) - min(finite))
    stop = _newton_stop(temperature, thickness, initial, best.x)
    train_horizon = 1.5 * max(curve.time_min[-1] for curve in train)
    horizon = max(train_horizon, stop * 1.05 if stop is not None else 0.0)
    if horizon <= 0.0:
        return _CurveCall(None, None, None, "threshold unreached"), spread
    time = np.linspace(0.0, horizon, 200)
    moisture = _newton_moisture(time, temperature, thickness, initial, best.x)
    b0, b_t, b_l, me = (float(value) for value in best.x)
    note = f"b0={b0:.3f}, bT={b_t:.3f}, bL={b_l:.3f}, Me={me:.4f} {MOISTURE_UNIT}"
    return _CurveCall(stop, time, moisture, note), spread


def _newton_residuals(params: np.ndarray, train: list[Curve]) -> np.ndarray:
    blocks = []
    for curve in train:
        predicted = _newton_moisture(
            np.asarray(curve.time_min, dtype=float),
            curve.temperature_c,
            curve.thickness_mm,
            float(curve.moisture[0]),
            params,
        )
        residual = predicted - np.asarray(curve.moisture, dtype=float)
        blocks.append(residual / np.sqrt(len(residual)))
    return np.concatenate(blocks)


def _newton_moisture(
    time_min: np.ndarray, temperature: float, thickness: float, initial: float, params: np.ndarray
) -> np.ndarray:
    rate = _newton_rate(temperature, thickness, params)
    equilibrium = float(params[3])
    return equilibrium + (initial - equilibrium) * np.exp(-rate * np.asarray(time_min, dtype=float))


def _newton_rate(temperature: float, thickness: float, params: np.ndarray) -> float:
    b0, b_t, b_l, _equilibrium = params
    return float(np.exp(b0 + b_t * (temperature - 60.0) / 10.0 + b_l * (thickness - 4.0) / 2.0))


def _newton_stop(temperature: float, thickness: float, initial: float, params: np.ndarray) -> float | None:
    equilibrium = float(params[3])
    if not initial > THRESHOLD > equilibrium:
        return None
    ratio = (THRESHOLD - equilibrium) / (initial - equilibrium)
    if ratio <= 0.0 or ratio >= 1.0:
        return None
    rate = _newton_rate(temperature, thickness, params)
    if rate <= 0.0:
        return None
    return float(-np.log(ratio) / rate)


def _gp_stop(train: list[Curve], temperature: float, thickness: float) -> tuple[float | None, str]:
    """SATOR exact GP on development stop times. Temperature and thickness only."""
    features: list[list[float]] = []
    targets: list[list[float]] = []
    for curve in train:
        passage = first_passage(curve.time_min, curve.moisture)
        if passage is None:
            continue
        features.append([curve.temperature_c, curve.thickness_mm])
        targets.append([passage.t_star_min])
    if len(features) < 2:
        return None, f"{len(features)} development curves reached the threshold"
    torch.manual_seed(0)
    train_x = torch.tensor(features, dtype=torch.double)
    train_y = torch.tensor(targets, dtype=torch.double)
    bounds = bounds_input(
        [
            {"name": "temperature_C", "type": "float", "min": 50.0, "max": 70.0},
            {"name": "thickness_mm", "type": "float", "min": 2.0, "max": 6.0},
        ],
        torch.double,
        torch.device("cpu"),
    )
    config = SimpleNamespace(model="gp", parameter_scaling="minmax", value_normalization="standardize")
    model = build_models(train_x, train_y, config, bounds=bounds)
    model.eval()
    query = torch.tensor([[temperature, thickness]], dtype=torch.double)
    means, variances = posterior_in_user_units(model, query, np.array([1.0]), 1)
    stop = float(means[0])
    sd = float(np.sqrt(max(variances[0], 0.0)))
    return stop, f"n={len(features)}, posterior sd {sd:.1f} min"


def _curve_rmse(holdout: Curve, time_min: np.ndarray | None, moisture: np.ndarray | None) -> float | None:
    if time_min is None or moisture is None or len(time_min) < 2:
        return None
    order = np.argsort(time_min)
    ordered_time = np.asarray(time_min, dtype=float)[order]
    ordered_moisture = np.asarray(moisture, dtype=float)[order]
    keep = np.concatenate([[True], np.diff(ordered_time) > 1e-9])
    ordered_time = ordered_time[keep]
    ordered_moisture = ordered_moisture[keep]
    if len(ordered_time) < 2:
        return None
    query = np.asarray(holdout.time_min, dtype=float)
    relevant = np.asarray(holdout.moisture, dtype=float) >= THRESHOLD
    inside = relevant & (query >= ordered_time[0]) & (query <= ordered_time[-1])
    if int(inside.sum()) < 2:
        return None
    predicted = np.interp(query[inside], ordered_time, ordered_moisture)
    residual = predicted - np.asarray(holdout.moisture, dtype=float)[inside]
    return float(np.sqrt(np.mean(residual**2)))
