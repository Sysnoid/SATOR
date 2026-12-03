"""Predict seven-day heat and the main peak from the first eight hours.

The window and the horizon were fixed from the development pastes, before
the primary CEM I holdout was scored. Every development main peak that is
actually inside the record falls after 8 h, and every record reaches 168 h.
Eight hours is therefore still before the peak, and 168 h is a common age
that does not depend on where a record happens to stop.

A training-family median curve is scaled to the holdout's heat at 8 h and
time-stretched to its earlier shape. The stretch uses only the first 8 h.

The exponential Q = Qinf exp(-(tau/t)^beta) is the two-parameter form in the
source paper. Beta, and a line from heat at 8 h to Qinf, are fit on the other
cements' curves through 168 h. The held-out paste supplies only its first
8 h, which sets tau. An exponential whose Qinf is free on that same window
reads the early heat as nearly the whole reaction and is not used.

The GP predicts the two decisions from measurements available at 8 h plus
Blaine fineness and the water/binder ratio, through SATOR's exact GP.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from curves import Paste
from scipy.optimize import curve_fit, least_squares

from sator_os_engine.core.optimizer.gp import bounds_input, build_models
from sator_os_engine.core.optimizer.replicates import posterior_in_user_units

WINDOW_H = 8.0
HORIZON_H = 168.0
# Every record starts by 2.5 h and runs past 237 h. The stretch stays inside that span:
# 168/1.15 is still after 2.5 h, and 168/0.85 is still before 237 h.
SHAPE_START_H = 2.5
SHAPE_END_H = 237.0
STRETCH = (0.85, 1.15)
_GRID = np.linspace(SHAPE_START_H, SHAPE_END_H, 280)
_EARLY = np.array([3.0, 4.0, 5.0, 6.0, 7.0, 8.0])


@dataclass
class MethodResult:
    name: str
    heat_j_g: float | None
    heat_error_j_g: float | None
    peak_h: float | None
    peak_late_h: float | None
    time_h: np.ndarray | None
    heat_curve: np.ndarray | None
    flow_w_g: np.ndarray | None
    note: str


@dataclass
class HoldoutResult:
    paste: Paste
    support: str
    measured_heat_j_g: float
    measured_peak_h: float | None
    methods: list[MethodResult]


@dataclass
class _Library:
    qinf: dict[str, float]
    beta: dict[str, float]


def fit_library(pastes: list[Paste]) -> _Library:
    """Full-curve coefficients. A prediction may use them only for its training pastes."""
    qinf: dict[str, float] = {}
    beta: dict[str, float] = {}
    for paste in pastes:
        fitted = _fit_exponential(paste)
        if fitted is None:
            continue
        qinf[paste.cement_id] = fitted[0]
        beta[paste.cement_id] = fitted[2]
    return _Library(qinf, beta)


def predict_holdout(train: list[Paste], holdout: Paste, library: _Library) -> HoldoutResult:
    measured_heat = holdout.at(HORIZON_H)[1]
    measured_peak = main_peak(holdout)
    shared = _shared_exponential(train, library)
    methods = [
        _median(train, holdout, measured_heat, measured_peak),
        _exponential(holdout, shared, measured_heat, measured_peak),
        _gp(train, holdout, measured_heat, measured_peak),
    ]
    return HoldoutResult(holdout, _support(train, holdout), measured_heat, measured_peak, methods)


def assert_coverage(pastes: list[Paste]) -> None:
    for paste in pastes:
        if float(paste.time_h[0]) > SHAPE_START_H or float(paste.time_h[-1]) < SHAPE_END_H:
            raise RuntimeError(f"{paste.cement_id} does not cover {SHAPE_START_H:g} to {SHAPE_END_H:g} h")


def main_peak(paste: Paste) -> float | None:
    """Time of the maximum heat flow after 2 h.

    A maximum still sitting on that boundary, with the flow falling
    afterwards, is the tail of a peak the record no longer contains.
    """
    eligible = paste.time_h >= 2.0
    if int(np.count_nonzero(eligible)) < 10:
        return None
    times = paste.time_h[eligible]
    flows = paste.flow_w_g[eligible]
    moment = float(times[int(np.argmax(flows))])
    if moment > 2.3:
        return moment
    later, _ = paste.at(min(moment + 3.0, float(paste.time_h[-1])))
    if later < float(flows[0]):
        return None
    return moment


def _median(train: list[Paste], holdout: Paste, measured_heat: float, measured_peak: float | None) -> MethodResult:
    shape = _median_shape(train)
    _, base_heat = holdout.at(WINDOW_H)
    early_time, early_heat = _early_samples(holdout)

    def residual(log_scale: np.ndarray) -> np.ndarray:
        predicted = _stretched(early_time, shape, float(np.exp(log_scale[0])), base_heat)
        return predicted - early_heat

    fitted = least_squares(residual, np.array([0.0]), bounds=([np.log(STRETCH[0])], [np.log(STRETCH[1])]))
    scale = float(np.exp(fitted.x[0]))
    heat_curve = _stretched(_GRID, shape, scale, base_heat)
    heat = float(np.interp(HORIZON_H, _GRID, heat_curve))
    peak = _peak_of(_GRID, heat_curve)
    flow = np.gradient(heat_curve, _GRID) / 3600.0
    bound = " at bound" if scale <= STRETCH[0] * 1.01 or scale >= STRETCH[1] / 1.01 else ""
    note = f"time scale {scale:.2f}{bound}, matched to heat at {WINDOW_H:g} h"
    return _method("median", heat, measured_heat, peak, measured_peak, _GRID, heat_curve, flow, note)


def _exponential(
    holdout: Paste,
    shared: tuple[float, float, float] | None,
    measured_heat: float,
    measured_peak: float | None,
) -> MethodResult:
    if shared is None:
        return _empty("exponential", "no development exponential fits")
    slope, intercept, beta = shared
    _, early_level = holdout.at(WINDOW_H)
    qinf = max(slope * early_level + intercept, early_level * 1.01)
    early_time, early_heat = _early_samples(holdout)

    def restricted(time: np.ndarray, tau: float) -> np.ndarray:
        return _exponential_heat(time, qinf, tau, beta)

    try:
        fitted, _ = curve_fit(restricted, early_time, early_heat, p0=(15.0,), bounds=([1.0], [80.0]), maxfev=80)
    except (RuntimeError, ValueError):
        return _empty("exponential", "early-window fit failed")
    tau = float(fitted[0])
    heat_curve = _exponential_heat(_GRID, qinf, tau, beta)
    heat = float(_exponential_heat(np.array([HORIZON_H]), qinf, tau, beta)[0])
    peak = _peak_of(_GRID, heat_curve)
    flow = np.gradient(heat_curve, _GRID) / 3600.0
    bound = " at bound" if tau < 1.05 or tau > 79.0 else ""
    note = f"Qinf={qinf:.0f} J/g from the development line, tau={tau:.1f} h{bound}, beta={beta:.2f}"
    return _method("exponential", heat, measured_heat, peak, measured_peak, _GRID, heat_curve, flow, note)


def _gp(train: list[Paste], holdout: Paste, measured_heat: float, measured_peak: float | None) -> MethodResult:
    heat, heat_sd, heat_n = _one_gp(train, holdout, "heat")
    peak, peak_sd, peak_n = _one_gp(train, holdout, "peak")
    heat_error = None if heat is None else heat - measured_heat
    late = None if peak is None or measured_peak is None else peak - measured_peak
    note = f"heat n={heat_n}"
    if heat_sd is not None:
        note += f", sd {heat_sd:.1f} J/g"
    note += f"; peak n={peak_n}"
    if peak_sd is not None:
        note += f", sd {peak_sd:.1f} h"
    return MethodResult("gp", heat, heat_error, peak, late, None, None, None, note)


def _one_gp(train: list[Paste], holdout: Paste, target: str) -> tuple[float | None, float | None, int]:
    features = []
    values = []
    for paste in train:
        row = _features(paste)
        if row is None:
            continue
        if target == "peak":
            moment = main_peak(paste)
            if moment is None or moment <= WINDOW_H:
                continue
            values.append(moment)
        else:
            values.append(paste.at(HORIZON_H)[1])
        features.append(row)
    query = _features(holdout)
    if query is None or len(features) < 3:
        return None, None, len(features)
    torch.manual_seed(0)
    train_x = torch.tensor(features, dtype=torch.double)
    train_y = torch.tensor(values, dtype=torch.double).reshape(-1, 1)
    bounds = bounds_input(_bound_rows(features), torch.double, torch.device("cpu"))
    config = SimpleNamespace(model="gp", parameter_scaling="minmax", value_normalization="standardize")
    model = build_models(train_x, train_y, config, bounds=bounds)
    model.eval()
    query_x = torch.tensor([query], dtype=torch.double)
    means, variances = posterior_in_user_units(model, query_x, np.array([1.0]), 1)
    return float(means[0]), float(np.sqrt(max(float(variances[0]), 0.0))), len(features)


def _features(paste: Paste) -> list[float] | None:
    try:
        flow8, heat8 = paste.at(WINDOW_H)
        _, heat4 = paste.at(WINDOW_H / 2.0)
    except RuntimeError:
        return None
    return [heat8, flow8 * 1000.0, heat4, paste.blaine_m2_kg, paste.water_binder]


def _bound_rows(features: list[list[float]]) -> list[dict[str, float | str]]:
    columns = np.asarray(features, dtype=float)
    names = ("heat8", "flow8", "heat4", "blaine", "water")
    rows = []
    for index, name in enumerate(names):
        low = float(columns[:, index].min())
        high = float(columns[:, index].max())
        if high <= low:
            high = low + 1.0
        rows.append({"name": name, "type": "float", "min": low, "max": high})
    return rows


def _shared_exponential(train: list[Paste], library: _Library) -> tuple[float, float, float] | None:
    early = []
    ultimate = []
    betas = []
    for paste in train:
        if paste.cement_id not in library.qinf:
            continue
        early.append(paste.at(WINDOW_H)[1])
        ultimate.append(library.qinf[paste.cement_id])
        betas.append(library.beta[paste.cement_id])
    if len(early) < 5:
        return None
    slope, intercept = np.polyfit(np.asarray(early), np.asarray(ultimate), 1)
    return float(slope), float(intercept), float(np.median(betas))


def _fit_exponential(paste: Paste) -> np.ndarray | None:
    start = max(float(paste.time_h[0]), 1.0)
    stop = min(float(paste.time_h[-1]), HORIZON_H)
    grid = np.logspace(np.log10(start), np.log10(stop), 50)
    target = np.interp(grid, paste.time_h, paste.heat_j_g)

    def model(time: np.ndarray, qinf: float, tau: float, beta: float) -> np.ndarray:
        return _exponential_heat(time, qinf, tau, beta)

    try:
        fitted, _ = curve_fit(
            model,
            grid,
            target,
            p0=(300.0, 15.0, 0.8),
            bounds=([80.0, 1.0, 0.2], [600.0, 80.0, 3.0]),
            maxfev=120,
        )
    except (RuntimeError, ValueError):
        return None
    return fitted


def _exponential_heat(time: np.ndarray, qinf: float, tau: float, beta: float) -> np.ndarray:
    ratio = tau / np.maximum(np.asarray(time, dtype=float), 1e-6)
    return qinf * np.exp(-(ratio**beta))


def _median_shape(train: list[Paste]) -> np.ndarray:
    columns = []
    for paste in train:
        heat = np.interp(_GRID, paste.time_h, paste.heat_j_g)
        base = paste.at(WINDOW_H)[1]
        columns.append(heat / base)
    return np.median(np.vstack(columns), axis=0)


def _stretched(time: np.ndarray, shape: np.ndarray, scale: float, base_heat: float) -> np.ndarray:
    query = np.asarray(time, dtype=float) / scale
    anchor = float(np.interp(WINDOW_H / scale, _GRID, shape))
    if anchor <= 0.0:
        anchor = 1.0
    return base_heat * np.interp(query, _GRID, shape) / anchor


def _early_samples(paste: Paste) -> tuple[np.ndarray, np.ndarray]:
    times = _EARLY[float(paste.time_h[0]) <= _EARLY]
    heat = np.array([paste.at(float(hour))[1] for hour in times])
    return times, heat


def _peak_of(time_h: np.ndarray, heat: np.ndarray) -> float:
    flow = np.gradient(heat, time_h)
    return float(time_h[int(np.argmax(flow))])


def _support(train: list[Paste], holdout: Paste) -> str:
    family = [paste for paste in train if paste.family == holdout.family]
    if len(family) < 2:
        return "extrapolation"
    level = holdout.at(WINDOW_H)[1]
    others = [paste.at(WINDOW_H)[1] for paste in family]
    if min(others) <= level <= max(others):
        return "interpolation"
    return "extrapolation"


def _method(name, heat, measured_heat, peak, measured_peak, time_h, heat_curve, flow, note) -> MethodResult:
    late = None if measured_peak is None else peak - measured_peak
    return MethodResult(name, heat, heat - measured_heat, peak, late, time_h, heat_curve, flow, note)


def _empty(name: str, note: str) -> MethodResult:
    return MethodResult(name, None, None, None, None, None, None, None, note)
