"""Cure predictions for one held-out DSC program.

The conversion target is half the development total enthalpy. It was fixed
before the 70 °C hold and the 10 K/min ramp were scored: every development
run releases at least that much heat, and the target sits clear of the
baseline-sensitive tail.

An nth-order rate is fastest at the first moment. The development isotherms
peak minutes later, so a Kamal–Sourour rate with one shared activation energy
is fit as well. Both are integrated on the nominal program: the hold
temperature, or -40 °C plus the stated heating rate. The measured sample
temperature is not the model input.

Neighbour interpolation stays inside one family. A hold uses the adjacent
temperatures; a ramp uses the adjacent heating rates. The ends of each
family are extrapolation. The GP predicts time to 50% conversion from that
same single coordinate, through SATOR's exact GP.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from traces import Run, reference_enthalpy

from sator_os_engine.core.optimizer.gp import bounds_input, build_models
from sator_os_engine.core.optimizer.replicates import posterior_in_user_units

CONVERSION = 0.5
GAS_CONSTANT = 0.008314462618  # kJ/mol/K
PRIMARY = ("Isotherm_4_SW2519_A10_ISO70_250K_mod.csv", "Dynamic_3_E1_enthalpy_10kmin.csv")
ALPHAS = np.linspace(0.05, 0.90, 18)


@dataclass
class MethodResult:
    name: str
    stop_min: float | None
    minutes_late: float | None
    heat_error_J_g: float | None
    time_min: np.ndarray | None
    temperature_c: np.ndarray | None
    heat_mW_mg: np.ndarray | None
    note: str


@dataclass
class HoldoutResult:
    run: Run
    support: str
    measured_stop_min: float | None
    measured_heat_J_g: float
    enthalpy_J_g: float
    methods: list[MethodResult]


@dataclass
class _Law:
    name: str
    params: np.ndarray
    note: str


def fit_laws(train: list[Run], enthalpy: float) -> tuple[_Law, _Law]:
    nth = _fit_nth(train, enthalpy)
    kamal = _fit_kamal(train, enthalpy)
    return nth, kamal


def predict_holdout(train: list[Run], holdout: Run, enthalpy: float, nth: _Law, kamal: _Law) -> HoldoutResult:
    measured_alpha = _alpha(holdout, enthalpy)
    measured_stop = _time_at(holdout.time_min, measured_alpha, CONVERSION)
    interpolation, support = _interpolate(train, holdout, enthalpy)
    methods = [
        interpolation,
        _from_law(nth, holdout, enthalpy, measured_stop),
        _from_law(kamal, holdout, enthalpy, measured_stop),
        _gp(train, holdout, enthalpy, measured_stop),
    ]
    return HoldoutResult(holdout, support, measured_stop, float(holdout.enthalpy_J_g[-1]), enthalpy, methods)


def development_time_errors(train: list[Run], enthalpy: float, law: _Law) -> list[float]:
    errors = []
    for run in train:
        measured = _time_at(run.time_min, _alpha(run, enthalpy), CONVERSION)
        predicted = _from_law(law, run, enthalpy, measured).stop_min
        if measured is None or predicted is None:
            continue
        errors.append(predicted - measured)
    return errors


def _alpha(run: Run, enthalpy: float) -> np.ndarray:
    return run.enthalpy_J_g / enthalpy


def _time_at(time_min: np.ndarray, alpha: np.ndarray, target: float) -> float | None:
    if len(alpha) == 0 or float(alpha[-1]) < target:
        return None
    index = int(np.argmax(alpha >= target))
    if index == 0:
        return float(time_min[0])
    span = float(alpha[index] - alpha[index - 1])
    if span <= 0.0:
        return float(time_min[index])
    fraction = (target - float(alpha[index - 1])) / span
    return float(time_min[index - 1] + fraction * (time_min[index] - time_min[index - 1]))


def _fit_nth(train: list[Run], enthalpy: float) -> _Law:
    starts = (
        np.array([18.0, 60.0, 1.5]),
        np.array([22.0, 75.0, 1.2]),
        np.array([14.0, 50.0, 2.0]),
    )
    bounds = (np.array([0.0, 30.0, 0.4]), np.array([40.0, 140.0, 3.0]))
    best = _best_fit(starts, bounds, train, enthalpy, _nth_rate)
    log_a, energy, order = (float(value) for value in best)
    return _Law("nth_order", best, f"ln A={log_a:.2f}, E={energy:.1f} kJ/mol, n={order:.2f}")


def _fit_kamal(train: list[Run], enthalpy: float) -> _Law:
    starts = (
        np.array([12.0, 16.0, 60.0, 0.8, 1.4]),
        np.array([8.0, 20.0, 70.0, 1.0, 1.6]),
        np.array([15.0, 14.0, 50.0, 0.6, 1.2]),
    )
    bounds = (np.array([0.0, 0.0, 30.0, 0.2, 0.4]), np.array([40.0, 40.0, 140.0, 2.5, 3.0]))
    best = _best_fit(starts, bounds, train, enthalpy, _kamal_rate)
    log_a1, log_a2, energy, order_m, order_n = (float(value) for value in best)
    note = f"ln A1={log_a1:.2f}, ln A2={log_a2:.2f}, E={energy:.1f} kJ/mol, m={order_m:.2f}, n={order_n:.2f}"
    return _Law("kamal", best, note)


def _best_fit(starts, bounds, train, enthalpy, rate_fn) -> np.ndarray:
    fits = [
        least_squares(
            _conversion_residuals,
            start,
            args=(train, enthalpy, rate_fn),
            bounds=bounds,
            method="trf",
            max_nfev=40,
        )
        for start in starts
    ]
    return min(fits, key=lambda result: result.cost).x


def _conversion_residuals(params, train, enthalpy, rate_fn) -> np.ndarray:
    blocks = []
    for run in train:
        measured = _alpha(run, enthalpy)
        times = []
        targets = []
        for target in ALPHAS:
            moment = _time_at(run.time_min, measured, float(target))
            if moment is None:
                continue
            times.append(moment)
            targets.append(float(target))
        if len(times) < 4:
            blocks.append(np.ones(4))
            continue
        predicted = _simulate(run, np.asarray(times), params, rate_fn)
        if predicted is None:
            blocks.append(np.ones(len(times)))
            continue
        residual = predicted - np.asarray(targets)
        blocks.append(residual / np.sqrt(len(residual)))
    return np.concatenate(blocks)


def _simulate(run: Run, time_min: np.ndarray, params: np.ndarray, rate_fn) -> np.ndarray | None:
    grid = np.asarray(time_min, dtype=float)
    if grid[0] > run.time_min[0]:
        grid = np.concatenate([[run.time_min[0]], grid])
    unique = np.concatenate([[True], np.diff(grid) > 1e-9])
    grid = grid[unique]

    def derivative(_time, state):
        conversion = float(np.clip(state[0], 0.0, 0.999))
        temperature = _nominal_kelvin(run, float(_time))
        return [rate_fn(temperature, conversion, params)]

    span = float(grid[-1] - grid[0])
    solution = solve_ivp(
        derivative,
        (float(grid[0]), float(grid[-1])),
        [0.0],
        t_eval=grid,
        method="RK45",
        rtol=1e-3,
        atol=1e-5,
        max_step=max(0.2, span / 120.0),
    )
    if not solution.success:
        return None
    predicted = np.clip(solution.y[0], 0.0, 1.0)
    if len(predicted) == len(time_min):
        return predicted
    return np.interp(time_min, solution.t, predicted)


def _nth_rate(temperature_k: float, conversion: float, params: np.ndarray) -> float:
    log_a, energy, order = params
    rate = np.exp(log_a - energy / (GAS_CONSTANT * temperature_k))
    return float(rate * (1.0 - conversion) ** order)


def _kamal_rate(temperature_k: float, conversion: float, params: np.ndarray) -> float:
    log_a1, log_a2, energy, order_m, order_n = params
    factor = np.exp(-energy / (GAS_CONSTANT * temperature_k))
    k1 = np.exp(log_a1) * factor
    k2 = np.exp(log_a2) * factor
    grown = 0.0 if conversion <= 0.0 else conversion**order_m
    return float((k1 + k2 * grown) * (1.0 - conversion) ** order_n)


def _nominal_kelvin(run: Run, time_min: float) -> float:
    if run.kind == "isotherm":
        return run.level + 273.15
    elapsed = time_min - float(run.time_min[0])
    return -40.0 + run.level * elapsed + 273.15


def _from_law(law: _Law, run: Run, enthalpy: float, measured_stop: float | None) -> MethodResult:
    grid = _report_grid(run)
    rate_fn = _nth_rate if law.name == "nth_order" else _kamal_rate
    alpha = _simulate(run, grid, law.params, rate_fn)
    if alpha is None:
        return MethodResult(law.name, None, None, None, None, None, None, "integrator failed")
    stop = _time_at(grid, alpha, CONVERSION)
    late = None if stop is None or measured_stop is None else stop - measured_stop
    heat = _heat_flow(run, grid, alpha, law.params, rate_fn, enthalpy)
    heat_error = float(_integrated_heat(grid, heat)[-1] - run.enthalpy_J_g[-1])
    temperature = np.full_like(grid, run.level) if run.kind == "isotherm" else -40.0 + run.level * (grid - grid[0])
    return MethodResult(law.name, stop, late, heat_error, grid, temperature, heat, law.note)


def _heat_flow(run, grid, alpha, params, rate_fn, enthalpy) -> np.ndarray:
    pairs = zip(grid, alpha, strict=True)
    rates = np.array(
        [rate_fn(_nominal_kelvin(run, float(time)), float(conversion), params) for time, conversion in pairs]
    )
    return enthalpy / 60.0 * rates


def _integrated_heat(time_min: np.ndarray, heat: np.ndarray) -> np.ndarray:
    step = np.diff(time_min, prepend=time_min[0])
    step[0] = 0.0
    return np.cumsum(np.clip(heat, 0.0, None) * step) * 60.0


def _report_grid(run: Run) -> np.ndarray:
    count = 300
    return np.linspace(float(run.time_min[0]), float(run.time_min[-1]), count)


def _interpolate(train: list[Run], holdout: Run, enthalpy: float) -> tuple[MethodResult, str]:
    pool = [run for run in train if run.kind == holdout.kind]
    kind, left, right, weight = _neighbours(pool, holdout.level)
    if left is None or right is None or weight is None:
        return MethodResult("interpolation", None, None, None, None, None, None, kind), kind
    grid = _report_grid(holdout)
    left_heat = _heat_on(left, holdout, grid)
    right_heat = _heat_on(right, holdout, grid)
    heat = (1.0 - weight) * left_heat + weight * right_heat
    heat = np.where(np.isfinite(heat), heat, 0.0)
    cumulative = _integrated_heat(grid, heat)
    alpha = cumulative / enthalpy
    stop = _time_at(grid, alpha, CONVERSION)
    measured = _time_at(holdout.time_min, _alpha(holdout, enthalpy), CONVERSION)
    late = None if stop is None or measured is None else stop - measured
    heat_error = float(cumulative[-1] - holdout.enthalpy_J_g[-1])
    if holdout.kind == "isotherm":
        temperature = np.full_like(grid, holdout.level)
    else:
        temperature = -40.0 + holdout.level * (grid - grid[0])
    return MethodResult("interpolation", stop, late, heat_error, grid, temperature, heat, kind), kind


def _heat_on(source: Run, holdout: Run, grid: np.ndarray) -> np.ndarray:
    if holdout.kind == "isotherm":
        return np.interp(grid, source.time_min, source.excess_mW_mg, left=np.nan, right=np.nan)
    source_nominal = -40.0 + source.level * (source.time_min - source.time_min[0])
    query = -40.0 + holdout.level * (grid - grid[0])
    order = np.argsort(source_nominal)
    return np.interp(query, source_nominal[order], source.excess_mW_mg[order], left=np.nan, right=np.nan)


def _neighbours(pool: list[Run], level: float):
    ordered = sorted(pool, key=lambda run: run.level)
    below = [run for run in ordered if run.level < level]
    above = [run for run in ordered if run.level > level]
    if below and above:
        left, right = below[-1], above[0]
        kind = "interpolation"
    elif len(ordered) >= 2:
        left, right = (ordered[0], ordered[1]) if not below else (ordered[-2], ordered[-1])
        kind = "extrapolation"
    else:
        return "unavailable", None, None, None
    span = right.level - left.level
    weight = None if span == 0.0 else (level - left.level) / span
    return kind, left, right, weight


def _gp(train: list[Run], holdout: Run, enthalpy: float, measured_stop: float | None) -> MethodResult:
    pool = [run for run in train if run.kind == holdout.kind]
    features = []
    targets = []
    for run in pool:
        moment = _time_at(run.time_min, _alpha(run, enthalpy), CONVERSION)
        if moment is None:
            continue
        features.append([run.level])
        targets.append([moment])
    if len(features) < 2:
        return MethodResult("gp", None, None, None, None, None, None, f"{len(features)} development runs reach 50%")
    torch.manual_seed(0)
    train_x = torch.tensor(features, dtype=torch.double)
    train_y = torch.tensor(targets, dtype=torch.double)
    levels = [run.level for run in pool]
    bounds = bounds_input(
        [{"name": "program", "type": "float", "min": min(levels), "max": max(levels)}],
        torch.double,
        torch.device("cpu"),
    )
    config = SimpleNamespace(model="gp", parameter_scaling="minmax", value_normalization="standardize")
    model = build_models(train_x, train_y, config, bounds=bounds)
    model.eval()
    means, variances = posterior_in_user_units(
        model, torch.tensor([[holdout.level]], dtype=torch.double), np.array([1.0]), 1
    )
    stop = float(means[0])
    late = None if measured_stop is None else stop - measured_stop
    note = f"n={len(features)}, posterior sd {float(np.sqrt(max(variances[0], 0.0))):.1f} min"
    return MethodResult("gp", stop, late, None, None, None, None, note)


def enthalpy_of(train: list[Run]) -> tuple[float, Run]:
    return reference_enthalpy(train)
