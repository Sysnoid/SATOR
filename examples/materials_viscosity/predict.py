"""Frozen viscosity rules and the three predictors.

The two shear rates and the power-law window were fixed before the
primary holdout, xanthan-then-NaCl at 0.5 M, was scored.

Every preparation was swept from about 0.01 to 1000 1/s at 21 °C.
On that shared grid the log-log slope stays near -0.5 from 1 to 100 1/s
and flattens from 100 to 1000 1/s. The low-shear points are still thinning
and, at 0.01 1/s, noisy, so neither Newtonian plateau is pinned down.
The frozen window is therefore 1 to 100 1/s, and the two reported rates
are 1 and 10 1/s inside it. A Cross or Carreau–Yasuda equation is not fit.

Each addition order is its own series. Salt molarity is the only
coordinate within a series. A prediction at an end of a series, where
both remaining neighbours lie on one side, is extrapolation.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from curves import PROTOCOL_LABEL, FlowCurve
from scipy.optimize import least_squares

from sator_os_engine.core.optimizer.gp import bounds_input, build_models
from sator_os_engine.core.optimizer.replicates import posterior_in_user_units

SHEAR_RATES = (1.0, 10.0)
WINDOW = (1.0, 100.0)
PRIMARY = "XG_NaCl_0.5"
VISCOSITY_UNIT = "Pa·s"
# Design center of each addition order, used only to center the rate law.
PROTOCOL_REFERENCE = {"salt_then_polymer": 0.4, "polymer_then_salt": 0.5}
PROTOCOL_SALT_RANGE = {"salt_then_polymer": (0.0, 0.7), "polymer_then_salt": (0.1, 0.9)}


@dataclass(frozen=True)
class Reading:
    shear_rate: float
    measured: float
    predicted: float | None

    @property
    def relative(self) -> float | None:
        if self.predicted is None or self.measured == 0.0:
            return None
        return (self.predicted - self.measured) / self.measured


@dataclass
class MethodResult:
    name: str
    readings: list[Reading]
    curve_shear: np.ndarray | None
    curve_viscosity: np.ndarray | None
    curve_relative_rms: float | None
    note: str


@dataclass
class HoldoutResult:
    curve: FlowCurve
    support: str
    methods: list[MethodResult]
    power_spread: float | None


def viscosity_at(curve: FlowCurve, shear_rate: float) -> float | None:
    """Log-log interpolation of one measured flow curve onto a shear rate."""
    shear = np.asarray(curve.shear_rate, dtype=float)
    viscosity = np.asarray(curve.viscosity, dtype=float)
    if shear_rate < float(shear.min()) or shear_rate > float(shear.max()):
        return None
    order = np.argsort(shear)
    return float(np.exp(np.interp(np.log(shear_rate), np.log(shear[order]), np.log(viscosity[order]))))


def predict_holdout(train: list[FlowCurve], holdout: FlowCurve) -> HoldoutResult:
    """Fit on the same addition order only, then reveal the held-out preparation."""
    pool = [curve for curve in train if curve.protocol == holdout.protocol]
    interpolation, support = _interpolate(pool, holdout)
    power, spread = _power_law(pool, holdout)
    gp = _gp(pool, holdout)
    measured = [viscosity_at(holdout, rate) for rate in SHEAR_RATES]
    return HoldoutResult(
        holdout,
        support,
        [
            _method("interpolation", interpolation, holdout, measured),
            _method("power_law", power, holdout, measured),
            _method("gp", gp, holdout, measured),
        ],
        spread,
    )


@dataclass
class _Call:
    at_rates: list[float | None]
    shear: np.ndarray | None
    viscosity: np.ndarray | None
    note: str


def _method(name: str, call: _Call, holdout: FlowCurve, measured: list[float | None]) -> MethodResult:
    readings = [
        Reading(rate, meas, pred)
        for rate, meas, pred in zip(SHEAR_RATES, measured, call.at_rates, strict=True)
        if meas is not None
    ]
    return MethodResult(
        name,
        readings,
        call.shear,
        call.viscosity,
        _curve_relative_rms(holdout, call.shear, call.viscosity),
        call.note,
    )


def _interpolate(pool: list[FlowCurve], holdout: FlowCurve) -> tuple[_Call, str]:
    kind, left, right, weight = _neighbours(pool, holdout.salt_mol_l)
    if left is None or right is None or weight is None:
        return _Call([None, None], None, None, "no neighbour preparations"), "unavailable"

    def at(shear_rate: float) -> float | None:
        left_viscosity = viscosity_at(left, shear_rate)
        right_viscosity = viscosity_at(right, shear_rate)
        if left_viscosity is None or right_viscosity is None:
            return None
        blended = (1.0 - weight) * np.log(left_viscosity) + weight * np.log(right_viscosity)
        return float(np.exp(blended))

    shear = np.asarray(holdout.shear_rate, dtype=float)
    viscosity = np.array([at(float(rate)) for rate in shear], dtype=float)
    keep = np.isfinite(viscosity)
    return _Call([at(rate) for rate in SHEAR_RATES], shear[keep], viscosity[keep], kind), kind


def _neighbours(
    pool: list[FlowCurve], salt: float
) -> tuple[str, FlowCurve | None, FlowCurve | None, float | None]:
    ordered = sorted(pool, key=lambda curve: curve.salt_mol_l)
    below = [curve for curve in ordered if curve.salt_mol_l < salt]
    above = [curve for curve in ordered if curve.salt_mol_l > salt]
    if below and above:
        left, right = below[-1], above[0]
        kind = "interpolation"
    elif len(ordered) >= 2:
        left, right = (ordered[0], ordered[1]) if not below else (ordered[-2], ordered[-1])
        kind = "extrapolation"
    else:
        return "unavailable", None, None, None
    span = right.salt_mol_l - left.salt_mol_l
    weight = None if span == 0.0 else (salt - left.salt_mol_l) / span
    return kind, left, right, weight


def _power_law(pool: list[FlowCurve], holdout: FlowCurve) -> tuple[_Call, float | None]:
    """η = K(c) γ^{n(c)-1}, with ln K and n linear in salt, within one addition order."""
    if len(pool) < 2:
        return _Call([None, None], None, None, "fewer than two preparations"), None
    reference = PROTOCOL_REFERENCE[holdout.protocol]
    starts = (
        np.array([np.log(0.15), 0.0, 0.45, 0.0]),
        np.array([np.log(0.20), -0.4, 0.50, -0.1]),
        np.array([np.log(0.10), 0.4, 0.40, 0.15]),
        np.array([np.log(0.18), -0.2, 0.55, 0.05]),
    )
    lower = np.array([-6.0, -4.0, 0.05, -1.5])
    upper = np.array([2.0, 4.0, 0.95, 1.5])
    fits = [
        least_squares(_power_residuals, start, args=(pool, reference), bounds=(lower, upper), method="trf")
        for start in starts
    ]
    best = min(fits, key=lambda result: result.cost)
    near = [result for result in fits if result.cost <= best.cost * 1.01 + 1e-12]
    primary = [_rate_viscosity(1.0, holdout.salt_mol_l, result.x, reference) for result in near]
    spread = None if len(primary) < 2 else float(max(primary) - min(primary))
    shear = np.geomspace(WINDOW[0], WINDOW[1], 80)
    viscosity = np.array(
        [_power_viscosity(float(rate), holdout.salt_mol_l, best.x, reference) for rate in shear]
    )
    a0, a1, b0, b1 = (float(value) for value in best.x)
    note = (
        f"ln K={a0:.3f}{a1:+.3f}(c-{reference:g}), "
        f"n={b0:.3f}{b1:+.3f}(c-{reference:g})"
    )
    predicted = [_rate_viscosity(rate, holdout.salt_mol_l, best.x, reference) for rate in SHEAR_RATES]
    return _Call(predicted, shear, viscosity, note), spread


def _power_residuals(params: np.ndarray, pool: list[FlowCurve], reference: float) -> np.ndarray:
    blocks = []
    for curve in pool:
        shear = np.asarray(curve.shear_rate, dtype=float)
        viscosity = np.asarray(curve.viscosity, dtype=float)
        inside = (shear >= WINDOW[0]) & (shear <= WINDOW[1]) & (viscosity > 0.0)
        predicted = _power_viscosity(shear[inside], curve.salt_mol_l, params, reference)
        residual = np.log(predicted) - np.log(viscosity[inside])
        blocks.append(residual / np.sqrt(len(residual)))
    return np.concatenate(blocks)


def _rate_viscosity(shear_rate: float, salt: float, params: np.ndarray, reference: float) -> float:
    return float(np.asarray(_power_viscosity(shear_rate, salt, params, reference)).reshape(-1)[0])


def _power_viscosity(shear_rate: np.ndarray | float, salt: float, params: np.ndarray, reference: float) -> np.ndarray:
    log_k = float(params[0]) + float(params[1]) * (salt - reference)
    index = float(params[2]) + float(params[3]) * (salt - reference)
    shear = np.asarray(shear_rate, dtype=float)
    return np.exp(log_k + (index - 1.0) * np.log(shear))


def _gp(pool: list[FlowCurve], holdout: FlowCurve) -> _Call:
    """SATOR exact GP on viscosity at the two frozen shear rates. Salt only."""
    features: list[list[float]] = []
    targets: list[list[float]] = []
    for curve in pool:
        values = [viscosity_at(curve, rate) for rate in SHEAR_RATES]
        if any(value is None for value in values):
            continue
        features.append([curve.salt_mol_l])
        targets.append([float(value) for value in values])
    if len(features) < 2:
        return _Call([None, None], None, None, f"{len(features)} preparations cover both shear rates")
    torch.manual_seed(0)
    train_x = torch.tensor(features, dtype=torch.double)
    train_y = torch.tensor(targets, dtype=torch.double)
    low, high = PROTOCOL_SALT_RANGE[holdout.protocol]
    bounds = bounds_input(
        [{"name": "salt_mol_l", "type": "float", "min": low, "max": high}],
        torch.double,
        torch.device("cpu"),
    )
    config = SimpleNamespace(model="gp", parameter_scaling="minmax", value_normalization="standardize")
    model = build_models(train_x, train_y, config, bounds=bounds)
    model.eval()
    query = torch.tensor([[holdout.salt_mol_l]], dtype=torch.double)
    means, variances = posterior_in_user_units(model, query, np.array([1.0, 1.0]), 2)
    sds = [float(np.sqrt(max(variance, 0.0))) for variance in variances]
    note = (
        f"n={len(features)}, posterior sd {sds[0]:.4f} and {sds[1]:.4f} {VISCOSITY_UNIT} "
        f"at {SHEAR_RATES[0]:g} and {SHEAR_RATES[1]:g} 1/s"
    )
    return _Call([float(mean) for mean in means], None, None, note)


def _curve_relative_rms(holdout: FlowCurve, shear: np.ndarray | None, viscosity: np.ndarray | None) -> float | None:
    if shear is None or viscosity is None or len(shear) < 2:
        return None
    order = np.argsort(shear)
    ordered_shear = np.asarray(shear, dtype=float)[order]
    ordered_viscosity = np.asarray(viscosity, dtype=float)[order]
    keep = np.concatenate([[True], np.diff(ordered_shear) > 0.0])
    ordered_shear = ordered_shear[keep]
    ordered_viscosity = ordered_viscosity[keep]
    query = np.asarray(holdout.shear_rate, dtype=float)
    measured = np.asarray(holdout.viscosity, dtype=float)
    inside = (query >= WINDOW[0]) & (query <= WINDOW[1]) & (query >= ordered_shear[0]) & (query <= ordered_shear[-1])
    if int(inside.sum()) < 2:
        return None
    log_predicted = np.interp(
        np.log(query[inside]),
        np.log(ordered_shear),
        np.log(np.clip(ordered_viscosity, 1e-12, None)),
    )
    predicted = np.exp(log_predicted)
    relative = (predicted - measured[inside]) / measured[inside]
    return float(np.sqrt(np.mean(relative**2)))


def protocol_label(protocol: str) -> str:
    return PROTOCOL_LABEL[protocol]
