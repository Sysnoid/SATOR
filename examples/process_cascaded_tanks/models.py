"""Linear output-error baseline and a two-tank volume balance.

The authors' noise-free balance (Schoukens, Mattsson, Wigren and Noël, 2016)
is::

    dx1/dt = -k1 * sqrt(x1) + k4 * u
    dx2/dt =  k2 * sqrt(x1) - k3 * sqrt(x2)
    y = x2

Only ``y`` is measured, and it is an uncalibrated sensor voltage. The scale of
the latent level ``x1`` cannot be separated from ``k1``, ``k2`` and ``k4``.
The change of variables ``z = k2**2 * x1`` removes that free scale and leaves
three dynamic parameters::

    dz/dt  = -a * sqrt(z) + b * u
    dx2/dt =      sqrt(z) - c * sqrt(x2)
    y = x2 + offset

with ``a = k1*k2``, ``b = k2**2*k4``, ``c = k3`` and ``offset = 0`` unless an
offset candidate is selected. ``a``, ``b`` and ``c`` stay positive, so both
outlet flows point out of the tanks and the pump fills the upper tank.

When ``z`` is at a lip ``z_max`` and the pump would raise it further, that
excess is held. A fraction ``alpha`` of the excess, converted by the orifice
scaling ``1/a``, is added to the lower-tank inflow. ``alpha = 0`` loses the
excess to the reservoir. ``alpha = 1`` routes all of it into the lower tank.
A free fraction in ``(0, 1)`` is estimated only when the estimation free-run
supports it.

Candidates add structure only when the estimation free-run supports it.
``fit_volume`` never receives the test record.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

# Initial measured level is mapped into (0, X20_HI). The sensor rail is 10 V.
X20_HI = 12.0
N_SUBSTEPS = 16
FINE_SUBSTEPS = 64
RELATIVE_GAIN = 0.02
ABSOLUTE_GAIN_V = 0.01
OFFSET_LIMIT_V = 2.0

_CANDIDATE_ORDER = (
    "orifice",
    "lower_rail",
    "upper_lost",
    "upper_routed",
    "upper_routed_rail",
    "upper_alpha_rail",
)


@dataclass(frozen=True)
class _Spec:
    name: str
    upper: bool
    alpha_free: bool
    alpha_fixed: float
    offset: bool
    rail: float | None

    @property
    def n_free(self) -> int:
        """Dynamic parameters. Initial levels are estimated for every candidate."""
        return 3 + int(self.upper) + int(self.alpha_free) + int(self.offset)


@dataclass(frozen=True)
class VolumeModel:
    name: str
    a: float
    b: float
    c: float
    z0: float
    x20: float
    z_max: float | None
    rail: float | None
    alpha: float
    alpha_free: bool
    offset: float
    n_free: int
    estimation_rmse: float
    upper_saturated_fraction: float
    lower_saturated_fraction: float


@dataclass(frozen=True)
class LinearModel:
    d1: float
    d2: float
    b1: float
    b2: float
    x0: float
    x1: float
    pole_1: float
    pole_2: float
    estimation_rmse: float


@dataclass(frozen=True)
class Trajectory:
    y: np.ndarray
    upper_saturated_fraction: float
    lower_saturated_fraction: float


def fit_linear(u: np.ndarray, y: np.ndarray) -> LinearModel:
    """Stable overdamped second-order output-error model, estimated by free run.

    Real poles lie in (0.05, 0.995). Two tanks in series are overdamped, so a
    complex pair is not part of this baseline. The input has no direct term:
    the pump voltage at a sample affects later levels only.
    """
    y0 = float(y[0])
    starts = []
    for pole_1, pole_2 in ((0.80, 0.95), (0.90, 0.99), (0.60, 0.90), (0.70, 0.85)):
        for b1, b2 in ((0.05, 0.0), (0.0, 0.05)):
            starts.append(np.array([_logit(_pole_unit(pole_1)), _logit(_pole_unit(pole_2)), b1, b2, y0, 0.0]))

    def unpack(p: np.ndarray) -> tuple[float, float, float, float, float, float, float, float]:
        r1 = _pole(_sigmoid(p[0]))
        r2 = _pole(_sigmoid(p[1]))
        d1 = -(r1 + r2)
        d2 = r1 * r2
        return d1, d2, float(p[2]), float(p[3]), float(p[4]), float(p[5]), r1, r2

    def residuals(p: np.ndarray) -> np.ndarray:
        d1, d2, b1, b2, x0, x1, _, _ = unpack(p)
        return _simulate_linear(d1, d2, b1, b2, x0, x1, u) - y

    best: tuple[float, np.ndarray] | None = None
    for start in starts:
        result = least_squares(residuals, start, method="trf", ftol=1e-8, xtol=1e-8, max_nfev=60)
        error = float(np.sqrt(np.mean(result.fun**2)))
        if best is None or error < best[0]:
            best = (error, result.x.copy())
    if best is None:
        raise RuntimeError("linear baseline fit produced no start")
    d1, d2, b1, b2, x0, x1, r1, r2 = unpack(best[1])
    return LinearModel(
        d1=d1,
        d2=d2,
        b1=b1,
        b2=b2,
        x0=x0,
        x1=x1,
        pole_1=r1,
        pole_2=r2,
        estimation_rmse=best[0],
    )


def simulate_linear(model: LinearModel, u: np.ndarray, state: tuple[float, float] | None = None) -> np.ndarray:
    x0, x1 = (model.x0, model.x1) if state is None else state
    return _simulate_linear(model.d1, model.d2, model.b1, model.b2, x0, x1, u)


def initialize_linear(model: LinearModel, u: np.ndarray, y: np.ndarray, n_init: int) -> tuple[float, float]:
    """Re-estimate only the linear state on the first ``n_init`` samples."""
    u_init = u[:n_init]
    y_init = y[:n_init]

    def residuals(p: np.ndarray) -> np.ndarray:
        return simulate_linear(model, u_init, (float(p[0]), float(p[1]))) - y_init

    result = least_squares(residuals, np.array([float(y_init[0]), model.x1]), method="trf", max_nfev=40)
    return float(result.x[0]), float(result.x[1])


def fit_volume(u: np.ndarray, y: np.ndarray, ts: float) -> tuple[VolumeModel, tuple[VolumeModel, ...]]:
    """Fit every candidate on this record and freeze one. Do not pass the test record."""
    ceiling = float(np.max(y))
    n_at_ceiling = int(np.sum(np.isclose(y, ceiling)))
    if n_at_ceiling < 10:
        raise RuntimeError(f"estimation output has no hard ceiling ({n_at_ceiling} samples at the maximum)")
    rail = ceiling
    specs = (
        _Spec("orifice", upper=False, alpha_free=False, alpha_fixed=0.0, offset=False, rail=None),
        _Spec("lower_rail", upper=False, alpha_free=False, alpha_fixed=0.0, offset=False, rail=rail),
        _Spec("upper_lost", upper=True, alpha_free=False, alpha_fixed=0.0, offset=False, rail=None),
        _Spec("upper_routed", upper=True, alpha_free=False, alpha_fixed=1.0, offset=False, rail=None),
        _Spec("upper_routed_rail", upper=True, alpha_free=False, alpha_fixed=1.0, offset=False, rail=rail),
        _Spec("upper_alpha_rail", upper=True, alpha_free=True, alpha_fixed=1.0, offset=False, rail=rail),
    )
    y0 = float(y[0])
    fitted = []
    for spec in specs:
        guesses = _physics_guesses(y0)
        if spec.alpha_free:
            guesses = [(*guess[:6], 0.8, guess[7]) for guess in guesses]
        fitted.append(_fit_spec(spec, guesses, u, y, ts))
    chosen = _select(fitted)
    # One additive sensor offset on the frozen structure. It is kept only if the
    # estimation free-run clears the extra-parameter bar in ``_select``.
    offset_spec = _Spec(
        name=f"{chosen.name}_offset",
        upper=chosen.z_max is not None,
        alpha_free=chosen.alpha_free,
        alpha_fixed=chosen.alpha,
        offset=True,
        rail=chosen.rail,
    )
    offset_guesses = [
        (chosen.a, chosen.b, chosen.c, chosen.z0, chosen.x20, chosen.z_max, chosen.alpha, offset)
        for offset in (0.0, 0.5, -0.5)
    ]
    offset_fit = _fit_spec(offset_spec, offset_guesses, u, y, ts)
    fitted.append(offset_fit)
    chosen = _select(fitted)
    return chosen, tuple(fitted)


def simulate_volume(
    model: VolumeModel,
    u: np.ndarray,
    ts: float,
    state: tuple[float, float] | None = None,
    n_substeps: int = N_SUBSTEPS,
) -> Trajectory:
    """Free-run. ``state`` is ``(z, x2)`` at the first sample, before ``u[0]`` acts."""
    z0, x20 = (model.z0, model.x20) if state is None else state
    return _simulate_rk4(
        u,
        ts,
        model.a,
        model.b,
        model.c,
        z0,
        x20,
        model.z_max,
        None if model.rail is None else model.rail - model.offset,
        model.alpha if model.z_max is not None else 0.0,
        model.offset,
        n_substeps,
    )


def initialize_volume(model: VolumeModel, u: np.ndarray, y: np.ndarray, ts: float, n_init: int) -> tuple[float, float]:
    """Re-estimate only ``(z(0), x2(0))`` on the first ``n_init`` samples."""
    u_init = u[:n_init]
    y_init = y[:n_init]

    def residuals(p: np.ndarray) -> np.ndarray:
        state = (math.exp(_clip_exp(p[0])), X20_HI * _sigmoid(p[1]))
        return simulate_volume(model, u_init, ts, state).y - y_init

    start = np.array(
        [
            math.log(max(model.z0, 1e-12)),
            _logit(min(max(model.x20 / X20_HI, 1e-6), 1.0 - 1e-6)),
        ]
    )
    result = least_squares(residuals, start, method="trf", ftol=1e-8, xtol=1e-8, max_nfev=40)
    return math.exp(_clip_exp(result.x[0])), X20_HI * _sigmoid(result.x[1])


def solve_ivp_disagreement(model: VolumeModel, u: np.ndarray, ts: float) -> float:
    """Max |reported RK4 - solve_ivp| on this record, in sensor volts."""
    rk = simulate_volume(model, u, ts).y
    ivp = _simulate_solve_ivp(model, u, ts)
    return float(np.max(np.abs(rk - ivp)))


def discretization_gap(model: VolumeModel, u: np.ndarray, ts: float) -> float:
    """Max |16-substep RK4 - 64-substep RK4| on this record, in sensor volts."""
    reported = simulate_volume(model, u, ts, n_substeps=N_SUBSTEPS).y
    finer = simulate_volume(model, u, ts, n_substeps=FINE_SUBSTEPS).y
    return float(np.max(np.abs(reported - finer)))


def _fit_spec(
    spec: _Spec,
    guesses: list[tuple],
    u: np.ndarray,
    y: np.ndarray,
    ts: float,
) -> VolumeModel:
    print(f"  fitting {spec.name} ({spec.n_free} dynamic parameters, {len(guesses)} starts)", flush=True)

    def residuals(p: np.ndarray) -> np.ndarray:
        model = _unpack(p, spec)
        predicted = simulate_volume(model, u, ts).y
        if not np.all(np.isfinite(predicted)):
            return np.full(y.shape[0], 1e2)
        return predicted - y

    best_error = float("inf")
    best_p: np.ndarray | None = None
    for guess in guesses:
        start = _pack(guess, spec)
        result = least_squares(residuals, start, method="trf", ftol=1e-6, xtol=1e-6, max_nfev=50)
        error = float(np.sqrt(np.mean(np.square(result.fun))))
        if error < best_error:
            best_error = error
            best_p = result.x.copy()
    if best_p is None:
        raise RuntimeError(f"no start finished for {spec.name}")
    model = _unpack(best_p, spec)
    trajectory = simulate_volume(model, u, ts)
    error = rmse_of(trajectory.y, y)
    print(f"    estimation RMSE {error:.4f} V", flush=True)
    return replace(
        model,
        estimation_rmse=error,
        upper_saturated_fraction=trajectory.upper_saturated_fraction,
        lower_saturated_fraction=trajectory.lower_saturated_fraction,
    )


def _select(fitted: list[VolumeModel]) -> VolumeModel:
    """Adopt extra structure only when the estimation free-run improves enough.

    Same dynamic-parameter count: require an absolute drop of at least 0.01 V.
    More parameters: also require a 2% relative drop. Ties keep the earlier,
    simpler candidate in ``_CANDIDATE_ORDER`` (offset candidates are last).
    """
    rank = {name: index for index, name in enumerate(_CANDIDATE_ORDER)}
    ordered = sorted(fitted, key=lambda model: (model.n_free, rank.get(model.name, 100), model.estimation_rmse))
    chosen = ordered[0]
    for candidate in ordered[1:]:
        gain = chosen.estimation_rmse - candidate.estimation_rmse
        if candidate.n_free == chosen.n_free:
            better = gain >= ABSOLUTE_GAIN_V
        elif candidate.n_free > chosen.n_free:
            better = gain >= ABSOLUTE_GAIN_V and gain >= RELATIVE_GAIN * chosen.estimation_rmse
        else:
            better = gain >= 0.0
        if better:
            chosen = candidate
    return chosen


def _physics_guesses(y0: float) -> list[tuple]:
    """Steady-flow guesses. At balance, b/a * u ≈ c * sqrt(y) with u ≈ 2.8 V."""
    guesses = []
    level = min(max(y0, 0.5), X20_HI - 0.1)
    for c in (0.008, 0.03):
        for a in (0.03, 0.15):
            b = 0.85 * a * c
            z0 = (c * math.sqrt(level)) ** 2
            guesses.append((a, b, c, max(z0, 1e-8), level, max(4.0 * z0, 1e-6), 0.0, 0.0))
    return guesses


def _pack(guess: tuple, spec: _Spec) -> np.ndarray:
    a, b, c, z0, x20, z_max, alpha, offset = _normalize_guess(guess)
    values = [
        math.log(a),
        math.log(b),
        math.log(c),
        math.log(z0),
        _logit(min(max(x20 / X20_HI, 1e-6), 1.0 - 1e-6)),
    ]
    if spec.upper:
        values.append(math.log(z_max if z_max is not None else 1.0))
    if spec.alpha_free:
        values.append(_logit(min(max(alpha, 1e-4), 1.0 - 1e-4)))
    if spec.offset:
        values.append(math.atanh(float(np.clip(offset / OFFSET_LIMIT_V, -0.99, 0.99))))
    return np.asarray(values, dtype=float)


def _normalize_guess(guess: tuple) -> tuple:
    a, b, c, z0, x20 = guess[:5]
    z_max = guess[5] if len(guess) > 5 else None
    alpha = guess[6] if len(guess) > 6 else 0.0
    offset = guess[7] if len(guess) > 7 else 0.0
    return a, b, c, z0, x20, z_max, alpha, offset


def _unpack(p: np.ndarray, spec: _Spec) -> VolumeModel:
    cursor = 5
    z_max = math.exp(_clip_exp(p[cursor])) if spec.upper else None
    cursor += int(spec.upper)
    if spec.alpha_free:
        alpha = _sigmoid(float(p[cursor]))
        cursor += 1
    elif spec.upper:
        alpha = spec.alpha_fixed
    else:
        alpha = 0.0
    offset = OFFSET_LIMIT_V * math.tanh(float(p[cursor])) if spec.offset else 0.0
    return VolumeModel(
        name=spec.name,
        a=math.exp(_clip_exp(p[0])),
        b=math.exp(_clip_exp(p[1])),
        c=math.exp(_clip_exp(p[2])),
        z0=math.exp(_clip_exp(p[3])),
        x20=X20_HI * _sigmoid(float(p[4])),
        z_max=z_max,
        rail=spec.rail,
        alpha=alpha,
        alpha_free=spec.alpha_free,
        offset=offset,
        n_free=spec.n_free,
        estimation_rmse=float("nan"),
        upper_saturated_fraction=float("nan"),
        lower_saturated_fraction=float("nan"),
    )


def _simulate_rk4(
    u: np.ndarray,
    ts: float,
    a: float,
    b: float,
    c: float,
    z: float,
    x2: float,
    z_max: float | None,
    x2_rail: float | None,
    alpha: float,
    offset: float,
    n_substeps: int,
) -> Trajectory:
    n = u.shape[0]
    dt = ts / n_substeps
    y = np.empty(n)
    upper_hits = 0
    lower_hits = 0
    for k in range(n):
        y[k] = x2 + offset
        uk = float(u[k])
        for _ in range(n_substeps):
            if z_max is not None and z >= z_max:
                upper_hits += 1
            if x2_rail is not None and x2 >= x2_rail:
                lower_hits += 1
            z, x2 = _rk4_substep(z, x2, uk, dt, a, b, c, z_max, x2_rail, alpha)
    steps = n * n_substeps
    return Trajectory(y=y, upper_saturated_fraction=upper_hits / steps, lower_saturated_fraction=lower_hits / steps)


def _rk4_substep(
    z: float,
    x2: float,
    u: float,
    dt: float,
    a: float,
    b: float,
    c: float,
    z_max: float | None,
    x2_rail: float | None,
    alpha: float,
) -> tuple[float, float]:
    def deriv(z_state: float, x2_state: float) -> tuple[float, float]:
        sqrt_z = math.sqrt(z_state) if z_state > 0.0 else 0.0
        sqrt_x2 = math.sqrt(x2_state) if x2_state > 0.0 else 0.0
        dz = b * u - a * sqrt_z
        flow_12 = sqrt_z
        if z_max is not None and z_state >= z_max and dz > 0.0:
            flow_12 = sqrt_z + (alpha / a) * dz if a > 0.0 else sqrt_z
            dz = 0.0
        dx2 = flow_12 - c * sqrt_x2
        if x2_rail is not None and x2_state >= x2_rail and dx2 > 0.0:
            dx2 = 0.0
        return dz, dx2

    dz1, dx1 = deriv(z, x2)
    dz2, dx2 = deriv(z + 0.5 * dt * dz1, x2 + 0.5 * dt * dx1)
    dz3, dx3 = deriv(z + 0.5 * dt * dz2, x2 + 0.5 * dt * dx2)
    dz4, dx4 = deriv(z + dt * dz3, x2 + dt * dx3)
    z_next = z + dt * (dz1 + 2.0 * dz2 + 2.0 * dz3 + dz4) / 6.0
    x2_next = x2 + dt * (dx1 + 2.0 * dx2 + 2.0 * dx3 + dx4) / 6.0
    if z_next < 0.0:
        z_next = 0.0
    if x2_next < 0.0:
        x2_next = 0.0
    if z_max is not None and z_next > z_max:
        z_next = z_max
    if x2_rail is not None and x2_next > x2_rail:
        x2_next = x2_rail
    return z_next, x2_next


def _simulate_solve_ivp(model: VolumeModel, u: np.ndarray, ts: float) -> np.ndarray:
    n = u.shape[0]
    t = np.arange(n) * ts
    x2_rail = None if model.rail is None else model.rail - model.offset
    z_max = model.z_max

    def rhs(time: float, state: np.ndarray) -> list[float]:
        index = int(min(max(math.floor(time / ts + 1e-12), 0), n - 1))
        sqrt_z = math.sqrt(state[0]) if state[0] > 0.0 else 0.0
        sqrt_x2 = math.sqrt(state[1]) if state[1] > 0.0 else 0.0
        dz = model.b * float(u[index]) - model.a * sqrt_z
        flow_12 = sqrt_z
        if z_max is not None and state[0] >= z_max and dz > 0.0:
            flow_12 = sqrt_z + (model.alpha / model.a) * dz if model.a > 0.0 else sqrt_z
            dz = 0.0
        dx2 = flow_12 - model.c * sqrt_x2
        if x2_rail is not None and state[1] >= x2_rail and dx2 > 0.0:
            dx2 = 0.0
        return [dz, dx2]

    solution = solve_ivp(
        rhs,
        (float(t[0]), float(t[-1])),
        [model.z0, model.x20],
        t_eval=t,
        method="RK45",
        rtol=1e-5,
        atol=1e-7,
        max_step=ts,
    )
    if not solution.success or solution.y.shape[1] != n:
        return np.full(n, np.nan)
    return solution.y[1] + model.offset


def _simulate_linear(d1: float, d2: float, b1: float, b2: float, x0: float, x1: float, u: np.ndarray) -> np.ndarray:
    y = np.empty(u.shape[0])
    for k in range(u.shape[0]):
        y[k] = x0
        x0, x1 = -d1 * x0 + x1 + b1 * float(u[k]), -d2 * x0 + b2 * float(u[k])
    return y


def rmse_of(y_hat: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y_hat - y))))


def _pole_unit(pole: float) -> float:
    return (pole - 0.05) / 0.945


def _pole(unit: float) -> float:
    return 0.05 + 0.945 * unit


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _logit(unit: float) -> float:
    clipped = min(max(unit, 1e-6), 1.0 - 1e-6)
    return math.log(clipped / (1.0 - clipped))


def _clip_exp(value: float) -> float:
    return float(np.clip(value, -30.0, 30.0))
