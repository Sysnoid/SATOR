"""Smallest parameter shift that pushes the constant pump through the level limit.

The shift is applied to one dynamic parameter at a time, in the direction that
raises the simulated lower tank. The estimation free-run is then repeated with
that parameter, after re-estimating only the initial state on the estimation
record. The indifference bar is the same one used when the balance was frozen:
an estimation RMSE increase of 0.01 V and 2% relative.

From the repository root, after the replay has written ``artifacts/volume_model.json``::

    python -m examples.process_cascaded_tanks.limit_sensitivity
"""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from examples.process_cascaded_tanks.data import load_records
from examples.process_cascaded_tanks.metrics import rmse
from examples.process_cascaded_tanks.models import (
    ABSOLUTE_GAIN_V,
    RELATIVE_GAIN,
    VolumeModel,
    initialize_volume,
    simulate_volume,
)
from examples.process_cascaded_tanks.schedule import HORIZON_SAMPLES, LEVEL_LIMIT_V, _load_model

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"

# Decreasing a or c, or increasing b, raises the steady level of a constant pump.
_DIRECTIONS = (("a", -1), ("b", 1), ("c", -1))


def main() -> None:
    model, frozen = _load_model()
    records = load_records()
    voltage = float(frozen["pump_voltage_mean_V"])
    ts = float(frozen["ts_s"])
    nominal_peak = _schedule_peak(model, ts, voltage)
    nominal_rmse = _estimation_rmse(model, records.u_est, records.y_est, ts, None)
    rows = [
        _trace_parameter(model, name, sign, ts, voltage, records.u_est, records.y_est, nominal_rmse)
        for name, sign in _DIRECTIONS
    ]
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    _write(rows, nominal_rmse, nominal_peak)
    _plot(rows, nominal_rmse)
    print(_text(rows, nominal_rmse, nominal_peak, voltage))


def _trace_parameter(
    model: VolumeModel,
    name: str,
    sign: int,
    ts: float,
    voltage: float,
    u_est: np.ndarray,
    y_est: np.ndarray,
    nominal_rmse: float,
) -> dict:
    factor = _crossing_factor(model, name, sign, ts, voltage)
    shifted = _scaled(model, name, factor)
    frozen_rmse = _estimation_rmse(shifted, u_est, y_est, ts, None)
    state = initialize_volume(shifted, u_est, y_est, ts, int(u_est.shape[0]))
    refit_rmse = _estimation_rmse(shifted, u_est, y_est, ts, state)
    rise = refit_rmse - nominal_rmse
    outside = rise >= ABSOLUTE_GAIN_V and rise >= RELATIVE_GAIN * nominal_rmse
    return {
        "parameter": name,
        "factor": factor,
        "percent": (factor - 1.0) * 100.0,
        "peak_V": _schedule_peak(shifted, ts, voltage),
        "frozen_ic_rmse_V": frozen_rmse,
        "refit_ic_rmse_V": refit_rmse,
        "rise_V": rise,
        "outside_indifference": outside,
        "curve": _curve(model, name, factor, ts, voltage, u_est, y_est),
    }


def _crossing_factor(model: VolumeModel, name: str, sign: int, ts: float, voltage: float) -> float:
    """Factor closest to 1 at which the constant-pump peak reaches the level limit."""
    if _schedule_peak(model, ts, voltage) >= LEVEL_LIMIT_V:
        raise RuntimeError("the nominal constant pump already crosses the level limit")
    span = 0.15
    over = 1.0 + sign * span
    while _peak_factor(model, name, over, ts, voltage) < LEVEL_LIMIT_V:
        span *= 1.4
        over = 1.0 + sign * span
        if span > 3.0:
            raise RuntimeError(f"{name} did not push the constant pump through {LEVEL_LIMIT_V:.0f} V")
    safe = 1.0
    for _ in range(30):
        mid = 0.5 * (safe + over)
        if _peak_factor(model, name, mid, ts, voltage) >= LEVEL_LIMIT_V:
            over = mid
        else:
            safe = mid
    return over


def _curve(
    model: VolumeModel,
    name: str,
    factor: float,
    ts: float,
    voltage: float,
    u_est: np.ndarray,
    y_est: np.ndarray,
) -> list[tuple[float, float, float]]:
    samples = np.linspace(1.0, factor, 13)
    points = []
    for value in samples:
        shifted = _scaled(model, name, float(value))
        points.append(
            (
                float(value),
                _schedule_peak(shifted, ts, voltage),
                _estimation_rmse(shifted, u_est, y_est, ts, None),
            )
        )
    return points


def _scaled(model: VolumeModel, name: str, factor: float) -> VolumeModel:
    current = float(getattr(model, name))
    return replace(model, **{name: current * factor})


def _peak_factor(model: VolumeModel, name: str, factor: float, ts: float, voltage: float) -> float:
    return _schedule_peak(_scaled(model, name, factor), ts, voltage)


def _schedule_peak(model: VolumeModel, ts: float, voltage: float) -> float:
    pump = np.full(HORIZON_SAMPLES, voltage)
    return float(np.max(simulate_volume(model, pump, ts).y))


def _estimation_rmse(
    model: VolumeModel,
    u_est: np.ndarray,
    y_est: np.ndarray,
    ts: float,
    state: tuple[float, float] | None,
) -> float:
    return rmse(y_est, simulate_volume(model, u_est, ts, state).y)


def _write(rows: list[dict], nominal_rmse: float, nominal_peak: float) -> None:
    path = ARTIFACTS / "limit_sensitivity.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "parameter",
                "factor",
                "percent_change",
                "schedule_peak_V",
                "estimation_rmse_frozen_ic_V",
                "estimation_rmse_refit_ic_V",
                "rmse_rise_V",
                "outside_indifference",
                "nominal_estimation_rmse_V",
                "nominal_schedule_peak_V",
                "level_limit_V",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["parameter"],
                    f"{row['factor']:.6f}",
                    f"{row['percent']:.3f}",
                    f"{row['peak_V']:.4f}",
                    f"{row['frozen_ic_rmse_V']:.4f}",
                    f"{row['refit_ic_rmse_V']:.4f}",
                    f"{row['rise_V']:.4f}",
                    "yes" if row["outside_indifference"] else "no",
                    f"{nominal_rmse:.4f}",
                    f"{nominal_peak:.4f}",
                    f"{LEVEL_LIMIT_V:.1f}",
                ]
            )


def _plot(rows: list[dict], nominal_rmse: float) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 5.4), sharex="col", constrained_layout=True)
    for column, row in enumerate(rows):
        factor = np.array([point[0] for point in row["curve"]])
        percent = (factor - 1.0) * 100.0
        peak = axes[0, column]
        error = axes[1, column]
        peak.plot(percent, [point[1] for point in row["curve"]], color="0.25", lw=1.3)
        peak.axhline(LEVEL_LIMIT_V, color="#ff7f0e", lw=0.8, ls="--")
        peak.axvline(row["percent"], color="#d62728", lw=0.8, ls="--")
        peak.set_title(row["parameter"])
        error.plot(percent, [point[2] for point in row["curve"]], color="#1f77b4", lw=1.3)
        error.axhline(nominal_rmse, color="#1f77b4", lw=0.6, ls=":")
        error.axvline(row["percent"], color="#d62728", lw=0.8, ls="--")
        error.set_xlabel("change (%)")
    axes[0, 0].set_ylabel("schedule peak (V)")
    axes[1, 0].set_ylabel("estimation RMSE (V)")
    fig.suptitle("Constant 2.800 V pump — red line is the 8 V crossing")
    fig.savefig(ARTIFACTS / "limit_sensitivity.png", dpi=140)
    plt.close(fig)


def _text(rows: list[dict], nominal_rmse: float, nominal_peak: float, voltage: float) -> str:
    lines = [
        "SIMULATED limit sensitivity",
        f"Constant pump {voltage:.3f} V. Nominal schedule peak {nominal_peak:.3f} V. Limit {LEVEL_LIMIT_V:.0f} V.",
        f"Nominal estimation free-run RMSE {nominal_rmse:.4f} V, with the frozen initial state.",
        "At the crossing, the initial state is re-estimated on the estimation record. Other parameters stay frozen.",
        f"Indifference bar: RMSE rise below {ABSOLUTE_GAIN_V:.2f} V or below {RELATIVE_GAIN:.0%} relative.",
        "",
        f"{'parameter':10s} {'change':8s} {'peak V':8s} {'RMSE frozen':12s} {'RMSE refit':11s} {'rise V':8s} {'outside':8s}",
    ]
    for row in rows:
        lines.append(
            f"{row['parameter']:10s} {row['percent']:+7.2f}% {row['peak_V']:8.3f} "
            f"{row['frozen_ic_rmse_V']:12.4f} {row['refit_ic_rmse_V']:11.4f} {row['rise_V']:8.4f} "
            f"{'yes' if row['outside_indifference'] else 'no':8s}"
        )
    outside = [row["parameter"] for row in rows if row["outside_indifference"]]
    inside = [row["parameter"] for row in rows if not row["outside_indifference"]]
    lines.extend(["", "Plot: artifacts/limit_sensitivity.png"])
    if outside and not inside:
        lines.append(
            "Every one-parameter shift that reaches 8 V sits outside the estimation indifference bar. "
            "The constant pump can be handed on as the schedule."
        )
    elif inside and not outside:
        lines.append(
            "A shift that reaches 8 V still fits the estimation record inside the indifference bar. "
            "The limit decision needs a tighter parameter range."
        )
    else:
        lines.append("Outside the indifference bar: " + ", ".join(outside) + ". Inside it: " + ", ".join(inside) + ".")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
