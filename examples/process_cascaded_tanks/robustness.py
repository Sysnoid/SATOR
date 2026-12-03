"""Replay the simulated schedules under declared scenario changes.

The schedules are the constant pump and the feasible SATOR proposal already
saved by ``schedule.py``. Nothing here is a measured test input, and SATOR is
not called again. A scenario changes one thing: a dynamic parameter, the
initial state, or a constant bias on the delivered pump voltage.

From the repository root, after the replay and the schedule comparison::

    python -m examples.process_cascaded_tanks.robustness
"""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from examples.process_cascaded_tanks.data import load_records
from examples.process_cascaded_tanks.decision import select_eligible
from examples.process_cascaded_tanks.metrics import rmse
from examples.process_cascaded_tanks.models import VolumeModel, simulate_volume
from examples.process_cascaded_tanks.schedule import (
    LEVEL_LIMIT_V,
    N_SEGMENTS,
    SETPOINT_V,
    _expand,
    _load_model,
)

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
SCHEDULE_PATH = ARTIFACTS / "schedule_comparison.json"
PARAMETER_FACTOR = 0.20
LEVEL_SHIFT_V = 1.0
PUMP_BIAS_V = 0.3


def main() -> None:
    model, frozen = _load_model()
    fixed, proposed = _schedules(frozen)
    records = load_records()
    envelope = (float(np.min(records.y_est)), float(np.max(records.y_est)))
    bounds = (float(frozen["pump_voltage_min_V"]), float(frozen["pump_voltage_max_V"]))
    rows = [
        _run(scenario, model_i, fixed, proposed, float(frozen["ts_s"]), state, bias, bounds, envelope)
        for scenario, model_i, state, bias in _scenarios(model)
    ]
    nominal = rows[0]["preferred"]
    for row in rows:
        row["preference_changed"] = row["preferred"] != nominal
        row["nominal_winner"] = nominal
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    _write(rows, envelope)
    _plot(rows)
    print(_text(rows, envelope))


def _scenarios(model: VolumeModel) -> list[tuple[str, VolumeModel, tuple[float, float], float]]:
    """One change from the frozen model in each row. The first row is the reference."""
    nominal = (model.z0, model.x20)
    if model.z_max is None:
        raise RuntimeError("the frozen schedule model has no upper-tank lip")
    parameter_rows = [
        ("nominal", model, nominal, 0.0),
        ("a -20%", replace(model, a=model.a * (1.0 - PARAMETER_FACTOR)), nominal, 0.0),
        ("a +20%", replace(model, a=model.a * (1.0 + PARAMETER_FACTOR)), nominal, 0.0),
        ("b -20%", replace(model, b=model.b * (1.0 - PARAMETER_FACTOR)), nominal, 0.0),
        ("b +20%", replace(model, b=model.b * (1.0 + PARAMETER_FACTOR)), nominal, 0.0),
        ("c -20%", replace(model, c=model.c * (1.0 - PARAMETER_FACTOR)), nominal, 0.0),
        ("c +20%", replace(model, c=model.c * (1.0 + PARAMETER_FACTOR)), nominal, 0.0),
        ("offset -0.3 V", replace(model, offset=model.offset - 0.3), nominal, 0.0),
        ("offset +0.3 V", replace(model, offset=model.offset + 0.3), nominal, 0.0),
        ("z_max -20%", replace(model, z_max=model.z_max * (1.0 - PARAMETER_FACTOR)), nominal, 0.0),
        ("z_max +20%", replace(model, z_max=model.z_max * (1.0 + PARAMETER_FACTOR)), nominal, 0.0),
        ("x2(0) -1 V", model, (model.z0, model.x20 - LEVEL_SHIFT_V), 0.0),
        ("x2(0) +1 V", model, (model.z0, model.x20 + LEVEL_SHIFT_V), 0.0),
        ("z(0) half", model, (model.z0 * 0.5, model.x20), 0.0),
        ("z(0) x1.5", model, (model.z0 * 1.5, model.x20), 0.0),
        ("pump -0.3 V", model, nominal, -PUMP_BIAS_V),
        ("pump +0.3 V", model, nominal, PUMP_BIAS_V),
    ]
    return parameter_rows


def _schedules(frozen: dict) -> tuple[list[float], list[float]]:
    if not SCHEDULE_PATH.is_file():
        raise SystemExit("Missing artifacts/schedule_comparison.json. Run the schedule comparison first.")
    saved = json.loads(SCHEDULE_PATH.read_text(encoding="utf-8"))
    if saved.get("measured_test_input"):
        raise SystemExit("schedule_comparison.json is marked as a measured test input.")
    fixed = [float(value) for value in saved["fixed"]["setpoints"]]
    proposed = saved.get("proposed")
    if proposed is None:
        raise SystemExit("schedule_comparison.json has no feasible proposed schedule.")
    proposed_values = [float(value) for value in proposed["setpoints"]]
    if len(fixed) != N_SEGMENTS or len(proposed_values) != N_SEGMENTS:
        raise SystemExit("saved schedules do not have four setpoints.")
    mean_voltage = float(frozen["pump_voltage_mean_V"])
    if any(abs(value - mean_voltage) > 1e-6 for value in fixed):
        raise SystemExit("the saved fixed schedule is not the constant estimation-mean pump voltage.")
    return fixed, proposed_values


def _run(
    name: str,
    model: VolumeModel,
    fixed: list[float],
    proposed: list[float],
    ts: float,
    state: tuple[float, float],
    bias: float,
    bounds: tuple[float, float],
    envelope: tuple[float, float],
) -> dict:
    fixed_out = _outcome(model, fixed, ts, state, bias, bounds, envelope)
    proposed_out = _outcome(model, proposed, ts, state, bias, bounds, envelope)
    preferred = _preferred(fixed_out, proposed_out)
    return {
        "scenario": name,
        "preferred": preferred,
        "fixed": fixed_out,
        "proposed": proposed_out,
    }


def _outcome(
    model: VolumeModel,
    setpoints: list[float],
    ts: float,
    state: tuple[float, float],
    bias: float,
    bounds: tuple[float, float],
    envelope: tuple[float, float],
) -> dict[str, float | bool]:
    delivered = np.clip(_expand(setpoints) + bias, bounds[0], bounds[1])
    level = simulate_volume(model, delivered, ts, state).y
    peak = float(np.max(level))
    lowest = float(np.min(level))
    return {
        "tracking_rmse_V": rmse(np.full(level.shape, SETPOINT_V), level),
        "effort_mean_V": float(np.mean(delivered)),
        "peak_level_V": peak,
        "min_level_V": lowest,
        "violation_V": max(0.0, peak - LEVEL_LIMIT_V),
        "outside_estimation_range": bool(lowest < envelope[0] or peak > envelope[1]),
    }


def _preferred(fixed: dict, proposed: dict) -> str:
    """The campaign rule. ``none`` means both schedules cross the sensor ceiling."""
    chosen = select_eligible(
        [
            {"source": "fixed", **fixed},
            {"source": "proposed", **proposed},
        ]
    )
    if chosen is None:
        return "none"
    return str(chosen["source"])


def _write(rows: list[dict], envelope: tuple[float, float]) -> None:
    path = ARTIFACTS / "robustness.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "scenario",
                "preferred",
                "preference_changed",
                "fixed_tracking_rmse_V",
                "fixed_effort_mean_V",
                "fixed_peak_V",
                "fixed_min_V",
                "fixed_violation_V",
                "fixed_outside_estimation_range",
                "proposed_tracking_rmse_V",
                "proposed_effort_mean_V",
                "proposed_peak_V",
                "proposed_min_V",
                "proposed_violation_V",
                "proposed_outside_estimation_range",
                "estimation_level_min_V",
                "estimation_level_max_V",
            ]
        )
        for row in rows:
            fixed = row["fixed"]
            proposed = row["proposed"]
            writer.writerow(
                [
                    row["scenario"],
                    row["preferred"],
                    "yes" if row["preference_changed"] else "no",
                    f"{fixed['tracking_rmse_V']:.4f}",
                    f"{fixed['effort_mean_V']:.4f}",
                    f"{fixed['peak_level_V']:.4f}",
                    f"{fixed['min_level_V']:.4f}",
                    f"{fixed['violation_V']:.4f}",
                    "yes" if fixed["outside_estimation_range"] else "no",
                    f"{proposed['tracking_rmse_V']:.4f}",
                    f"{proposed['effort_mean_V']:.4f}",
                    f"{proposed['peak_level_V']:.4f}",
                    f"{proposed['min_level_V']:.4f}",
                    f"{proposed['violation_V']:.4f}",
                    "yes" if proposed["outside_estimation_range"] else "no",
                    f"{envelope[0]:.4f}",
                    f"{envelope[1]:.4f}",
                ]
            )


def _plot(rows: list[dict]) -> None:
    names = [row["scenario"] for row in rows]
    y = np.arange(len(rows))
    fixed = [float(row["fixed"]["tracking_rmse_V"]) for row in rows]
    proposed = [float(row["proposed"]["tracking_rmse_V"]) for row in rows]
    fig, ax = plt.subplots(figsize=(10.5, 6.4), constrained_layout=True)
    ax.hlines(y, fixed, proposed, color="0.75", lw=1.0)
    ax.scatter(fixed, y, color="0.25", s=28, label="fixed", zorder=3)
    ax.scatter(proposed, y, color="#d62728", s=28, label="proposed", zorder=3)
    for index, row in enumerate(rows):
        if float(row["fixed"]["violation_V"]) > 1e-6:
            ax.scatter(fixed[index], index, facecolors="none", edgecolors="#ff7f0e", s=80, zorder=4)
        if float(row["proposed"]["violation_V"]) > 1e-6:
            ax.scatter(proposed[index], index, facecolors="none", edgecolors="#ff7f0e", s=80, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("tracking RMSE (V)")
    ax.set_title("Simulated scenarios — orange ring means the 8 V limit is crossed")
    ax.legend(loc="best", frameon=False)
    fig.savefig(ARTIFACTS / "robustness.png", dpi=140)
    plt.close(fig)


def _text(rows: list[dict], envelope: tuple[float, float]) -> str:
    n = len(rows)
    changed = [row for row in rows if row["preference_changed"]]
    fixed_violations = [row["scenario"] for row in rows if float(row["fixed"]["violation_V"]) > 1e-6]
    proposed_violations = [row["scenario"] for row in rows if float(row["proposed"]["violation_V"]) > 1e-6]
    lines = [
        "SIMULATED robustness replay",
        "The schedules are the constant pump and the saved SATOR proposal. They were not measured.",
        "Each row changes one declared quantity. Parameter shifts are 20% one at a time, not a posterior.",
        f"Level limit {LEVEL_LIMIT_V:.0f} V. Setpoint {SETPOINT_V:.0f} V.",
        f"Estimation sensor range used only as an envelope: {envelope[0]:.2f} V to {envelope[1]:.2f} V.",
        "Preference uses the schedule decision: inside the sensor ceiling, then tracking, then mean voltage inside the tie band.",
        f"A switch is a change from the nominal winner ({rows[0]['nominal_winner']}), not a hardcoded schedule.",
        "",
        f"{'scenario':16s} {'preferred':9s} {'fixed RMSE':10s} {'fixed peak':10s} {'prop RMSE':10s} {'prop peak':10s}",
    ]
    for row in rows:
        lines.append(
            f"{row['scenario']:16s} {row['preferred']:9s} "
            f"{row['fixed']['tracking_rmse_V']:10.3f} {row['fixed']['peak_level_V']:10.3f} "
            f"{row['proposed']['tracking_rmse_V']:10.3f} {row['proposed']['peak_level_V']:10.3f}"
        )
    lines.extend(
        [
            "",
            f"Scenarios: {n}. Preference stays with {rows[0]['nominal_winner']} in {n - len(changed)} and changes in {len(changed)}.",
            "Fixed schedule crosses 8 V in: " + (", ".join(fixed_violations) if fixed_violations else "none"),
            "Proposed schedule crosses 8 V in: " + (", ".join(proposed_violations) if proposed_violations else "none"),
            "Plot: artifacts/robustness.png",
        ]
    )
    if changed:
        lines.append(
            "Preference changes in: " + ", ".join(f"{row['scenario']} -> {row['preferred']}" for row in changed)
        )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
