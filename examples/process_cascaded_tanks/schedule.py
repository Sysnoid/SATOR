"""Simulated pump schedules. These sequences were not measured.

The fixed schedule and the proposed schedule are piecewise-constant voltages
on a short horizon. They are not the benchmark test input. Both start from the
initial state frozen on the estimation record and use the same pump bounds and
level limit.

From the repository root, after the replay has written ``artifacts/volume_model.json``
and with the SATOR server running::

    python -m examples.process_cascaded_tanks.schedule

The external loop simulates each schedule, then asks SATOR's HTTP client for the
next batch. Reported tracking error and pumping effort are simulator values.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from examples._common import api_env
from examples.process_cascaded_tanks.decision import MATCHED_REQUEST, decide, note_schedule
from examples.process_cascaded_tanks.metrics import rmse
from examples.process_cascaded_tanks.models import VolumeModel, simulate_volume

from sator_os_engine.client import SatorClient

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS / "volume_model.json"

HORIZON_SAMPLES = 200
N_SEGMENTS = 4
SETPOINT_V = 6.0
LEVEL_LIMIT_V = 8.0
N_ROUNDS = 3
BATCH_SIZE = 4
SEED = 11


def main() -> None:
    model, frozen = _load_model()
    ts = float(frozen["ts_s"])
    bounds = (float(frozen["pump_voltage_min_V"]), float(frozen["pump_voltage_max_V"]))
    state = (float(frozen["z0"]), float(frozen["x20"]))
    fixed_voltage = float(frozen["pump_voltage_mean_V"])
    names = [f"s{i}" for i in range(N_SEGMENTS)]

    rows: list[dict] = []
    seen: set[tuple[float, ...]] = set()
    sim_s = 0.0

    def add(values: list[float], source: str) -> None:
        nonlocal sim_s
        if not note_schedule(seen, values):
            return
        started = time.perf_counter()
        outcome = _evaluate(model, values, ts, state)
        sim_s += time.perf_counter() - started
        rows.append({"source": source, "setpoints": values, **outcome})

    for source, values in initial_schedules(bounds, SEED, fixed_voltage):
        add(values, source)

    proposal_s = 0.0
    base, api_key = api_env()
    with SatorClient(base, api_key, timeout=240.0) as client:
        for round_index in range(N_ROUNDS):
            print(f"asking SATOR for batch {round_index + 1} of {N_ROUNDS}", flush=True)
            payload = _payload(rows, names, bounds)
            started = time.perf_counter()
            result = client.suggest(payload, timeout=240.0, interval=0.5)
            proposal_s += time.perf_counter() - started
            for prediction in result.get("predictions") or []:
                candidate = prediction.get("candidate") or {}
                add([float(candidate[name]) for name in names], "sator")

    report = decide(rows)
    fixed = next(row for row in rows if row["source"] == "fixed")
    proposed = None if report["best_new"] is None else _row_for(rows, report["best_new"])
    _write(rows, fixed, proposed, frozen, sim_s, proposal_s, report)
    _plot(model, fixed, proposed, ts, state)
    print(_text(fixed, proposed, frozen, bounds, sim_s, proposal_s, report))


def _load_model() -> tuple[VolumeModel, dict]:
    if not MODEL_PATH.is_file():
        raise SystemExit(
            "Missing artifacts/volume_model.json. Run python -m examples.process_cascaded_tanks.replay first."
        )
    frozen = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    if frozen.get("measured_test_input"):
        raise SystemExit("volume_model.json is marked as a measured test input; refusing to schedule on it.")
    model = VolumeModel(
        name=str(frozen["name"]),
        a=float(frozen["a"]),
        b=float(frozen["b"]),
        c=float(frozen["c"]),
        z0=float(frozen["z0"]),
        x20=float(frozen["x20"]),
        z_max=None if frozen["z_max"] is None else float(frozen["z_max"]),
        rail=None if frozen["rail"] is None else float(frozen["rail"]),
        alpha=float(frozen["alpha"]),
        alpha_free=bool(frozen["alpha_free"]),
        offset=float(frozen["offset"]),
        n_free=int(frozen["n_free"]),
        estimation_rmse=float(frozen["estimation_rmse_V"]),
        upper_saturated_fraction=float("nan"),
        lower_saturated_fraction=float("nan"),
    )
    return model, frozen


def initial_schedules(bounds: tuple[float, float], seed: int, fixed_voltage: float) -> list[tuple[str, list[float]]]:
    """Constant pump, both pump bounds, then five uniform schedules from ``seed``."""
    schedules = [
        ("fixed", [fixed_voltage] * N_SEGMENTS),
        ("seed", [bounds[0]] * N_SEGMENTS),
        ("seed", [bounds[1]] * N_SEGMENTS),
    ]
    rng = np.random.default_rng(seed)
    for _ in range(5):
        schedules.append(("seed", rng.uniform(bounds[0], bounds[1], N_SEGMENTS).tolist()))
    return schedules


def _expand(setpoints: list[float]) -> np.ndarray:
    if HORIZON_SAMPLES % N_SEGMENTS != 0:
        raise RuntimeError("horizon must divide into equal segments")
    segment = HORIZON_SAMPLES // N_SEGMENTS
    return np.repeat(np.asarray(setpoints, dtype=float), segment)


def _evaluate(model: VolumeModel, setpoints: list[float], ts: float, state: tuple[float, float]) -> dict[str, float]:
    pump = _expand(setpoints)
    level = simulate_volume(model, pump, ts, state).y
    peak = float(np.max(level))
    violation = max(0.0, peak - LEVEL_LIMIT_V)
    return {
        "tracking_rmse_V": rmse(np.full(level.shape, SETPOINT_V), level),
        "effort_mean_V": float(np.mean(pump)),
        "peak_level_V": peak,
        "violation_V": violation,
    }


def _payload(rows: list[dict], names: list[str], bounds: tuple[float, float], seed: int = SEED) -> dict:
    return {
        "dataset": {
            "X": [row["setpoints"] for row in rows],
            "Y": [[row["tracking_rmse_V"]] for row in rows],
        },
        "search_space": {
            "parameters": [{"name": name, "type": "float", "min": bounds[0], "max": bounds[1]} for name in names]
        },
        "objectives": {
            "tracking_rmse_V": {"goal": "min"},
        },
        "optimization_config": {
            "acquisition": "qlogei",
            "batch_size": BATCH_SIZE,
            "max_evaluations": 40,
            "seed": seed,
            "return_maps": False,
            "mode": "throughput",
        },
    }


def _row_for(rows: list[dict], chosen: dict) -> dict:
    target = tuple(round(float(value), 6) for value in chosen["setpoints"])
    for row in rows:
        if row["source"] == chosen["source"] and tuple(round(float(value), 6) for value in row["setpoints"]) == target:
            return row
    raise RuntimeError("the decision names a schedule that was not evaluated")


def _plot(model: VolumeModel, fixed: dict, proposed: dict | None, ts: float, state: tuple[float, float]) -> None:
    time = np.arange(HORIZON_SAMPLES) * ts
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=True, constrained_layout=True)
    series = [("fixed", fixed, "0.25")]
    if proposed is not None:
        series.append(("proposed", proposed, "#d62728"))
    for label, row, color in series:
        pump = _expand(row["setpoints"])
        level = simulate_volume(model, pump, ts, state).y
        axes[0].plot(time, pump, color=color, lw=1.2, label=label)
        axes[1].plot(time, level, color=color, lw=1.2, label=label)
    axes[1].axhline(SETPOINT_V, color="#1f77b4", lw=0.8, ls="--", label=f"setpoint {SETPOINT_V:.0f} V")
    axes[1].axhline(LEVEL_LIMIT_V, color="#ff7f0e", lw=0.8, ls="--", label=f"limit {LEVEL_LIMIT_V:.0f} V")
    axes[0].set_ylabel("pump voltage (V)")
    axes[0].set_title("Simulated schedules — not the measured test input")
    axes[0].legend(loc="best", frameon=False)
    axes[1].set_ylabel("simulated lower tank (V)")
    axes[1].set_xlabel("time (s)")
    axes[1].legend(loc="best", frameon=False)
    fig.savefig(ARTIFACTS / "schedule_comparison.png", dpi=140)
    plt.close(fig)


def _write(
    rows: list[dict],
    fixed: dict,
    proposed: dict | None,
    frozen: dict,
    sim_s: float,
    proposal_s: float,
    report: dict,
) -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "label": "simulated",
        "measured_test_input": False,
        "model": frozen["name"],
        "horizon_samples": HORIZON_SAMPLES,
        "segment_count": N_SEGMENTS,
        "setpoint_V": SETPOINT_V,
        "level_limit_V": LEVEL_LIMIT_V,
        "initial_state": {"z": frozen["z0"], "x2": frozen["x20"]},
        "effort_proxy": "mean pump voltage (V), not a calibrated flow",
        "simulation_s": sim_s,
        "proposal_generation_s": proposal_s,
        "fixed": {
            key: fixed[key] for key in ("setpoints", "tracking_rmse_V", "effort_mean_V", "peak_level_V", "violation_V")
        },
        "proposed": None
        if proposed is None
        else {
            key: proposed[key]
            for key in ("setpoints", "tracking_rmse_V", "effort_mean_V", "peak_level_V", "violation_V")
        },
        "evaluated": rows,
        "decision": report,
        "search_request": MATCHED_REQUEST,
    }
    (ARTIFACTS / "schedule_comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _text(
    fixed: dict,
    proposed: dict | None,
    frozen: dict,
    bounds: tuple[float, float],
    sim_s: float,
    proposal_s: float,
    report: dict,
) -> str:
    lines = [
        "SIMULATED schedule comparison",
        "These pump sequences were not measured. They are not the benchmark test input.",
        f"Model frozen on the estimation record: {frozen['name']}.",
        f"Initial state for both schedules: z={frozen['z0']:.6g}, x2={frozen['x20']:.4f}.",
        f"Pump bounds from the estimation input: {bounds[0]:.3f} V to {bounds[1]:.3f} V.",
        f"Horizon: {HORIZON_SAMPLES} samples, {N_SEGMENTS} held setpoints, Ts={frozen['ts_s']:.0f} s.",
        f"Setpoint {SETPOINT_V:.1f} V. Level limit {LEVEL_LIMIT_V:.1f} V on the simulated sensor.",
        "Pumping effort is the mean pump voltage in volts, a proxy because the input is not a measured flow.",
        MATCHED_REQUEST,
        "",
        report["reason"],
        _row_line("fixed", fixed),
    ]
    if proposed is None:
        lines.append("best new  no other schedule stayed within the level limit")
    else:
        lines.append(_row_line("best new", proposed))
    lines.extend(
        [
            "",
            f"Evaluated {report['n_evaluated']}. Feasible {report['n_feasible']}, "
            f"of which {report['n_feasible_new']} are not the constant pump.",
            f"Time in the simulator: {sim_s:.2f} s. Time in SATOR proposal calls, including HTTP: {proposal_s:.2f} s.",
            "Plot: artifacts/schedule_comparison.png",
        ]
    )
    return "\n".join(lines)


def _row_line(label: str, row: dict) -> str:
    feasible = "yes" if row["violation_V"] <= 1e-6 else "no"
    voltages = ", ".join(f"{value:.3f}" for value in row["setpoints"])
    return (
        f"{label:9s} tracking {row['tracking_rmse_V']:.3f} V  "
        f"effort {row['effort_mean_V']:.3f} V  "
        f"peak {row['peak_level_V']:.3f} V  "
        f"violation {row['violation_V']:.3f} V  "
        f"within limit {feasible}  "
        f"setpoints [{voltages}] V"
    )


if __name__ == "__main__":
    main()
