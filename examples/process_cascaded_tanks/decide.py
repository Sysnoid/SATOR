"""Replay the saved campaign and an equal-budget Sobol control.

The recorded rows are ranked with the declared rule. SATOR is not called.
Sobol continues from the same initial schedules for each predeclared seed and
accepts the same number of new schedules as one SATOR campaign. A rounded
duplicate is counted and not simulated.

From the repository root, after ``schedule.py`` has written its artifact::

    python -m examples.process_cascaded_tanks.decide
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from examples.process_cascaded_tanks.decision import (
    ENERGY_TRACKING_TOLERANCE_V,
    MATCHED_REQUEST,
    RECORDED_SURROGATE,
    TRACKING_TIE_V,
    decide,
    note_schedule,
)
from examples.process_cascaded_tanks.robustness import _outcome, _preferred, _scenarios
from examples.process_cascaded_tanks.schedule import (
    BATCH_SIZE,
    N_ROUNDS,
    N_SEGMENTS,
    _evaluate,
    _load_model,
    initial_schedules,
)
from scipy.stats import qmc

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
SCHEDULE_PATH = ARTIFACTS / "schedule_comparison.json"
NEW_EVALUATIONS = N_ROUNDS * BATCH_SIZE
CONTROL_SEEDS = (11, 23, 37)
MAX_DRAWS = 256


def main() -> None:
    model, frozen = _load_model()
    saved = json.loads(SCHEDULE_PATH.read_text(encoding="utf-8"))
    if saved.get("measured_test_input"):
        raise SystemExit("schedule_comparison.json is marked as a measured test input.")
    report = decide(saved["evaluated"])
    bounds = (float(frozen["pump_voltage_min_V"]), float(frozen["pump_voltage_max_V"]))
    controls = [_sobol_campaign(model, frozen, bounds, seed) for seed in CONTROL_SEEDS]
    scenarios = _scenario_rows(model, frozen, report)
    payload = {
        "label": "simulated",
        "measured_test_input": False,
        "tracking_tie_V": TRACKING_TIE_V,
        "energy_tracking_tolerance_V": ENERGY_TRACKING_TOLERANCE_V,
        "recorded_surrogate": RECORDED_SURROGATE,
        "matched_request": MATCHED_REQUEST,
        "new_evaluations": NEW_EVALUATIONS,
        "control_seeds": list(CONTROL_SEEDS),
        "recorded": report,
        "sobol": controls,
        "scenarios": scenarios,
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "decision.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    text = _text(payload)
    (ARTIFACTS / "decision.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


def sobol_schedules(
    bounds: tuple[float, float],
    seed: int,
    occupied: set[tuple[float, ...]],
    budget: int,
) -> tuple[list[list[float]], int]:
    """Accept ``budget`` new schedules. Return them and the duplicate draws skipped."""
    sampler = qmc.Sobol(d=N_SEGMENTS, scramble=True, seed=seed)
    accepted: list[list[float]] = []
    duplicates = 0
    draws = 0
    while len(accepted) < budget and draws < MAX_DRAWS:
        block = min(16, MAX_DRAWS - draws)
        sample = qmc.scale(sampler.random(block), bounds[0], bounds[1])
        draws += block
        for row in sample:
            values = [float(value) for value in row]
            if not note_schedule(occupied, values):
                duplicates += 1
                continue
            accepted.append(values)
            if len(accepted) == budget:
                break
    return accepted, duplicates


def _sobol_campaign(model, frozen: dict, bounds: tuple[float, float], seed: int) -> dict:
    ts = float(frozen["ts_s"])
    state = (float(frozen["z0"]), float(frozen["x20"]))
    rows: list[dict] = []
    occupied: set[tuple[float, ...]] = set()
    started = time.perf_counter()
    for source, values in initial_schedules(bounds, seed, float(frozen["pump_voltage_mean_V"])):
        if not note_schedule(occupied, values):
            continue
        rows.append({"source": source, "setpoints": values, **_evaluate(model, values, ts, state)})
    continuation, duplicates = sobol_schedules(bounds, seed, occupied, NEW_EVALUATIONS)
    for values in continuation:
        rows.append({"source": "sobol", "setpoints": values, **_evaluate(model, values, ts, state)})
    elapsed = time.perf_counter() - started
    report = decide(rows)
    return {
        "seed": seed,
        "duplicates_skipped": duplicates,
        "new_evaluations": len(continuation),
        "simulation_s": elapsed,
        "incumbent_remains": report["recommendation"] == "keep fixed",
        "decision": report,
    }


def _scenario_rows(model, frozen: dict, report: dict) -> list[dict]:
    bounds = (float(frozen["pump_voltage_min_V"]), float(frozen["pump_voltage_max_V"]))
    fixed = [float(value) for value in report["incumbent"]["setpoints"]]
    challenger = report["best_new"]
    proposed = fixed if challenger is None else [float(value) for value in challenger["setpoints"]]
    rows = []
    for name, model_i, state, bias in _scenarios(model):
        wide = (-1.0e9, 1.0e9)
        fixed_out = _outcome(model_i, fixed, float(frozen["ts_s"]), state, bias, bounds, wide)
        proposed_out = _outcome(model_i, proposed, float(frozen["ts_s"]), state, bias, bounds, wide)
        rows.append({"scenario": name, "preferred": _preferred(fixed_out, proposed_out)})
    nominal = rows[0]["preferred"]
    for row in rows:
        row["switches"] = row["preferred"] != nominal
        row["nominal_winner"] = nominal
    return rows


def _text(payload: dict) -> str:
    recorded = payload["recorded"]
    lines = [
        "SIMULATED schedule decision",
        "The recorded campaign and the Sobol controls were not measured.",
        f"Rule: sensor ceiling, then tracking RMSE, then mean voltage inside {TRACKING_TIE_V:.2f} V.",
        f"Energy comparison tolerance {ENERGY_TRACKING_TOLERANCE_V:.2f} V. It does not change the recommendation.",
        "Mean voltage is an effort proxy, not a measured energy.",
        RECORDED_SURROGATE,
        MATCHED_REQUEST,
        "",
        recorded["reason"],
        _brief("constant pump", recorded["incumbent"]),
        _brief("best other", recorded["best_new"]),
        _brief("energy comparison", recorded["energy_comparison"]),
        f"Feasible {recorded['n_feasible']} of {recorded['n_evaluated']}. "
        f"Feasible schedules other than the constant pump: {recorded['n_feasible_new']}.",
        "",
        f"Sobol control: {NEW_EVALUATIONS} new evaluations after the same initial schedules. "
        f"Seeds {list(CONTROL_SEEDS)}.",
        f"{'seed':6s} {'remains':8s} {'feasible':9s} {'best tracking':14s} {'effort':8s} {'duplicates':11s} {'sim s':8s}",
    ]
    for control in payload["sobol"]:
        chosen = control["decision"]["chosen"]
        tracking = "none" if chosen is None else f"{chosen['tracking_rmse_V']:.3f}"
        effort = "none" if chosen is None else f"{chosen['effort_mean_V']:.3f}"
        lines.append(
            f"{control['seed']:<6d} {('yes' if control['incumbent_remains'] else 'no'):8s} "
            f"{control['decision']['n_feasible']:<9d} {tracking:<14s} "
            f"{effort:<8s} {control['duplicates_skipped']:<11d} {control['simulation_s']:<8.2f}"
        )
    nominal = payload["scenarios"][0]["nominal_winner"]
    switched = [row["scenario"] for row in payload["scenarios"] if row["switches"]]
    lines.extend(
        [
            "",
            f"Scenarios start from the recorded pair. Nominal winner: {nominal}.",
            "The recommendation switches in: " + (", ".join(switched) if switched else "none"),
            "Those switches are 20% one-parameter moves. The estimation-record limit check already places an 8 V crossing of the constant pump outside the frozen fit.",
            "Table: artifacts/decision.json",
        ]
    )
    return "\n".join(lines)


def _brief(label: str, row: dict | None) -> str:
    if row is None:
        return f"{label}: none"
    return (
        f"{label}: {row['source']}  tracking {row['tracking_rmse_V']:.3f} V  "
        f"effort {row['effort_mean_V']:.3f} V  violation {row['violation_V']:.3f} V"
    )


if __name__ == "__main__":
    main()
