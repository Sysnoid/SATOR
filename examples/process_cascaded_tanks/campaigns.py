"""Fresh SATOR and Sobol pairs that share their eight starting schedules.

The historical three-objective campaign stays in ``schedule_comparison.json``.
Each seed here builds one set of eight physical starts, then SATOR and Sobol
each add twelve unique new evaluations. A repeated proposal is counted and not
simulated again.

Start the server, then from the repository root::

    $env:SATOR_ENABLE_TLS = "false"
    $env:SATOR_API_KEY = "dev-key"
    $env:SATOR_HTTP_PORT = "8091"
    python -m sator_os_engine.server.main

    $env:SATOR_BASE_URL = "http://localhost:8091"
    python -m examples.process_cascaded_tanks.campaigns
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from examples._common import api_env
from examples.process_cascaded_tanks.decide import NEW_EVALUATIONS, sobol_schedules
from examples.process_cascaded_tanks.decision import MATCHED_REQUEST, decide, note_schedule, schedule_key
from examples.process_cascaded_tanks.schedule import (
    BATCH_SIZE,
    _evaluate,
    _load_model,
    _payload,
    initial_schedules,
)

from sator_os_engine.client import SatorClient

ARTIFACTS = Path(__file__).resolve().parent / "artifacts" / "fresh_campaigns"
SEEDS = (11, 23, 37)
MAX_ROUNDS = 8


def main() -> None:
    model, frozen = _load_model()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    summaries = []
    base, api_key = api_env()
    with SatorClient(base, api_key, timeout=240.0) as client:
        for seed in SEEDS:
            print(f"seed {seed}", flush=True)
            starts = initial_schedules(
                (float(frozen["pump_voltage_min_V"]), float(frozen["pump_voltage_max_V"])),
                seed,
                float(frozen["pump_voltage_mean_V"]),
            )
            start_rows, sim_s = _evaluate_rows(model, frozen, starts)
            if len(start_rows) != 8:
                raise RuntimeError(f"seed {seed} produced {len(start_rows)} starting schedules")
            sator = _sator_arm(client, model, frozen, start_rows, seed)
            sobol = _sobol_arm(model, frozen, start_rows, seed)
            pair = {
                "label": "fresh_pair",
                "measured_test_input": False,
                "historical_campaign": "artifacts/schedule_comparison.json",
                "request": MATCHED_REQUEST,
                "seed": seed,
                "shared_start_count": 8,
                "unique_new_budget": NEW_EVALUATIONS,
                "start_simulation_s": sim_s,
                "sator": sator["summary"],
                "sobol": sobol["summary"],
            }
            (ARTIFACTS / f"seed_{seed}.json").write_text(json.dumps(pair, indent=2), encoding="utf-8")
            (ARTIFACTS / f"seed_{seed}_sator_rows.json").write_text(
                json.dumps(sator["rows"], indent=2), encoding="utf-8"
            )
            (ARTIFACTS / f"seed_{seed}_sobol_rows.json").write_text(
                json.dumps(sobol["rows"], indent=2), encoding="utf-8"
            )
            (ARTIFACTS / f"seed_{seed}_requests.json").write_text(
                json.dumps(sator["requests"], indent=2), encoding="utf-8"
            )
            summaries.append(pair)
    text = _text(summaries)
    (ARTIFACTS / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


def _evaluate_rows(model, frozen: dict, schedules: list[tuple[str, list[float]]]) -> tuple[list[dict], float]:
    rows = []
    elapsed = 0.0
    ts = float(frozen["ts_s"])
    state = (float(frozen["z0"]), float(frozen["x20"]))
    for source, values in schedules:
        started = time.perf_counter()
        outcome = _evaluate(model, values, ts, state)
        elapsed += time.perf_counter() - started
        rows.append({"source": source, "setpoints": [float(value) for value in values], **outcome})
    return rows, elapsed


def _sator_arm(client: SatorClient, model, frozen: dict, starts: list[dict], seed: int) -> dict:
    rows = [dict(row) for row in starts]
    occupied = {schedule_key(row["setpoints"]) for row in rows}
    names = [f"s{index}" for index in range(4)]
    bounds = (float(frozen["pump_voltage_min_V"]), float(frozen["pump_voltage_max_V"]))
    proposals = 0
    repeats = 0
    simulator_calls = 0
    rounds = 0
    requests = []
    proposal_s = 0.0
    sim_s = 0.0
    unique_new = 0
    while unique_new < NEW_EVALUATIONS and rounds < MAX_ROUNDS:
        payload = _payload(rows, names, bounds, seed=seed)
        requests.append(payload)
        print(f"  SATOR round {rounds + 1}, unique new {unique_new}", flush=True)
        started = time.perf_counter()
        result = client.suggest(payload, timeout=240.0, interval=0.5)
        proposal_s += time.perf_counter() - started
        rounds += 1
        batch = result.get("predictions") or []
        if not batch:
            break
        for prediction in batch:
            proposals += 1
            candidate = prediction.get("candidate") or {}
            values = [float(candidate[name]) for name in names]
            if not note_schedule(occupied, values):
                repeats += 1
                continue
            if unique_new >= NEW_EVALUATIONS:
                continue
            started = time.perf_counter()
            outcome = _evaluate(model, values, float(frozen["ts_s"]), (float(frozen["z0"]), float(frozen["x20"])))
            sim_s += time.perf_counter() - started
            simulator_calls += 1
            unique_new += 1
            rows.append({"source": "sator", "setpoints": values, **outcome})
    report = decide(rows)
    summary = _summary(report, unique_new, simulator_calls, proposal_s + sim_s)
    summary.update(
        {
            "proposals": proposals,
            "repeats": repeats,
            "rounds": rounds,
            "proposal_s": proposal_s,
            "simulation_s": sim_s,
            "batch_size": BATCH_SIZE,
            "shortfall": max(0, NEW_EVALUATIONS - unique_new),
        }
    )
    return {"summary": summary, "rows": rows, "requests": requests}


def _sobol_arm(model, frozen: dict, starts: list[dict], seed: int) -> dict:
    bounds = (float(frozen["pump_voltage_min_V"]), float(frozen["pump_voltage_max_V"]))
    occupied = {schedule_key(row["setpoints"]) for row in starts}
    started = time.perf_counter()
    values, duplicates = sobol_schedules(bounds, seed, occupied, NEW_EVALUATIONS)
    draw_s = time.perf_counter() - started
    rows = [dict(row) for row in starts]
    sim_s = 0.0
    for schedule in values:
        started = time.perf_counter()
        outcome = _evaluate(model, schedule, float(frozen["ts_s"]), (float(frozen["z0"]), float(frozen["x20"])))
        sim_s += time.perf_counter() - started
        rows.append({"source": "sobol", "setpoints": schedule, **outcome})
    report = decide(rows)
    summary = _summary(report, len(values), len(values), sim_s)
    summary.update(
        {
            "proposals": len(values) + duplicates,
            "repeats": duplicates,
            "simulation_s": sim_s,
            "draw_s": draw_s,
            "shortfall": max(0, NEW_EVALUATIONS - len(values)),
        }
    )
    return {"summary": summary, "rows": rows}


def _summary(report: dict, unique_new: int, simulator_calls: int, wall_s: float) -> dict:
    chosen = report["chosen"]
    return {
        "unique_new": unique_new,
        "simulator_calls": simulator_calls,
        "wall_s": wall_s,
        "recommendation": report["recommendation"],
        "incumbent_remains": report["recommendation"] == "keep fixed",
        "best_tracking_rmse_V": None if chosen is None else chosen["tracking_rmse_V"],
        "best_effort_mean_V": None if chosen is None else chosen["effort_mean_V"],
        "n_feasible": report["n_feasible"],
    }


def _text(pairs: list[dict]) -> str:
    lines = [
        "FRESH simulated SATOR and Sobol pairs",
        "These are not the measured test input and not the historical three-objective campaign.",
        MATCHED_REQUEST,
        "Each pair shares eight starting schedules and a budget of 12 unique new evaluations.",
        "",
        f"{'seed':6s} {'method':8s} {'remains':8s} {'new':5s} {'short':6s} {'proposals':10s} {'repeats':8s} {'sims':6s} {'wall s':8s}",
    ]
    for pair in pairs:
        for method in ("sator", "sobol"):
            row = pair[method]
            lines.append(
                f"{pair['seed']:<6d} {method:8s} {('yes' if row['incumbent_remains'] else 'no'):8s} "
                f"{row['unique_new']:<5d} {row['shortfall']:<6d} {row['proposals']:<10d} {row['repeats']:<8d} "
                f"{row['simulator_calls']:<6d} {row['wall_s']:<8.1f}"
            )
    lines.append("Per-seed files: artifacts/fresh_campaigns/")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
