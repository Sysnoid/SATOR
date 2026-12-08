"""Split-plot schedule and between-block contrasts for one cycle factor.

The coverage metric below is fixed before any simulated study is drawn.
A flat panel-level fit is the comparison, not a second design.
"""

from __future__ import annotations

import copy
import random
from typing import Any

import numpy as np
from scipy.stats import t as student_t

from .screening import _blocked_final_rows, _classify, _levels_for, _operational_rules
from .space import snap_numeric
from .utils import resolve_seed

SPLIT_PLOT_COMPARISON_METRIC = "temperature_interval_coverage"
SPLIT_PLOT_COMPARISON_DEFINITION = (
    "Fraction of simulated studies whose 95% between-day interval for the "
    "high-minus-low temperature contrast contains the known contrast. The flat "
    "arm fits those same panels as independent rows. A false adoption is a "
    "recommendation to adopt when the true drying-time reduction is below the "
    "practical margin. The Monte Carlo figure is the binomial standard error "
    "of the coverage estimate."
)
COMPARISON_STUDIES = 200
COMPARISON_SEED = 19
COMPARISON_DAY_SD = 0.4
COMPARISON_CYCLE_SD = 2.0
COMPARISON_PANEL_SD = 0.3
COMPARISON_ZERO_EFFECT = 0.0
COMPARISON_KNOWN_EFFECT = -6.0
COMPARISON_THICKNESS_EFFECT = 4.0

OATS_MAPPING = {
    "block": "Block",
    "cycle_factor": "Variety",
    "high_cycle_level": "Golden Rain",
    "low_cycle_level": "Victory",
    "panel_factor": "nitro",
    "high_panel_level": 0.6,
    "low_panel_level": 0.0,
    "outcome": "yield",
    "outcome_unit": "yield",
    "high_minus_low_cycle": "Golden Rain minus Victory, averaged over doses",
    "high_minus_low_panel": "High minus low dose, averaged over varieties",
    "interaction": "High-minus-low difference for Golden Rain minus that for Victory",
}


def split_plot_design(
    params: list[dict[str, Any]],
    n: int,
    *,
    cycle_factor: str,
    panel_factor: str,
    block: str,
    days: int,
    cycles_per_day: int = 2,
    reserve_days: int = 0,
    seed: int | None = None,
    measure: str | None = None,
    outcome_unit: str | None = None,
    hold_fixed: list[str] | None = None,
    forbidden: list[dict[str, Any]] | None = None,
    references: list[dict[str, Any]] | None = None,
    endpoint_source: str | None = None,
    endpoint_scope: str | None = None,
    practical_margin: float | None = None,
    improvement: str | None = None,
    ratio_constraints: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Book one two-level cycle factor inside named blocks.

    Each cycle carries both levels of the panel factor. ``n`` counts panels.
    A reserved day stays off the technician sheet until ``spend_reserve``.
    """
    if n < 1 or days < 1:
        raise ValueError("n and days must be at least 1")
    if reserve_days < 0 or reserve_days > days:
        raise ValueError("reserve_days cannot exceed days")
    if practical_margin is not None and float(practical_margin) < 0.0:
        raise ValueError("practical_margin must be >= 0")
    resolved = resolve_seed(seed)
    measure_text = measure or "record the declared endpoint"
    provenance = _operational_rules(
        params,
        measure_text,
        outcome_unit,
        list(forbidden or []),
        list(references or []),
        endpoint_source,
        endpoint_scope,
        practical_margin,
    )
    provenance["constraints"] = {
        "forbidden": [dict(item) for item in forbidden or []],
        "ratio_constraints": [dict(item) for item in ratio_constraints or []],
    }
    screened, held, categorical = _classify(params, list(hold_fixed or []))
    shell = _shell(
        resolved,
        measure_text,
        outcome_unit,
        practical_margin,
        improvement,
        block,
        cycle_factor,
        panel_factor,
        provenance,
    )
    if categorical:
        names = ", ".join(str(param.get("name")) for param in categorical)
        return _refuse(
            shell,
            "incompatible",
            f"Categorical factor {names} is outside this split-plot scheduler. "
            "The existing coverage option is intent space_filling.",
        )
    if improvement not in {"decrease", "increase"}:
        return _refuse(
            shell, "incompatible", "Say whether improvement is a decrease or an increase before any panel is run."
        )
    if practical_margin is None:
        return _refuse(
            shell,
            "incompatible",
            "Store the practical margin before any panel is measured. Without it this study will not recommend a change.",
        )
    names = {str(param["name"]) for param in params}
    if cycle_factor not in names or panel_factor not in names:
        return _refuse(
            shell, "incompatible", "The cycle factor and the panel factor must be names in the search space."
        )
    if cycle_factor == panel_factor:
        return _refuse(shell, "incompatible", "The cycle factor and the panel factor are different experimental units.")
    screened_names = {str(param["name"]) for param in screened}
    expected = {cycle_factor, panel_factor}
    if screened_names != expected:
        extra = ", ".join(sorted(screened_names - expected)) or "none"
        return _refuse(
            shell,
            "incompatible",
            f"This scheduler screens {cycle_factor} between cycles and {panel_factor} between panels. "
            f"Hold every other continuous factor fixed. Unheld factors: {extra}.",
        )
    if int(cycles_per_day) != 2:
        return _refuse(
            shell,
            "needs_blocking",
            f"{cycle_factor} changes only between cycles. This plan books exactly two cycles in each {block}, "
            "one at each level. Fewer cycles cannot separate the cycle factor from the block, and extra panels "
            "from one cycle are not a substitute. The treatment list alone does not make the contrast estimable.",
        )
    panel_count = int(days) * 2 * 2
    if int(n) != panel_count:
        return _refuse(
            shell,
            "incompatible",
            f"n counts panels. {days} days, two cycles a day and two panels a cycle is {panel_count} panels, not {n}.",
        )
    by_name = {str(param["name"]): (index, param) for index, param in enumerate(params)}
    cycle_level = _levels_for(by_name[cycle_factor][1], params, by_name[cycle_factor][0])
    panel_level = _levels_for(by_name[panel_factor][1], params, by_name[panel_factor][0])
    if (
        cycle_level["tested_low"] == cycle_level["tested_high"]
        or panel_level["tested_low"] == panel_level["tested_high"]
    ):
        return _refuse(
            shell,
            "levels_collapsed",
            "A declared resolution collapses a low and high level, so the two-level contrasts are not realizable.",
        )
    committed_days = int(days) - int(reserve_days)
    if committed_days < 2:
        shortfall = 2 - committed_days
        return _refuse(
            shell,
            "insufficient_budget",
            f"The temperature contrast needs two complete {block}s before it has a between-block error. "
            f"This request commits {committed_days} and reserves {reserve_days}. The shortfall is {shortfall} {block}. "
            f"The minimum first stage is 2 {block}s, 4 cycles and 8 panels. "
            "One booked cycle cannot be replaced by extra panels.",
            minimum={"days": 2, "cycles": 4, "panels": 8},
            shortfall_days=shortfall,
        )
    rows = _randomized_rows(
        params,
        held,
        cycle_level,
        panel_level,
        block=block,
        days=int(days),
        committed_days=committed_days,
        seed=resolved,
        measure=measure_text,
        outcome_unit=outcome_unit,
    )
    blocked = _blocked_final_rows(rows, params, forbidden or [], ratio_constraints)
    if blocked:
        shown = "; ".join(
            f"{item['role']} {_setting_text(item['settings'])} is {item['reason']}" for item in blocked[:4]
        )
        refused = _refuse(
            shell,
            "infeasible_corner",
            f"The final physical recipe is not legal. {shown}. "
            "Those panels are not executable, and a missing cycle is not filled with extra panels.",
        )
        refused["blocked_runs"] = blocked
        return refused
    committed = [row for row in rows if row["stage"] == "initial"]
    reserved = [row for row in rows if row["stage"] == "reserve"]
    study = {
        **shell,
        "status": "ready",
        "parameter_names": [str(param["name"]) for param in params],
        "parameters": [dict(param) for param in params],
        "held_factors": [{"name": item["name"], "value": float(item["value"]), "unit": item["unit"]} for item in held],
        "cycle_levels": _public_ends(cycle_level),
        "panel_levels": _public_ends(panel_level),
        "run_sheet": committed,
        "reserved_sheet": reserved,
        "reserve_spent": False,
        "reserve_purpose": None,
        "readings": [],
        "reading_problems": [],
        "budgets": _budgets(committed_days, int(reserve_days)),
        "budgets_before_reserve": _budgets(committed_days, int(reserve_days)),
        "decision_rule": _decision_rule(improvement, float(practical_margin), outcome_unit, cycle_factor, panel_factor),
        "manager": _manager(committed, reserved, cycle_factor, panel_factor, block, committed_days),
    }
    study["manager"]["effects_estimable"] = True
    study["manager"]["summary"] = (
        f"{committed_days} {block}s, {committed_days * 2} cycles and {len(committed)} panels are committed. "
        f"{reserve_days} {block}, {reserve_days * 2} cycles and {len(reserved)} panels stay reserved. "
        f"{cycle_factor} is estimated between cycles and {panel_factor} between panels inside a cycle. "
        f"The between-{block} error has {committed_days - 1} degrees of freedom once every committed panel is measured. "
        "A missing cycle cannot be replaced by extra panels from a cycle that did run."
    )
    return _jsonable(study)


def record_readings(study: dict[str, Any], readings: list[dict[str, Any]]) -> dict[str, Any]:
    """Attach panel outcomes in any order. A repeated reading keeps the panel's identity."""
    updated = copy.deepcopy(study)
    known = {row["panel_id"]: row for row in updated.get("run_sheet") or []}
    stored = list(updated.get("readings") or [])
    problems = list(updated.get("reading_problems") or [])
    for reading in readings:
        panel_id = str(reading.get("panel_id"))
        row = known.get(panel_id)
        if row is None:
            problems.append({"panel_id": panel_id, "problem": "unknown_panel"})
            continue
        outcome = float(reading["outcome"])
        reading_id = reading.get("reading_id")
        previous = [item for item in stored if item["panel_id"] == panel_id and item.get("reading_id") == reading_id]
        if previous and any(abs(float(item["outcome"]) - outcome) > 1e-8 for item in previous):
            problems.append({"panel_id": panel_id, "problem": "conflicting_duplicate", "reading_id": reading_id})
            continue
        if previous:
            continue
        stored.append(
            {
                "panel_id": panel_id,
                "outcome": outcome,
                "reading_id": reading_id,
                "day_id": row["day_id"],
                "cycle_id": row["cycle_id"],
            }
        )
    updated["readings"] = stored
    updated["reading_problems"] = problems
    _write_panel_means(updated)
    return _jsonable(updated)


def spend_reserve(study: dict[str, Any], purpose: str, *, replaces: str | None = None) -> dict[str, Any]:
    """Commit the reserved day once. A second call keeps the same panel identities."""
    if purpose not in {"confirmation", "target_interaction", "restore_block"}:
        raise ValueError("purpose must be confirmation, target_interaction, or restore_block")
    if purpose == "restore_block" and not replaces:
        raise ValueError("restore_block names the day it replaces")
    updated = copy.deepcopy(study)
    if updated.get("reserve_spent"):
        updated["reserve_note"] = "The reserve was already spent. Run identities are unchanged."
        return _jsonable(updated)
    if not updated.get("reserved_sheet"):
        raise ValueError("this study has no reserved day")
    stage_one = split_plot_report(updated)
    updated["confirmation_protocol"] = {
        "purpose": purpose,
        "replaces": replaces,
        "margin": updated.get("practical_margin"),
        "improvement": updated.get("improvement"),
        "recorded_before_outcomes": True,
        "stage_one_decision": stage_one["decision"],
    }
    for row in updated["reserved_sheet"]:
        row["purpose"] = purpose
        row["replaces"] = replaces
    updated["run_sheet"] = list(updated["run_sheet"]) + list(updated["reserved_sheet"])
    updated["reserve_spent"] = True
    updated["reserve_purpose"] = purpose
    reserved_days = int(updated["budgets"]["days"]["reserved"])
    updated["budgets"] = _budgets(
        int(updated["budgets"]["days"]["committed"]) + reserved_days,
        0,
    )
    return _jsonable(updated)


def reserve_options(study: dict[str, Any]) -> list[dict[str, Any]]:
    """What the reserved day can resolve, including restoration of a lost block."""
    if study.get("reserve_spent") or int((study.get("budgets") or {}).get("days", {}).get("reserved") or 0) < 1:
        return []
    report = split_plot_report(study)
    cost = {"days": 1, "cycles": 2, "panels": 4}
    options = [
        {
            "purpose": "confirmation",
            "cost": dict(cost),
            "resolves": "One new independent contrast in the direction recorded before those outcomes are opened.",
            "remaining_uncertainty": "That day has no between-day standard error of its own and is not pooled into the first interval.",
        },
        {
            "purpose": "target_interaction",
            "cost": dict(cost),
            "resolves": "One new difference of the two thickness differences.",
            "remaining_uncertainty": "One day cannot separate that contrast from day-to-day variation.",
        },
    ]
    for item in report["excluded"]:
        options.append(
            {
                "purpose": "restore_block",
                "replaces": item["day_id"],
                "cost": dict(cost),
                "resolves": (
                    f"A complete day in place of {item['day_id']}. "
                    "Extra panels from a cycle that already ran do not restore it."
                ),
                "remaining_uncertainty": "The replacement is one block in the between-day contrast, and choosing it after seeing the first days is exploratory.",
            }
        )
    return options


def split_plot_report(study: dict[str, Any]) -> dict[str, Any]:
    """Between-day means of the cycle, panel and interaction contrasts."""
    cycle = study["cycle_levels"]
    panel = study["panel_levels"]
    grouped = _complete_days(study, cycle, panel)
    initial = [day for day in grouped if day["stage"] == "initial" or day["purpose"] == "restore_block"]
    confirmation = [day for day in grouped if day["purpose"] == "confirmation"]
    targeted = [day for day in grouped if day["purpose"] == "target_interaction"]
    excluded = _excluded_days(study, {day["day_id"] for day in grouped})
    contrasts = _contrast_block(initial, cycle, panel, study.get("outcome_unit"))
    decision = _operating_decision(study, contrasts)
    confirmation_report = _separate_day(confirmation, cycle, panel, study)
    targeted_report = _separate_day(targeted, cycle, panel, study)
    pooled = None
    if confirmation or targeted:
        pooled = _contrast_block(initial + confirmation + targeted, cycle, panel, study.get("outcome_unit"))
        pooled["label"] = "exploratory"
        pooled["reason"] = (
            "Pooling the reserved day with the first days was chosen after the first results. "
            "That average is exploratory and is not the operating decision."
        )
    estimable = contrasts["df"] is not None and int(contrasts["df"]) >= 1
    return _jsonable(
        {
            "estimable": estimable,
            "independent_blocks": contrasts["blocks"],
            "degrees_of_freedom": contrasts["df"],
            "excluded": excluded,
            "replacement": None
            if not excluded
            else {
                "days": 1,
                "cycles": 2,
                "panels": 4,
                "note": (
                    "A missing panel or a lost cycle removes the whole day. "
                    "Restoring the comparison costs one reserved day, two cycles and four panels."
                ),
            },
            "contrasts": contrasts["contrasts"],
            "decision": decision,
            "confirmation": confirmation_report,
            "targeted_repeat": targeted_report,
            "exploratory_pooled": pooled,
            "budgets": study.get("budgets"),
            "budgets_before_reserve": study.get("budgets_before_reserve"),
        }
    )


def oats_contrast_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare Golden Rain and Victory at doses 0 and 0.6 in caller-supplied rows."""
    means: dict[tuple[Any, Any, float], list[float]] = {}
    for row in rows:
        key = (row["Block"], str(row["Variety"]), float(row["nitro"]))
        means.setdefault(key, []).append(float(row["yield"]))
    averaged = {key: float(np.mean(values)) for key, values in means.items()}
    blocks = []
    for block in sorted({key[0] for key in averaged}):
        cells = {(variety, nitro): value for (found, variety, nitro), value in averaged.items() if found == block}
        blocks.append(_cell_contrasts(cells, "Golden Rain", "Victory", 0.6, 0.0))
    report = _contrast_block_from_rows(blocks, "yield")
    report["contrasts"]["temperature"]["label"] = OATS_MAPPING["high_minus_low_cycle"]
    report["contrasts"]["thickness"]["label"] = OATS_MAPPING["high_minus_low_panel"]
    report["contrasts"]["interaction"]["label"] = OATS_MAPPING["interaction"]
    return _jsonable(
        {
            "mapping": dict(OATS_MAPPING),
            "independent_blocks": report["blocks"],
            "degrees_of_freedom": report["df"],
            "contrasts": report["contrasts"],
            "origin": "Caller-supplied yields for Golden Rain and Victory at nitrogen 0 and 0.6",
        }
    )


def compare_split_plot_intervals(
    study: dict[str, Any],
    *,
    n_studies: int = COMPARISON_STUDIES,
    seed: int = COMPARISON_SEED,
    day_sd: float = COMPARISON_DAY_SD,
    cycle_sd: float = COMPARISON_CYCLE_SD,
    panel_sd: float = COMPARISON_PANEL_SD,
) -> dict[str, Any]:
    """Coverage of the between-day temperature interval against a flat panel fit."""
    if n_studies < 1:
        raise ValueError("n_studies must be at least 1")
    clean = copy.deepcopy(study)
    clean["readings"] = []
    clean["reading_problems"] = []
    scenarios = {
        "zero_temperature": COMPARISON_ZERO_EFFECT,
        "known_temperature": COMPARISON_KNOWN_EFFECT,
    }
    rng = np.random.default_rng(seed)
    results = {}
    for name, effect in scenarios.items():
        results[name] = _simulate_scenario(
            clean,
            effect,
            n_studies=n_studies,
            rng=rng,
            day_sd=day_sd,
            cycle_sd=cycle_sd,
            panel_sd=panel_sd,
        )
    return _jsonable(
        {
            "metric": SPLIT_PLOT_COMPARISON_METRIC,
            "metric_definition": SPLIT_PLOT_COMPARISON_DEFINITION,
            "origin": "synthetic",
            "declared_before_results": True,
            "n_studies": int(n_studies),
            "seed": int(seed),
            "noise": {"day_sd": float(day_sd), "cycle_sd": float(cycle_sd), "panel_sd": float(panel_sd)},
            "true_thickness_effect": COMPARISON_THICKNESS_EFFECT,
            "practical_margin": study.get("practical_margin"),
            "scenarios": results,
            "explanation": (
                "The between-day interval uses one temperature contrast per day. Cycle noise is "
                "shared by the panels in a cycle, so a flat fit that treats those panels as "
                "independent rows understates the temperature uncertainty. Day noise cancels "
                "inside the contrast and, when it dominates, can make the flat residual look "
                "larger than the contrast variance."
            ),
        }
    )


def _simulate_scenario(
    study: dict[str, Any],
    temperature_effect: float,
    *,
    n_studies: int,
    rng: np.random.Generator,
    day_sd: float,
    cycle_sd: float,
    panel_sd: float,
) -> dict[str, Any]:
    margin = float(study["practical_margin"])
    split_hits = 0
    flat_hits = 0
    split_false = 0
    flat_false = 0
    split_widths: list[float] = []
    flat_widths: list[float] = []
    committed = [row for row in study["run_sheet"] if row["stage"] == "initial"]
    for _study_index in range(n_studies):
        readings, flat_y, flat_codes = _draw_study(
            committed,
            study,
            temperature_effect,
            rng,
            day_sd,
            cycle_sd,
            panel_sd,
        )
        report = split_plot_report(record_readings(study, readings))
        interval = report["contrasts"]["temperature"]["interval"]
        if interval is not None and interval[0] <= temperature_effect <= interval[1]:
            split_hits += 1
        if interval is not None:
            split_widths.append(float(interval[1] - interval[0]))
        if _false_adopt(report["decision"], temperature_effect, margin):
            split_false += 1
        flat_interval = _flat_temperature_interval(flat_y, flat_codes)
        if flat_interval is not None and flat_interval[0] <= temperature_effect <= flat_interval[1]:
            flat_hits += 1
        if flat_interval is not None:
            flat_widths.append(float(flat_interval[1] - flat_interval[0]))
        if _flat_false_adopt(flat_interval, temperature_effect, margin, str(study["improvement"])):
            flat_false += 1
    return {
        "true_high_minus_low": float(temperature_effect),
        "split_plot_coverage": split_hits / n_studies,
        "flat_coverage": flat_hits / n_studies,
        "split_plot_coverage_se": _binomial_se(split_hits / n_studies, n_studies),
        "flat_coverage_se": _binomial_se(flat_hits / n_studies, n_studies),
        "split_plot_false_adopt": split_false / n_studies,
        "flat_false_adopt": flat_false / n_studies,
        "split_plot_mean_width": float(np.mean(split_widths)) if split_widths else None,
        "flat_mean_width": float(np.mean(flat_widths)) if flat_widths else None,
    }


def _draw_study(
    rows: list[dict[str, Any]],
    study: dict[str, Any],
    temperature_effect: float,
    rng: np.random.Generator,
    day_sd: float,
    cycle_sd: float,
    panel_sd: float,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    cycle = study["cycle_levels"]
    panel = study["panel_levels"]
    day_noise = {row["day_id"]: float(rng.normal(0.0, day_sd)) for row in rows}
    cycle_noise = {row["cycle_id"]: float(rng.normal(0.0, cycle_sd)) for row in rows}
    readings = []
    outcomes = []
    codes = []
    for row in rows:
        high_cycle = _same(row["settings"][cycle["name"]], cycle["high"])
        high_panel = _same(row["settings"][panel["name"]], panel["high"])
        mean = 25.0 + (temperature_effect if high_cycle else 0.0) + (COMPARISON_THICKNESS_EFFECT if high_panel else 0.0)
        outcome = mean + day_noise[row["day_id"]] + cycle_noise[row["cycle_id"]] + float(rng.normal(0.0, panel_sd))
        readings.append({"panel_id": row["panel_id"], "outcome": outcome})
        outcomes.append(outcome)
        codes.append([1.0 if high_cycle else -1.0, 1.0 if high_panel else -1.0])
    return readings, np.asarray(outcomes, dtype=float), np.asarray(codes, dtype=float)


def _flat_temperature_interval(outcomes: np.ndarray, codes: np.ndarray) -> list[float] | None:
    intercept = np.ones(len(outcomes))
    interaction = codes[:, 0] * codes[:, 1]
    matrix = np.column_stack([intercept, codes[:, 0], codes[:, 1], interaction])
    fitted, *_ = np.linalg.lstsq(matrix, outcomes, rcond=None)
    residual = outcomes - matrix @ fitted
    df = int(len(outcomes) - matrix.shape[1])
    if df <= 0:
        return None
    variance = float(np.dot(residual, residual) / df)
    gram = matrix.T @ matrix
    try:
        covariance = variance * np.linalg.inv(gram)
    except np.linalg.LinAlgError:
        return None
    estimate = float(fitted[1] * 2.0)
    standard_error = float(np.sqrt(covariance[1, 1]) * 2.0)
    critical = float(student_t.ppf(0.975, df))
    return [estimate - critical * standard_error, estimate + critical * standard_error]


def _false_adopt(decision: dict[str, Any], temperature_effect: float, margin: float) -> bool:
    true_benefit = -float(temperature_effect)
    if true_benefit >= margin:
        return False
    if decision.get("interaction_matters"):
        labels = [item["label"] for item in decision["by_thickness"].values()]
    else:
        labels = [decision["average"]["label"]]
    return "adopt" in labels


def _flat_false_adopt(
    interval: list[float] | None,
    temperature_effect: float,
    margin: float,
    improvement: str,
) -> bool:
    if interval is None or -float(temperature_effect) >= margin:
        return False
    benefit = _benefit_interval(interval, improvement)
    return benefit is not None and benefit[0] >= margin


def _shell(
    seed: int,
    measure: str,
    outcome_unit: str | None,
    practical_margin: float | None,
    improvement: str | None,
    block: str,
    cycle_factor: str,
    panel_factor: str,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    return {
        "intent": "split_plot",
        "seed": int(seed),
        "measure": measure,
        "outcome_unit": outcome_unit,
        "practical_margin": None if practical_margin is None else float(practical_margin),
        "improvement": improvement,
        "block": block,
        "cycle_factor": cycle_factor,
        "panel_factor": panel_factor,
        "rules": list(provenance.get("rules") or []),
        "unattributed": list(provenance.get("unattributed") or []),
        "constraints": dict(provenance.get("constraints") or {}),
        "blocked_runs": [],
        "run_sheet": [],
        "reserved_sheet": [],
        "readings": [],
    }


def _refuse(
    shell: dict[str, Any],
    status: str,
    summary: str,
    *,
    minimum: dict[str, int] | None = None,
    shortfall_days: int | None = None,
) -> dict[str, Any]:
    study = dict(shell)
    study["status"] = status
    study["manager"] = {
        "effects_estimable": False,
        "summary": summary,
        "minimum": minimum,
        "shortfall_days": shortfall_days,
    }
    return _jsonable(study)


def _randomized_rows(
    params: list[dict[str, Any]],
    held: list[dict[str, Any]],
    cycle_level: dict[str, Any],
    panel_level: dict[str, Any],
    *,
    block: str,
    days: int,
    committed_days: int,
    seed: int,
    measure: str,
    outcome_unit: str | None,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    names = [str(param["name"]) for param in params]
    units = {str(param["name"]): str(param.get("unit") or "") for param in params}
    held_settings = {str(item["name"]): float(item["value"]) for item in held}
    cycle_name = str(cycle_level["name"])
    panel_name = str(panel_level["name"])
    experimental_unit = {cycle_name: "cycle", panel_name: "panel"}
    experimental_unit.update({name: "held" for name in held_settings})
    rows = []
    panel_number = 0
    cycle_number = 0
    for day_index in range(1, days + 1):
        cycle_values = [float(cycle_level["tested_low"]), float(cycle_level["tested_high"])]
        rng.shuffle(cycle_values)
        for cycle_order, cycle_value in enumerate(cycle_values, start=1):
            cycle_number += 1
            panel_values = [float(panel_level["tested_low"]), float(panel_level["tested_high"])]
            rng.shuffle(panel_values)
            for position, panel_value in enumerate(panel_values, start=1):
                panel_number += 1
                raw = dict(held_settings)
                raw[cycle_name] = cycle_value
                raw[panel_name] = panel_value
                settings = _snap_row(params, names, raw)
                rows.append(
                    {
                        "panel_id": f"P{panel_number:02d}",
                        "day_id": f"D{day_index}",
                        "cycle_id": f"C{cycle_number:02d}",
                        "block": block,
                        "run_order": panel_number,
                        "cycle_order_within_day": cycle_order,
                        "position_within_cycle": position,
                        "role": "panel",
                        "stage": "initial" if day_index <= committed_days else "reserve",
                        "purpose": None,
                        "replaces": None,
                        "settings": settings,
                        "units": units,
                        "experimental_unit": dict(experimental_unit),
                        "measure": measure,
                        "outcome_unit": outcome_unit,
                        "outcome": None,
                    }
                )
    return rows


def _snap_row(params: list[dict[str, Any]], names: list[str], raw: dict[str, float]) -> dict[str, float]:
    vector = np.array([float(raw[name]) for name in names], dtype=float)
    snapped = snap_numeric(vector, params)
    return {name: float(snapped[index]) for index, name in enumerate(names)}


def _complete_days(
    study: dict[str, Any],
    cycle: dict[str, Any],
    panel: dict[str, Any],
) -> list[dict[str, Any]]:
    means = _panel_means(study)
    by_day: dict[str, dict[str, Any]] = {}
    for row in study.get("run_sheet") or []:
        outcome = means.get(row["panel_id"])
        if outcome is None:
            continue
        day = by_day.setdefault(
            row["day_id"],
            {"day_id": row["day_id"], "stage": row["stage"], "purpose": row.get("purpose"), "cells": {}},
        )
        key = (row["settings"][cycle["name"]], row["settings"][panel["name"]])
        day["cells"].setdefault(key, []).append(outcome)
    complete = []
    for day in by_day.values():
        cells = {}
        for key, values in day["cells"].items():
            cells[key] = float(np.mean(values))
        if not _full_square(cells, cycle, panel):
            continue
        contrasts = _cell_contrasts(cells, cycle["high"], cycle["low"], panel["high"], panel["low"])
        complete.append({**day, **contrasts})
    return complete


def _full_square(cells: dict[tuple[Any, Any], float], cycle: dict[str, Any], panel: dict[str, Any]) -> bool:
    needed = (
        (cycle["high"], panel["high"]),
        (cycle["high"], panel["low"]),
        (cycle["low"], panel["high"]),
        (cycle["low"], panel["low"]),
    )
    return all(any(_same(left, key[0]) and _same(right, key[1]) for key in cells) for left, right in needed)


def _cell_contrasts(
    cells: dict[tuple[Any, Any], float],
    high_cycle: Any,
    low_cycle: Any,
    high_panel: Any,
    low_panel: Any,
) -> dict[str, float]:
    def value(cycle_level: Any, panel_level: Any) -> float:
        for key, outcome in cells.items():
            if _same(key[0], cycle_level) and _same(key[1], panel_level):
                return float(outcome)
        raise KeyError((cycle_level, panel_level))

    high_thick = value(high_cycle, high_panel)
    high_thin = value(high_cycle, low_panel)
    low_thick = value(low_cycle, high_panel)
    low_thin = value(low_cycle, low_panel)
    temperature_at_high = high_thick - low_thick
    temperature_at_low = high_thin - low_thin
    thickness_at_high = high_thick - high_thin
    thickness_at_low = low_thick - low_thin
    return {
        "temperature": (temperature_at_high + temperature_at_low) / 2.0,
        "thickness": (thickness_at_high + thickness_at_low) / 2.0,
        "interaction": thickness_at_high - thickness_at_low,
        "temperature_at_high_panel": temperature_at_high,
        "temperature_at_low_panel": temperature_at_low,
    }


def _contrast_block(
    days: list[dict[str, Any]],
    cycle: dict[str, Any],
    panel: dict[str, Any],
    unit: str | None,
) -> dict[str, Any]:
    if not days:
        empty = _empty_contrast(cycle, panel, unit)
        return {"blocks": 0, "df": None, "contrasts": empty}
    temperature = _mean_interval([float(day["temperature"]) for day in days], unit)
    thickness = _mean_interval([float(day["thickness"]) for day in days], unit)
    interaction = _mean_interval([float(day["interaction"]) for day in days], unit)
    at_high = _mean_interval([float(day["temperature_at_high_panel"]) for day in days], unit)
    at_low = _mean_interval([float(day["temperature_at_low_panel"]) for day in days], unit)
    return {
        "blocks": len(days),
        "df": None if len(days) < 2 else len(days) - 1,
        "contrasts": {
            "temperature": {
                **temperature,
                "label": (
                    f"{_level_text(cycle['high'])} minus {_level_text(cycle['low'])} cycle mean, "
                    "averaged over panel levels"
                ),
                "sign": "high cycle minus low cycle",
            },
            "thickness": {
                **thickness,
                "label": (
                    f"{_level_text(panel['high'])} minus {_level_text(panel['low'])}, "
                    "averaged over the two cycle levels"
                ),
                "sign": "high panel level minus low panel level",
            },
            "interaction": {
                **interaction,
                "label": "Difference of the two panel-level differences",
                "sign": "difference of differences",
            },
            "temperature_at_panel_level": {
                _level_text(panel["high"]): {**at_high, "sign": "high cycle minus low cycle at the high panel level"},
                _level_text(panel["low"]): {**at_low, "sign": "high cycle minus low cycle at the low panel level"},
            },
        },
    }


def _contrast_block_from_rows(rows: list[dict[str, float]], unit: str) -> dict[str, Any]:
    cycle = {"name": "cycle", "high": "high", "low": "low", "unit": ""}
    panel = {"name": "panel", "high": "high", "low": "low", "unit": ""}
    return _contrast_block(rows, cycle, panel, unit)


def _empty_contrast(cycle: dict[str, Any], panel: dict[str, Any], unit: str | None) -> dict[str, Any]:
    blank = {"estimate": None, "standard_error": None, "df": None, "interval": None, "unit": unit}
    return {
        "temperature": {**blank, "label": "high cycle minus low cycle", "sign": "high cycle minus low cycle"},
        "thickness": {**blank, "label": "high panel level minus low panel level", "sign": "high minus low"},
        "interaction": {
            **blank,
            "label": "Difference of the two panel-level differences",
            "sign": "difference of differences",
        },
        "temperature_at_panel_level": {
            _level_text(panel["high"]): dict(blank),
            _level_text(panel["low"]): dict(blank),
        },
    }


def _mean_interval(values: list[float], unit: str | None) -> dict[str, Any]:
    estimate = float(np.mean(values))
    df = len(values) - 1
    if df <= 0:
        return {"estimate": estimate, "standard_error": None, "df": 0, "interval": None, "unit": unit}
    standard_error = float(np.std(np.asarray(values, dtype=float), ddof=1) / np.sqrt(len(values)))
    critical = float(student_t.ppf(0.975, df))
    half = critical * standard_error
    return {
        "estimate": estimate,
        "standard_error": standard_error,
        "df": df,
        "interval": [estimate - half, estimate + half],
        "unit": unit,
    }


def _operating_decision(study: dict[str, Any], contrasts: dict[str, Any]) -> dict[str, Any]:
    rule = study.get("decision_rule")
    margin = study.get("practical_margin")
    improvement = str(study.get("improvement") or "")
    temperature = contrasts["contrasts"]["temperature"]
    interaction = contrasts["contrasts"]["interaction"]
    by_level = contrasts["contrasts"]["temperature_at_panel_level"]
    if margin is None or contrasts["df"] is None:
        return {
            "rule": rule,
            "interaction_matters": None,
            "average": {"label": "uncertainty_unavailable", "benefit": None, "interval": None},
            "by_thickness": {},
            "summary": "The between-block interval is not available, so this study does not recommend a change.",
        }
    interaction_interval = interaction.get("interval")
    matters = interaction_interval is not None and not _inside_margin(interaction_interval, float(margin))
    average = _benefit_decision(temperature.get("interval"), improvement, float(margin))
    by_thickness = {
        level: _benefit_decision(item.get("interval"), improvement, float(margin)) for level, item in by_level.items()
    }
    if matters:
        summary = "The panel factor changes the cycle-factor effect. Judge each panel level on its own interval."
    else:
        summary = f"The average cycle-factor contrast is {average['label']} on the stored margin."
    return {
        "rule": rule,
        "interaction_matters": matters,
        "average": average,
        "by_thickness": by_thickness,
        "summary": summary,
    }


def _benefit_decision(interval: list[float] | None, improvement: str, margin: float) -> dict[str, Any]:
    benefit = _benefit_interval(interval, improvement)
    if benefit is None:
        return {"label": "uncertainty_unavailable", "benefit": None, "interval": None}
    low, high = benefit
    if low >= margin:
        label = "adopt"
    elif high <= -margin:
        label = "reject"
    elif low > -margin and high < margin:
        label = "negligible"
    else:
        label = "inconclusive"
    return {"label": label, "benefit": float(np.mean(benefit)), "interval": benefit}


def _benefit_interval(interval: list[float] | None, improvement: str) -> list[float] | None:
    if interval is None:
        return None
    low, high = float(interval[0]), float(interval[1])
    if improvement == "decrease":
        return [-high, -low]
    return [low, high]


def _inside_margin(interval: list[float], margin: float) -> bool:
    return float(interval[0]) > -margin and float(interval[1]) < margin


def _separate_day(
    days: list[dict[str, Any]],
    cycle: dict[str, Any],
    panel: dict[str, Any],
    study: dict[str, Any],
) -> dict[str, Any] | None:
    if not days:
        return None
    day = days[0]
    protocol = study.get("confirmation_protocol") or {}
    margin = study.get("practical_margin")
    improvement = str(study.get("improvement") or "")
    checks = {}
    for key, estimate in (
        ("high_panel", day["temperature_at_high_panel"]),
        ("low_panel", day["temperature_at_low_panel"]),
    ):
        benefit = -float(estimate) if improvement == "decrease" else float(estimate)
        if margin is None:
            verdict = "no_margin"
        elif benefit >= float(margin):
            verdict = "confirms"
        elif benefit < 0.0:
            verdict = "overturns"
        else:
            verdict = "weakens"
        checks[key] = {"estimate": float(estimate), "benefit": benefit, "verdict": verdict}
    return {
        "day_id": day["day_id"],
        "independent_contrasts": 1,
        "standard_error": None,
        "reason": "One reserved day is one contrast. It does not add a between-day standard error.",
        "protocol": protocol,
        "temperature": float(day["temperature"]),
        "thickness": float(day["thickness"]),
        "interaction": float(day["interaction"]),
        "checks": checks,
        "levels": {
            "cycle": {key: cycle[key] for key in ("low", "high")},
            "panel": {key: panel[key] for key in ("low", "high")},
        },
    }


def _excluded_days(study: dict[str, Any], complete_ids: set[str]) -> list[dict[str, Any]]:
    measured = {str(reading["panel_id"]) for reading in study.get("readings") or []}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in study.get("run_sheet") or []:
        if row["stage"] == "reserve" and not study.get("reserve_spent"):
            continue
        grouped.setdefault(row["day_id"], []).append(row)
    excluded = []
    for day_id, rows in grouped.items():
        if day_id in complete_ids:
            continue
        if not any(row["panel_id"] in measured for row in rows):
            continue
        excluded.append(
            {
                "day_id": day_id,
                "reason": "This day is not a complete two-cycle block.",
                "contrasts_dropped": ["temperature", "thickness", "interaction"],
            }
        )
    return excluded


def _panel_means(study: dict[str, Any]) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for reading in study.get("readings") or []:
        grouped.setdefault(str(reading["panel_id"]), []).append(float(reading["outcome"]))
    return {panel_id: float(np.mean(values)) for panel_id, values in grouped.items()}


def _write_panel_means(study: dict[str, Any]) -> None:
    means = _panel_means(study)
    for row in study.get("run_sheet") or []:
        if row["panel_id"] in means:
            row["outcome"] = means[row["panel_id"]]


def _decision_rule(
    improvement: str,
    margin: float,
    unit: str | None,
    cycle_factor: str,
    panel_factor: str,
) -> str:
    direction = "shorter" if improvement == "decrease" else "larger"
    outcome = unit or "outcome units"
    return (
        f"Adopt the higher {cycle_factor} at a stated {panel_factor} only when the lower 95% bound "
        f"on the {direction} change is at least {margin:g} {outcome}. "
        f"An interval lying entirely inside ±{margin:g} {outcome} is negligible. "
        "An interval that contains both a change of that size and a smaller or opposite change is inconclusive. "
        "A repeated instrument reading on one panel does not add a day or a cycle. "
        "This rule is stored before the outcomes are read."
    )


def _manager(
    committed: list[dict[str, Any]],
    reserved: list[dict[str, Any]],
    cycle_factor: str,
    panel_factor: str,
    block: str,
    committed_days: int,
) -> dict[str, Any]:
    return {
        "effects_estimable": True,
        "committed_days": committed_days,
        "reserved_days": len({row["day_id"] for row in reserved}),
        "committed_cycles": len({row["cycle_id"] for row in committed}),
        "reserved_cycles": len({row["cycle_id"] for row in reserved}),
        "committed_panels": len(committed),
        "reserved_panels": len(reserved),
        "block": block,
        "cycle_factor": cycle_factor,
        "panel_factor": panel_factor,
        "pure_error_df": committed_days - 1,
        "summary": "",
    }


def _budgets(committed_days: int, reserved_days: int) -> dict[str, dict[str, int]]:
    return {
        "days": {"budget": committed_days + reserved_days, "committed": committed_days, "reserved": reserved_days},
        "cycles": {
            "budget": (committed_days + reserved_days) * 2,
            "committed": committed_days * 2,
            "reserved": reserved_days * 2,
        },
        "panels": {
            "budget": (committed_days + reserved_days) * 4,
            "committed": committed_days * 4,
            "reserved": reserved_days * 4,
        },
    }


def _public_ends(level: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": level["name"],
        "unit": level["unit"],
        "low": float(level["tested_low"]),
        "high": float(level["tested_high"]),
    }


def _binomial_se(proportion: float, n_studies: int) -> float:
    return float(np.sqrt(proportion * (1.0 - proportion) / n_studies))


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, str) or isinstance(right, str):
        return str(left) == str(right)
    return abs(float(left) - float(right)) <= 1e-8


def _level_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return f"{float(value):g}"


def _setting_text(settings: dict[str, float]) -> str:
    return ", ".join(f"{name}={value:g}" for name, value in settings.items())


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float):
        return float(value)
    return value
