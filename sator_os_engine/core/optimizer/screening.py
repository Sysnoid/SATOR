"""Two-level factorial screening for a lab that has no observations yet.

The comparison metric below is the screening claim. It is fixed here so a
later look at the numbers cannot choose a different score.
"""

from __future__ import annotations

import random
from itertools import combinations
from typing import Any

import numpy as np

from .design import initial_design
from .project import is_feasible
from .space import snap_numeric
from .utils import resolve_seed

SCREENING_COMPARISON_METRIC = "factorial_contrast_rmse"
SCREENING_COMPARISON_DEFINITION = (
    "Root-mean-square error of the least-squares coefficients for the coded "
    "main effects and interactions, intercept excluded, against the known "
    "coefficients. Both designs use those same columns. The reported value is "
    "the mean over independent noise realizations. Rank is the rank of that "
    "model matrix. Repeatability is the pure-error degrees of freedom from "
    "identical physical rows."
)
CONTRAST_SUPPORT_RULE = (
    "A low-to-high effect is detectable when its absolute value exceeds its "
    "pure-error standard error. That comparison is a screening heuristic, not "
    "a sized test. In ±1 coding the low-to-high effect is twice the fitted "
    "coefficient, and the standard error is reported on that same scale. "
    "Curvature is the centre mean minus the factorial prediction at the "
    "physical centre. It does not name the curved factor."
)
ACTIONABLE_RULE = (
    "The practical margin is a low-to-high change in outcome units. A detectable "
    "effect is actionable when its absolute low-to-high value is at least that "
    "margin. The margin is stored on the plan before the coefficients are read. "
    "Without it, no effect is called actionable. Curvature is compared with the "
    "same margin in outcome units and still does not name the curved factor."
)
_RULE_META = {"source", "scope", "unit", "name", "settings"}


def screening_design(
    params: list[dict[str, Any]],
    n: int,
    *,
    seed: int | None = None,
    centre_replicates: int = 3,
    reserve: int = 0,
    measure: str | None = None,
    outcome_unit: str | None = None,
    hold_fixed: list[str] | None = None,
    forbidden: list[dict[str, Any]] | None = None,
    sum_constraints: list[dict[str, Any]] | None = None,
    ratio_constraints: list[dict[str, Any]] | None = None,
    max_nonzero: int | None = None,
    min_dose: float | None = None,
    references: list[dict[str, Any]] | None = None,
    endpoint_source: str | None = None,
    endpoint_scope: str | None = None,
    practical_margin: float | None = None,
) -> dict[str, Any]:
    """Plan a full two-level factorial, or explain why that plan cannot be run.

    ``n`` is the slot budget. It counts every physical repeat and every slot
    left open. Corners that are forbidden or outside a ratio are left unused.
    They are not projected onto a nearby legal point.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if reserve < 0 or reserve > n:
        raise ValueError("reserve cannot exceed n")
    if centre_replicates < 0:
        raise ValueError("centre_replicates must be >= 0")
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
    blocked = _mixture_block(
        n,
        resolved,
        measure_text,
        outcome_unit,
        sum_constraints=sum_constraints,
        max_nonzero=max_nonzero,
        min_dose=min_dose,
        provenance=provenance,
    )
    if blocked is not None:
        return blocked

    screened, held, categorical = _classify(params, list(hold_fixed or []))
    if categorical:
        names = ", ".join(str(param.get("name")) for param in categorical)
        summary = (
            f"This screening method is for two or three independent continuous factors. "
            f"Categorical factor {names} is outside it. The existing coverage option is intent space_filling."
        )
        return _empty(
            "incompatible",
            n,
            resolved,
            measure_text,
            outcome_unit,
            summary,
            limits=[summary],
            provenance=provenance,
        )
    if len(screened) not in {2, 3}:
        summary = (
            f"This screening method builds a full factorial for two or three continuous factors "
            f"and this request has {len(screened)}. "
            "Hold factors fixed at their centres until two or three remain, or use intent space_filling "
            "for coverage."
        )
        return _empty(
            "incompatible",
            n,
            resolved,
            measure_text,
            outcome_unit,
            summary,
            limits=[summary],
            narrower_questions=_hold_questions(screened, centre_replicates, n - reserve),
            provenance=provenance,
        )

    levels = [_levels_for(param, params, index) for index, param in enumerate(params) if param in screened]
    collapsed = [level for level in levels if level["tested_low"] == level["tested_high"]]
    centre_lost = [
        level
        for level in levels
        if centre_replicates > 0 and level["tested_centre"] in {level["tested_low"], level["tested_high"]}
    ]
    if collapsed or centre_lost:
        names = ", ".join(level["name"] for level in collapsed or centre_lost)
        summary = (
            f"Factor {names} collapses after the declared resolution is applied, so the corner "
            "and centre levels are not all realizable. The factorial contrasts are not estimable."
        )
        return _empty(
            "levels_collapsed",
            n,
            resolved,
            measure_text,
            outcome_unit,
            summary,
            coding=levels,
            limits=[summary],
            provenance=provenance,
        )

    corners = _corner_rows(levels)
    minimum = (2 ** len(levels)) + centre_replicates
    physical_budget = n - reserve
    if physical_budget < minimum:
        shortfall = minimum - physical_budget
        questions = _budget_questions(levels, centre_replicates, physical_budget)
        summary = (
            f"The budget has {physical_budget} physical slots and this plan needs {minimum} "
            f"({2 ** len(levels)} corners and {centre_replicates} centre repeats). "
            f"The shortfall is {shortfall}. "
            + (questions[0]["question"] if questions else "Fewer factors or fewer centre repeats would fit.")
        )
        manager = _base_manager(
            n,
            summary,
            effects_estimable=False,
            minimum_runs=minimum,
            shortfall=shortfall,
            narrower_questions=questions,
            limits=[summary],
        )
        manager["physical_budget"] = physical_budget
        return _package(
            "insufficient_budget",
            resolved,
            measure_text,
            outcome_unit,
            manager,
            coding=levels,
            parameter_names=[str(param["name"]) for param in params],
            provenance=provenance,
        )

    sheet = _ordered_sheet(
        corners,
        levels,
        held,
        params,
        centre_replicates,
        resolved,
        measure_text,
        outcome_unit,
    )
    blocked_rows = _blocked_final_rows(sheet, params, forbidden or [], ratio_constraints)
    if blocked_rows:
        shown = "; ".join(
            f"{item['role']} {_setting_text(item['settings'])} is {item['reason']}" for item in blocked_rows[:4]
        )
        summary = (
            f"The final physical recipe is not legal. {shown}. "
            "Those runs are not executable, and this plan makes no estimability claim from them."
        )
        return _empty(
            "infeasible_corner",
            n,
            resolved,
            measure_text,
            outcome_unit,
            summary,
            coding=levels,
            limits=[summary],
            provenance=provenance,
            blocked_runs=blocked_rows,
        )
    return _finished_plan(
        sheet,
        levels,
        params,
        n,
        reserve,
        minimum,
        resolved,
        measure_text,
        outcome_unit,
        hard=[level["name"] for level in levels if level["hard_to_change"]],
        held=held,
        provenance=provenance,
    )


def observations_from_sheet(plan: dict[str, Any]) -> dict[str, list[list[float]]]:
    """Convert a filled run sheet into ``dataset.X`` and ``dataset.Y`` rows."""
    sheet = list(plan.get("run_sheet") or [])
    if not sheet:
        raise ValueError("the run sheet has no committed runs")
    if any(row.get("outcome") is None for row in sheet):
        raise ValueError("every committed run needs an outcome")
    names = list(plan.get("parameter_names") or [])
    if not names:
        raise ValueError("the plan has no parameter names")
    return {
        "X": [[float(row["settings"][name]) for name in names] for row in sheet],
        "Y": [[float(row["outcome"])] for row in sheet],
    }


def contrast_report(plan: dict[str, Any], outcomes: list[float]) -> dict[str, Any]:
    """Fit the corner contrasts and the residual at the physical centre.

    A treatment list that still needs blocking has no independent cycles.
    That report makes no estimability claim.
    """
    if plan.get("status") == "needs_blocking":
        return _unclaimed_contrast(
            plan,
            "This treatment list has no record of independent cycles. "
            "Panel-level contrasts are not estimable until the cycles are scheduled.",
        )
    sheet = list(plan.get("run_sheet") or [])
    if len(outcomes) != len(sheet):
        raise ValueError("outcomes must cover every committed run")
    names = [str(level["name"]) for level in plan.get("coding") or [] if not level.get("held")]
    levels = {str(level["name"]): level for level in plan.get("coding") or [] if not level.get("held")}
    corner_rows = [(row, float(value)) for row, value in zip(sheet, outcomes, strict=True) if row["role"] == "corner"]
    centre_rows = [(row, float(value)) for row, value in zip(sheet, outcomes, strict=True) if row["role"] == "centre"]
    corner_coded = np.array([_physical_code(row, names, levels) for row, _value in corner_rows], dtype=float)
    labels, corner_matrix = _factorial_matrix(corner_coded, names)
    corner_values = [value for _row, value in corner_rows]
    coefficients = _fit_coefficients(labels, corner_matrix, np.asarray(corner_values, dtype=float))
    centre_values = [value for _row, value in centre_rows]
    curvature = None
    if corner_rows and centre_rows:
        fitted, *_ = np.linalg.lstsq(corner_matrix, np.asarray(corner_values, dtype=float), rcond=None)
        centre_coded = np.array([_physical_code(row, names, levels) for row, _value in centre_rows], dtype=float)
        _labels, centre_matrix = _factorial_matrix(centre_coded, names)
        predicted = centre_matrix @ fitted
        curvature = float(np.mean(centre_values) - np.mean(predicted))
    pure_error_df = max(len(centre_values) - 1, 0) if len(centre_values) > 1 else 0
    supported, coefficient_se = _supported_terms(labels, corner_matrix, coefficients, centre_values, pure_error_df)
    effect_se = None if coefficient_se is None else float(coefficient_se) * 2.0
    effects = {name: float(value) * 2.0 for name, value in coefficients.items()}
    weight_ss = None
    if corner_rows and centre_rows:
        weight_ss = _prediction_weight_ss(corner_matrix, centre_matrix)
    curvature_se = _curvature_standard_error(centre_values, weight_ss, pure_error_df)
    curvature_detectable = curvature is not None and curvature_se is not None and abs(curvature) > curvature_se + 1e-8
    margin = plan.get("practical_margin")
    actionable: list[str] = []
    curvature_actionable = False
    if margin is not None:
        actionable = [name for name in supported if abs(effects[name]) >= float(margin)]
        curvature_actionable = bool(curvature_detectable and curvature is not None and abs(curvature) >= float(margin))
    midpoint = all(_is_geometric_midpoint(level) for level in levels.values())
    return {
        "support_rule": CONTRAST_SUPPORT_RULE,
        "actionable_rule": ACTIONABLE_RULE,
        "effect_scale": "low_to_high",
        "coefficients": coefficients,
        "effects": effects,
        "supported": supported,
        "actionable": actionable,
        "standard_error": coefficient_se,
        "effect_standard_error": effect_se,
        "pure_error_df": pure_error_df,
        "practical_margin": None if margin is None else float(margin),
        "curvature": curvature,
        "curvature_standard_error": curvature_se,
        "curvature_actionable": curvature_actionable,
        "curvature_identifies_factor": False,
        "geometric_midpoint": midpoint,
        "curvature_method": "centre minus the factorial prediction at the physical centre",
        "estimable": True,
        "reason": None,
    }


def curvature_follow_up(plan: dict[str, Any]) -> dict[str, Any]:
    """One feasible extra level on each screened factor, with the others at the centre.

    A reserved slot that cannot hold the batch is reported as additional slots.
    A midpoint that breaks a forbidden setting or a ratio is not proposed.
    """
    coding = [level for level in plan.get("coding") or [] if not level.get("held")]
    held = list(plan.get("held_factors") or [])
    params = list(plan.get("parameters") or [])
    constraints = plan.get("constraints") or {}
    forbidden = list(constraints.get("forbidden") or [])
    ratios = list(constraints.get("ratio_constraints") or [])
    base = {str(level["name"]): float(level["tested_centre"]) for level in coding}
    base.update({str(item["name"]): float(item["value"]) for item in held})
    committed = [row.get("settings") or {} for row in plan.get("run_sheet") or []]
    runs = [_follow_up_run(level, params, base, forbidden, ratios, committed) for level in coding]
    executable = [row for row in runs if row["feasible"]]
    reserve = int((plan.get("manager") or {}).get("reserved") or 0)
    return {
        "goal": "locate_curvature",
        "minimum_runs": len(coding),
        "reserve": reserve,
        "additional_slots": max(0, len(executable) - reserve),
        "reason": (
            "The centre residual does not name the curved factor. "
            f"This batch needs {len(coding)} feasible {'run' if len(coding) == 1 else 'runs'} "
            f"and the plan has {reserve} open {'slot' if reserve == 1 else 'slots'}."
        ),
        "runs": runs,
    }


def compare_screening_designs(
    params: list[dict[str, Any]],
    *,
    budget: int,
    reserve: int,
    centre_replicates: int,
    seed: int,
    coefficients: dict[str, float],
    noise_sd: float,
    n_realizations: int,
    realization_seed: int,
) -> dict[str, Any]:
    """Compare factorial screening with Sobol on the predeclared contrast error.

    Both arms use the same number of physical runs and the same reserve. The
    response is synthetic. The metric is ``SCREENING_COMPARISON_METRIC``.
    """
    if n_realizations < 1:
        raise ValueError("n_realizations must be at least 1")
    plan = screening_design(
        params,
        budget,
        seed=seed,
        centre_replicates=centre_replicates,
        reserve=reserve,
    )
    if plan["status"] != "ready":
        raise ValueError(plan["manager"]["summary"])
    names = [str(level["name"]) for level in plan["coding"]]
    factorial_coded = np.array(
        [[float(row["coded"][name]) for name in names] for row in plan["run_sheet"]],
        dtype=float,
    )
    factorial_labels, factorial_matrix = _factorial_matrix(factorial_coded, names)
    truth = _truth_vector(factorial_labels, coefficients)
    sobol = initial_design(params, len(plan["run_sheet"]), seed=seed)
    sobol_coded = _linear_coding(np.asarray(sobol["X"], dtype=float), plan["coding"])
    sobol_labels, sobol_matrix = _factorial_matrix(sobol_coded, names)
    if sobol_labels != factorial_labels:
        raise ValueError("the two designs were scored on different columns")
    factorial_physical = [
        [float(row["settings"][name]) for name in plan["parameter_names"]] for row in plan["run_sheet"]
    ]
    rng = np.random.default_rng(realization_seed)
    factorial_error = _mean_contrast_rmse(factorial_matrix, truth, noise_sd, n_realizations, rng)
    sobol_error = _mean_contrast_rmse(sobol_matrix, truth, noise_sd, n_realizations, rng)
    return {
        "metric": SCREENING_COMPARISON_METRIC,
        "metric_definition": SCREENING_COMPARISON_DEFINITION,
        "origin": "synthetic",
        "n_realizations": int(n_realizations),
        "noise_sd": float(noise_sd),
        "factorial": _arm_report(
            factorial_error,
            factorial_matrix,
            factorial_physical,
            len(plan["run_sheet"]),
            reserve,
        ),
        "sobol": _arm_report(
            sobol_error,
            sobol_matrix,
            sobol["X"],
            len(sobol["X"]),
            reserve,
        ),
    }


def _arm_report(
    mean_rmse: float | None,
    matrix: np.ndarray,
    rows: list[list[float]],
    physical_runs: int,
    reserve: int,
) -> dict[str, Any]:
    return {
        "mean_rmse": mean_rmse,
        "model_rank": int(np.linalg.matrix_rank(matrix, tol=1e-8)),
        "model_columns": int(matrix.shape[1]),
        "pure_error_df": _pure_error_df(rows),
        "physical_runs": int(physical_runs),
        "reserve": int(reserve),
    }


def _mean_contrast_rmse(
    matrix: np.ndarray,
    truth: np.ndarray,
    noise_sd: float,
    n_realizations: int,
    rng: np.random.Generator,
) -> float | None:
    rank = int(np.linalg.matrix_rank(matrix, tol=1e-8))
    if rank < matrix.shape[1]:
        return None
    mean = matrix @ np.concatenate([np.zeros(1), truth])
    scores = []
    for _ in range(n_realizations):
        observed = mean + rng.normal(0.0, noise_sd, size=matrix.shape[0])
        fitted, *_ = np.linalg.lstsq(matrix, observed, rcond=None)
        scores.append(float(np.sqrt(np.mean((fitted[1:] - truth) ** 2))))
    return float(np.mean(scores))


def _truth_vector(labels: list[str], coefficients: dict[str, float]) -> np.ndarray:
    unknown = sorted(set(coefficients) - set(labels[1:]))
    if unknown:
        raise ValueError(f"coefficients include terms that are not in the model: {unknown}")
    return np.array([float(coefficients.get(label, 0.0)) for label in labels[1:]], dtype=float)


def _linear_coding(rows: np.ndarray, coding: list[dict[str, Any]]) -> np.ndarray:
    coded = np.empty_like(rows, dtype=float)
    for index, level in enumerate(coding):
        span = float(level["tested_high"]) - float(level["tested_low"])
        if span == 0.0:
            raise ValueError(f"factor {level['name']} has no span to code")
        coded[:, index] = (rows[:, index] - float(level["tested_low"])) / span * 2.0 - 1.0
    return coded


def _finished_plan(
    sheet: list[dict[str, Any]],
    levels: list[dict[str, Any]],
    params: list[dict[str, Any]],
    n: int,
    reserve: int,
    minimum: int,
    seed: int,
    measure: str,
    outcome_unit: str | None,
    hard: list[str],
    held: list[dict[str, Any]],
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    names = [level["name"] for level in levels]
    coded = np.array([[float(row["coded"][name]) for name in names] for row in sheet], dtype=float)
    labels, matrix = _factorial_matrix(coded, names)
    curvature = np.array([1.0 if row["role"] == "centre" else 0.0 for row in sheet], dtype=float)
    declared = matrix
    declared_labels = list(labels)
    if np.any(curvature > 0.0) and np.any(curvature < 1.0):
        declared = np.column_stack([matrix, curvature])
        declared_labels = [*labels, "curvature"]
    rank = int(np.linalg.matrix_rank(declared, tol=1e-8))
    columns = int(declared.shape[1])
    pure_error_df = _pure_error_df([[float(row["settings"][str(param["name"])]) for param in params] for row in sheet])
    estimable = rank == columns and not hard
    effects = _effect_sentences(labels)
    if "curvature" in declared_labels:
        effects.append("One overall curvature contrast between the centre and the corners.")
    cannot = ["Which individual factor is curved. That needs a further level on each factor."]
    reserved = n - len(sheet)
    open_slots = "slot" if reserved == 1 else "slots"
    decisions = [
        "Which of these factors and interactions move the measured endpoint.",
        "Whether the two-level description is enough, or the next batch has to locate curvature.",
        f"What to put in the open {open_slots} after those results are in.",
    ]
    if hard:
        summary = (
            f"{', '.join(hard)} is hard to change. If several panels share that setting, "
            "the shared cycle is the experimental unit. Estimating the effect needs a split-plot "
            "or blocking design. This sheet is the treatment list only. The contrasts are not "
            "claimed as estimable."
        )
        status = "needs_blocking"
        estimable = False
    else:
        held_note = ""
        if held:
            held_note = " " + ", ".join(f"{item['name']} is held at {float(item['value']):g}" for item in held) + "."
        summary = (
            f"{len(sheet)} runs are committed and {reserved} of {n} slots stay open. "
            f"The panel is the experimental unit because each panel can take its own settings. "
            f"The corner contrasts estimate {', '.join(labels[1:])}. "
            f"The centre repeats supply {pure_error_df} pure-error degrees of freedom. "
            "The centre-to-corner contrast checks overall curvature and does not say which factor is curved. "
            f"The declared model has rank {rank} of {columns}.{held_note}"
        )
        status = "ready"
    manager = _base_manager(
        n,
        summary,
        effects_estimable=estimable,
        minimum_runs=minimum,
        shortfall=0,
        committed=len(sheet),
        reserved=reserved,
        pure_error_df=pure_error_df,
        model_rank=rank,
        model_columns=columns,
        model_terms=declared_labels,
        effects=effects,
        cannot_estimate=cannot,
        decisions=decisions,
        limits=[summary] if hard else [],
    )
    return _package(
        status,
        seed,
        measure,
        outcome_unit,
        manager,
        coding=levels,
        run_sheet=sheet,
        parameter_names=[str(param["name"]) for param in params],
        parameters=params,
        held_factors=[
            {"name": str(item["name"]), "value": float(item["value"]), "unit": str(item.get("unit") or "")}
            for item in held
        ],
        model_rank=rank,
        provenance=provenance,
    )


def _ordered_sheet(
    corners: list[dict[str, Any]],
    levels: list[dict[str, Any]],
    held: list[dict[str, Any]],
    params: list[dict[str, Any]],
    centre_replicates: int,
    seed: int,
    measure: str,
    outcome_unit: str | None,
) -> list[dict[str, Any]]:
    slots = _fill_slots(len(corners), centre_replicates, seed)
    centre_settings, centre_coded = _centre_settings(levels, held, params)
    rows: list[dict[str, Any]] = []
    centre_seen = 0
    for position, slot in enumerate(slots, start=1):
        if slot[0] == "centre":
            centre_seen += 1
            settings = centre_settings
            coded = centre_coded
            role = "centre"
            group = "centre"
            replicate_index = centre_seen
            replicate_count = centre_replicates
        else:
            corner = corners[int(slot[1])]
            settings = dict(corner["settings"])
            for item in held:
                settings[str(item["name"])] = float(item["value"])
            coded = dict(corner["coded"])
            role = "corner"
            group = ",".join(str(int(coded[level["name"]])) for level in levels)
            replicate_index = 1
            replicate_count = 1
        rows.append(
            {
                "run_id": f"R{position:02d}",
                "run_order": position,
                "role": role,
                "replicate_group": group,
                "replicate_index": replicate_index,
                "replicate_count": replicate_count,
                "settings": {str(param["name"]): float(settings[str(param["name"])]) for param in params},
                "units": {str(param["name"]): str(param.get("unit") or "") for param in params},
                "coded": coded,
                "measure": measure,
                "outcome_unit": outcome_unit,
                "outcome": None,
            }
        )
    return rows


def _fill_slots(n_corners: int, n_centres: int, seed: int) -> list[tuple[str, int]]:
    total = n_corners + n_centres
    slots: list[tuple[str, int] | None] = [None] * total
    for slot in _centre_slots(n_corners, n_centres):
        slots[slot] = ("centre", 0)
    order = list(range(n_corners))
    random.Random(seed).shuffle(order)
    cursor = 0
    for index in range(total):
        if slots[index] is None:
            slots[index] = ("corner", order[cursor])
            cursor += 1
    return [slot for slot in slots if slot is not None]


def _centre_slots(n_corners: int, n_centres: int) -> list[int]:
    if n_centres <= 0:
        return []
    total = n_corners + n_centres
    used: set[int] = set()
    slots = []
    for index in range(n_centres):
        position = int(round((index + 1) * (total + 1) / (n_centres + 1))) - 1
        position = min(max(position, 0), total - 1)
        while position in used and position < total - 1:
            position += 1
        while position in used and position > 0:
            position -= 1
        used.add(position)
        slots.append(position)
    return slots


def _centre_settings(
    levels: list[dict[str, Any]],
    held: list[dict[str, Any]],
    params: list[dict[str, Any]],
) -> tuple[dict[str, float], dict[str, int]]:
    settings = {str(param["name"]): float(param["min"]) for param in params}
    coded: dict[str, int] = {}
    for level in levels:
        settings[level["name"]] = float(level["tested_centre"])
        coded[level["name"]] = 0
    for item in held:
        settings[str(item["name"])] = float(item["value"])
    return settings, coded


def _corner_rows(levels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for index in range(2 ** len(levels)):
        codes = tuple(1 if (index >> bit) & 1 else -1 for bit in range(len(levels)))
        settings = {}
        coded = {}
        for bit, level in enumerate(levels):
            settings[level["name"]] = float(level["tested_high"] if codes[bit] > 0 else level["tested_low"])
            coded[level["name"]] = int(codes[bit])
        rows.append({"settings": settings, "coded": coded})
    return rows


def _blocked_final_rows(
    sheet: list[dict[str, Any]],
    params: list[dict[str, Any]],
    forbidden: list[dict[str, Any]],
    ratio_constraints: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    blocked = []
    seen: set[tuple[str, tuple[tuple[str, float], ...]]] = set()
    for row in sheet:
        settings = {str(key): float(value) for key, value in row["settings"].items()}
        reason = _setting_violation(settings, params, forbidden, ratio_constraints)
        if reason is None:
            continue
        key = (str(row["role"]), tuple(sorted((name, round(value, 8)) for name, value in settings.items())))
        if key in seen:
            continue
        seen.add(key)
        blocked.append({"role": row["role"], "settings": settings, "reason": reason})
    return blocked


def _setting_violation(
    settings: dict[str, float],
    params: list[dict[str, Any]],
    forbidden: list[dict[str, Any]],
    ratio_constraints: list[dict[str, Any]] | None,
) -> str | None:
    names = [str(param["name"]) for param in params]
    for param in params:
        name = str(param["name"])
        if name not in settings:
            return f"missing {name}"
        value = float(settings[name])
        if value < float(param["min"]) - 1e-8 or value > float(param["max"]) + 1e-8:
            return f"outside the declared bounds for {name}"
    if _matches_forbidden(settings, forbidden):
        return "a forbidden setting"
    if ratio_constraints:
        bounds = [(float(param["min"]), float(param["max"])) for param in params]
        vector = np.array([float(settings[name]) for name in names], dtype=float)
        if not is_feasible(vector, bounds, None, ratio_constraints):
            return "outside a declared ratio"
    return None


def _matches_forbidden(settings: dict[str, float], forbidden: list[dict[str, Any]]) -> bool:
    for rule in forbidden:
        declared = _forbidden_settings(rule)
        if not declared:
            continue
        matched = True
        for key, value in declared.items():
            if key not in settings or abs(float(settings[key]) - float(value)) > 1e-8:
                matched = False
                break
        if matched:
            return True
    return False


def _follow_up_run(
    level: dict[str, Any],
    params: list[dict[str, Any]],
    base: dict[str, float],
    forbidden: list[dict[str, Any]],
    ratios: list[dict[str, Any]],
    committed: list[dict[str, Any]],
) -> dict[str, Any]:
    name = str(level["name"])
    rejected: list[tuple[dict[str, float], str]] = []
    for raw in _follow_up_raw_levels(level):
        settings = _snapped_settings(params, base, name, raw, level)
        if abs(float(settings[name]) - float(level["tested_centre"])) <= 1e-8:
            continue
        if any(_same_settings(settings, existing) for existing in committed):
            continue
        reason = _setting_violation(settings, params, forbidden, ratios) if params else None
        if reason is not None:
            rejected.append((settings, reason))
            continue
        purpose = (
            f"Extra level of {name} with the other factors at their centres. "
            "Disagreement with the two-level prediction, beyond pure error, locates curvature here."
        )
        if rejected:
            shown, why = rejected[0]
            purpose = (
                f"The setting {_setting_text(shown)} is {why}. "
                f"This run uses {_setting_text(settings)} instead, with the other factors at their centres."
            )
        return {"varies": name, "feasible": True, "settings": settings, "purpose": purpose}
    if rejected:
        detail = "; ".join(f"{_setting_text(settings)} is {why}" for settings, why in rejected[:3])
        purpose = f"No feasible extra level of {name}. {detail}."
    else:
        purpose = f"No distinct extra level of {name} is available at the declared resolution."
    return {"varies": name, "feasible": False, "settings": None, "purpose": purpose}


def _follow_up_raw_levels(level: dict[str, Any]) -> list[float]:
    centre = float(level["tested_centre"])
    low = float(level["tested_low"])
    high = float(level["tested_high"])
    raws = [(centre + high) / 2.0, (centre + low) / 2.0]
    step = level.get("resolution")
    if step not in (None, 0, 0.0):
        raws.extend([centre + float(step), centre - float(step)])
    else:
        raws.extend([high, low])
    return raws


def _same_settings(left: dict[str, Any], right: dict[str, Any]) -> bool:
    keys = set(left) | set(right)
    return all(abs(float(left.get(key, 0.0)) - float(right.get(key, 0.0))) <= 1e-6 for key in keys)


def _physical_code(row: dict[str, Any], names: list[str], levels: dict[str, dict[str, Any]]) -> list[float]:
    coded = []
    for name in names:
        level = levels[name]
        span = float(level["tested_high"]) - float(level["tested_low"])
        physical = float(row["settings"][name])
        if span == 0.0:
            coded.append(0.0)
        else:
            coded.append((physical - float(level["tested_low"])) / span * 2.0 - 1.0)
    return coded


def _is_geometric_midpoint(level: dict[str, Any]) -> bool:
    midpoint = (float(level["tested_low"]) + float(level["tested_high"])) / 2.0
    return abs(float(level["tested_centre"]) - midpoint) <= 1e-8


def _forbidden_settings(rule: dict[str, Any]) -> dict[str, Any]:
    if isinstance(rule.get("settings"), dict):
        return dict(rule["settings"])
    return {key: value for key, value in rule.items() if key not in _RULE_META}


def _operational_rules(
    params: list[dict[str, Any]],
    measure: str,
    outcome_unit: str | None,
    forbidden: list[dict[str, Any]],
    references: list[dict[str, Any]],
    endpoint_source: str | None,
    endpoint_scope: str | None,
    practical_margin: float | None,
) -> dict[str, Any]:
    rules: list[dict[str, Any]] = []
    unattributed: list[dict[str, Any]] = []

    def keep(rule: dict[str, Any], *, unit_required: bool = True, extra_missing: list[str] | None = None) -> None:
        rules.append(rule)
        missing = _missing_fields(rule, unit_required=unit_required)
        for field in extra_missing or []:
            if field not in missing:
                missing.append(field)
        if missing:
            unattributed.append({"kind": rule["kind"], "applies_to": rule["applies_to"], "missing": missing})

    for param in params:
        name = str(param.get("name"))
        unit = _rule_text(param.get("unit"))
        source = _rule_text(param.get("source"))
        scope = _rule_text(param.get("scope"))
        low = float(param["min"]) if "min" in param else None
        high = float(param["max"]) if "max" in param else None
        keep(_rule("range", name, source, scope, unit, low=low, high=high))
        if param.get("hard_to_change"):
            keep(
                _rule(
                    "hard_to_change",
                    name,
                    _rule_text(param.get("change_source")) or source,
                    _rule_text(param.get("change_scope")) or scope,
                    unit,
                )
            )
    keep(_rule("endpoint", measure, _rule_text(endpoint_source), _rule_text(endpoint_scope), _rule_text(outcome_unit)))
    for item in forbidden:
        settings = {str(key): float(value) for key, value in _forbidden_settings(item).items()}
        keep(
            _rule(
                "forbidden",
                ", ".join(settings),
                _rule_text(item.get("source")),
                _rule_text(item.get("scope")),
                _rule_text(item.get("unit")),
                settings=settings,
            )
        )
    factor_units = {str(param.get("name")): _rule_text(param.get("unit")) for param in params}
    for reference in references:
        settings = {str(key): float(value) for key, value in dict(reference.get("settings") or {}).items()}
        ref_units = {key: factor_units.get(key) for key in settings}
        extra = []
        if not settings:
            extra.append("settings")
        if any(not ref_units[key] for key in settings):
            extra.append("unit")
        keep(
            _rule(
                "reference",
                str(reference.get("name") or "reference"),
                _rule_text(reference.get("source")),
                _rule_text(reference.get("scope")),
                None,
                settings=settings,
                units=ref_units,
                matches_runs=[],
            ),
            unit_required=False,
            extra_missing=extra,
        )
    margin = None if practical_margin is None else float(practical_margin)
    return {"rules": rules, "unattributed": unattributed, "practical_margin": margin}


def _rule(
    kind: str, applies_to: str, source: str | None, scope: str | None, unit: str | None, **extra: Any
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "kind": kind,
        "applies_to": applies_to,
        "source": source,
        "scope": scope,
        "unit": unit,
    }
    record.update(extra)
    return record


def _missing_fields(rule: dict[str, Any], *, unit_required: bool) -> list[str]:
    missing = []
    if not rule.get("source"):
        missing.append("source")
    if not rule.get("scope"):
        missing.append("scope")
    if unit_required and not rule.get("unit"):
        missing.append("unit")
    return missing


def _rule_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _annotate_references(rules: list[dict[str, Any]], sheet: list[dict[str, Any]]) -> list[dict[str, Any]]:
    annotated = []
    for rule in rules:
        copied = dict(rule)
        if copied.get("kind") == "reference":
            settings = dict(copied.get("settings") or {})
            copied["matches_runs"] = [
                row["run_id"]
                for row in sheet
                if settings
                and all(
                    abs(float(row["settings"].get(name, 1e9)) - float(value)) <= 1e-6
                    for name, value in settings.items()
                )
            ]
        annotated.append(copied)
    return annotated


def _unclaimed_contrast(plan: dict[str, Any], reason: str) -> dict[str, Any]:
    margin = plan.get("practical_margin")
    return {
        "support_rule": CONTRAST_SUPPORT_RULE,
        "actionable_rule": ACTIONABLE_RULE,
        "effect_scale": "low_to_high",
        "coefficients": {},
        "effects": {},
        "supported": [],
        "actionable": [],
        "standard_error": None,
        "effect_standard_error": None,
        "pure_error_df": 0,
        "practical_margin": None if margin is None else float(margin),
        "curvature": None,
        "curvature_standard_error": None,
        "curvature_actionable": False,
        "curvature_identifies_factor": False,
        "geometric_midpoint": None,
        "curvature_method": "centre minus the factorial prediction at the physical centre",
        "estimable": False,
        "reason": reason,
    }


def _prediction_weight_ss(corner_matrix: np.ndarray, centre_matrix: np.ndarray) -> float | None:
    """Sum of squared weights of the mean factorial prediction at the centres."""
    if corner_matrix.size == 0 or centre_matrix.size == 0:
        return None
    if int(np.linalg.matrix_rank(corner_matrix, tol=1e-8)) < int(corner_matrix.shape[1]):
        return None
    gram = corner_matrix.T @ corner_matrix
    try:
        solved = np.linalg.solve(gram, np.mean(centre_matrix, axis=0))
    except np.linalg.LinAlgError:
        return None
    weights = corner_matrix @ solved
    return float(np.dot(weights, weights))


def _curvature_standard_error(
    centre_values: list[float],
    weight_ss: float | None,
    pure_error_df: int,
) -> float | None:
    if pure_error_df <= 0 or len(centre_values) < 2 or weight_ss is None:
        return None
    variance = float(np.var(np.asarray(centre_values, dtype=float), ddof=1))
    return float(np.sqrt(variance * (1.0 / len(centre_values) + float(weight_ss))))


def _classify(
    params: list[dict[str, Any]],
    hold_fixed: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    held_names = set(hold_fixed)
    screened = []
    held = []
    categorical = []
    for index, param in enumerate(params):
        name = str(param.get("name"))
        if name in held_names:
            level = _levels_for(param, params, index)
            held.append({"name": name, "value": level["tested_centre"], "unit": level["unit"], "param": param})
            continue
        if param.get("type") == "categorical" or "choices" in param and "min" not in param:
            categorical.append(param)
            continue
        if param.get("type", "float") not in {"float", "int"}:
            categorical.append(param)
            continue
        screened.append(param)
    return screened, held, categorical


def _levels_for(param: dict[str, Any], params: list[dict[str, Any]], index: int) -> dict[str, Any]:
    low = float(param["min"])
    high = float(param["max"])
    return {
        "name": str(param["name"]),
        "unit": str(param.get("unit") or ""),
        "declared_low": low,
        "declared_high": high,
        "tested_low": _snap_at(params, index, low),
        "tested_centre": _snap_at(params, index, (low + high) / 2.0),
        "tested_high": _snap_at(params, index, high),
        "resolution": None if param.get("resolution") is None else float(param["resolution"]),
        "hard_to_change": bool(param.get("hard_to_change")),
        "held": False,
    }


def _snap_at(params: list[dict[str, Any]], index: int, value: float) -> float:
    row = np.array([float(param["min"]) for param in params], dtype=float)
    row[index] = float(value)
    return float(snap_numeric(row, params)[index])


def _mixture_block(
    n: int,
    seed: int,
    measure: str,
    outcome_unit: str | None,
    *,
    sum_constraints: list[dict[str, Any]] | None,
    max_nonzero: int | None,
    min_dose: float | None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    coupled = bool(sum_constraints) or max_nonzero is not None or (min_dose is not None and float(min_dose) > 0.0)
    if not coupled:
        return None
    summary = (
        "A sum, cardinality, or minimum-dose constraint couples the factors, so an independent "
        "factorial corner is not a legal recipe. Projecting that corner onto the feasible set would "
        "destroy its contrasts. The existing coverage option is intent space_filling."
    )
    return _empty(
        "incompatible",
        n,
        seed,
        measure,
        outcome_unit,
        summary,
        limits=[summary],
        provenance=provenance,
    )


def _budget_questions(
    levels: list[dict[str, Any]],
    centre_replicates: int,
    physical_budget: int,
) -> list[dict[str, Any]]:
    questions = _hold_questions(levels, centre_replicates, physical_budget)
    for replicates in range(centre_replicates - 1, -1, -1):
        need = (2 ** len(levels)) + replicates
        if need <= physical_budget:
            loses = (
                "the curvature check and pure-error estimate"
                if replicates < 2
                else "some pure-error degrees of freedom"
            )
            questions.append(
                {
                    "hold_fixed": [],
                    "centre_replicates": replicates,
                    "minimum_runs": need,
                    "shortfall": 0,
                    "fits": True,
                    "question": (
                        f"Keep every factor and use {replicates} centre repeats ({need} runs). That gives up {loses}."
                    ),
                }
            )
            break
    return questions


def _hold_questions(
    levels: list[dict[str, Any]],
    centre_replicates: int,
    physical_budget: int,
) -> list[dict[str, Any]]:
    questions = []
    if len(levels) <= 2:
        return questions
    for level in levels:
        remaining = [item["name"] for item in levels if item["name"] != level["name"]]
        need = (2 ** len(remaining)) + centre_replicates
        questions.append(
            {
                "hold_fixed": [level["name"]],
                "held_at": "centre",
                "minimum_runs": need,
                "shortfall": max(0, need - physical_budget),
                "fits": need <= physical_budget,
                "question": (
                    f"Hold {level['name']} at its centre and screen {' and '.join(remaining)}. "
                    f"Effects that involve {level['name']} are not estimated. "
                    f"That plan needs {need} physical runs."
                ),
            }
        )
    return questions


def _package(
    status: str,
    seed: int,
    measure: str,
    outcome_unit: str | None,
    manager: dict[str, Any],
    *,
    coding: list[dict[str, Any]] | None = None,
    run_sheet: list[dict[str, Any]] | None = None,
    parameter_names: list[str] | None = None,
    parameters: list[dict[str, Any]] | None = None,
    held_factors: list[dict[str, Any]] | None = None,
    model_rank: int | None = None,
    provenance: dict[str, Any] | None = None,
    blocked_runs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    sheet = list(run_sheet or [])
    names = list(parameter_names or [])
    candidates = [dict(row["settings"]) for row in sheet]
    coded_matrix = []
    if names:
        coded_matrix = [[float(row["settings"][name]) for name in names] for row in sheet]
    reserved_slots = [
        {"slot": len(sheet) + offset, "purpose": "follow-up", "run_id": None, "outcome": None}
        for offset in range(1, int(manager.get("reserved") or 0) + 1)
    ]
    return {
        "intent": "screening",
        "status": status,
        "candidates": candidates,
        "X": coded_matrix,
        "coding": [_public_level(level) for level in coding or []],
        "run_sheet": sheet,
        "reserved_slots": reserved_slots,
        "parameter_names": names,
        "parameters": [dict(param) for param in parameters or []],
        "held_factors": list(held_factors or []),
        "measure": measure,
        "outcome_unit": outcome_unit,
        "practical_margin": None if provenance is None else provenance.get("practical_margin"),
        "constraints": dict((provenance or {}).get("constraints") or {"forbidden": [], "ratio_constraints": []}),
        "blocked_runs": list(blocked_runs or []),
        "rules": _annotate_references(list((provenance or {}).get("rules") or []), sheet),
        "unattributed": list((provenance or {}).get("unattributed") or []),
        "manager": manager,
        "diagnostics": {
            "seed": int(seed),
            "n": len(sheet),
            "intent": "screening",
            "model_rank": model_rank if model_rank is not None else manager.get("model_rank"),
        },
    }


def _empty(
    status: str,
    n: int,
    seed: int,
    measure: str,
    outcome_unit: str | None,
    summary: str,
    *,
    coding: list[dict[str, Any]] | None = None,
    limits: list[str] | None = None,
    narrower_questions: list[dict[str, Any]] | None = None,
    provenance: dict[str, Any] | None = None,
    blocked_runs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    manager = _base_manager(
        n,
        summary,
        effects_estimable=False,
        limits=limits or [],
        narrower_questions=narrower_questions or [],
    )
    return _package(
        status,
        seed,
        measure,
        outcome_unit,
        manager,
        coding=coding,
        provenance=provenance,
        blocked_runs=blocked_runs,
    )


def _base_manager(n: int, summary: str, *, effects_estimable: bool, **extra: Any) -> dict[str, Any]:
    manager: dict[str, Any] = {
        "budget": int(n),
        "committed": 0,
        "reserved": 0,
        "effects_estimable": bool(effects_estimable),
        "minimum_runs": None,
        "shortfall": None,
        "pure_error_df": None,
        "model_rank": None,
        "model_columns": None,
        "model_terms": [],
        "effects": [],
        "cannot_estimate": [],
        "decisions": [],
        "narrower_questions": [],
        "limits": [],
        "summary": summary,
    }
    manager.update(extra)
    return manager


def _public_level(level: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": level["name"],
        "unit": level["unit"],
        "declared_low": level["declared_low"],
        "declared_high": level["declared_high"],
        "tested_low": level["tested_low"],
        "tested_centre": level["tested_centre"],
        "tested_high": level["tested_high"],
        "resolution": level["resolution"],
        "hard_to_change": level["hard_to_change"],
        "held": False,
    }


def _factorial_matrix(coded: np.ndarray, names: list[str]) -> tuple[list[str], np.ndarray]:
    n_rows, n_factors = coded.shape
    columns = [np.ones(n_rows)]
    labels = ["intercept"]
    for degree in range(1, n_factors + 1):
        for subset in combinations(range(n_factors), degree):
            column = np.ones(n_rows)
            for index in subset:
                column = column * coded[:, index]
            columns.append(column)
            labels.append("*".join(names[index] for index in subset))
    return labels, np.column_stack(columns)


def _fit_coefficients(labels: list[str], matrix: np.ndarray, outcomes: np.ndarray) -> dict[str, float]:
    fitted, *_ = np.linalg.lstsq(matrix, outcomes, rcond=None)
    return {label: float(fitted[index]) for index, label in enumerate(labels) if index > 0}


def _supported_terms(
    labels: list[str],
    matrix: np.ndarray,
    coefficients: dict[str, float],
    centre_values: list[float],
    pure_error_df: int,
) -> tuple[list[str], float | None]:
    if pure_error_df <= 0 or len(centre_values) < 2:
        return [], None
    variance = float(np.var(np.asarray(centre_values, dtype=float), ddof=1))
    supported = []
    errors = []
    for index, label in enumerate(labels):
        if index == 0:
            continue
        sum_squares = float(np.dot(matrix[:, index], matrix[:, index]))
        if sum_squares <= 0.0:
            continue
        standard_error = float(np.sqrt(variance / sum_squares))
        errors.append(standard_error)
        if abs(coefficients[label]) > standard_error + 1e-8:
            supported.append(label)
    standard_error = float(np.mean(errors)) if errors else None
    return supported, standard_error


def _effect_sentences(labels: list[str]) -> list[str]:
    sentences = []
    for label in labels[1:]:
        if "*" in label:
            sentences.append(f"Interaction {label}.")
        else:
            sentences.append(f"Main effect of {label}.")
    return sentences


def _pure_error_df(rows: list[list[float]]) -> int:
    groups: dict[tuple[float, ...], int] = {}
    for row in rows:
        key = tuple(round(float(value), 8) for value in row)
        groups[key] = groups.get(key, 0) + 1
    return int(sum(count - 1 for count in groups.values()))


def _setting_text(settings: dict[str, float]) -> str:
    return ", ".join(f"{name}={value:g}" for name, value in settings.items())


def _snapped_settings(
    params: list[dict[str, Any]],
    base: dict[str, float],
    vary_name: str,
    raw: float,
    level: dict[str, Any],
) -> dict[str, float]:
    if not params:
        settings = dict(base)
        settings[vary_name] = float(raw)
        return settings
    names = [str(param["name"]) for param in params]
    row = np.array([float(base[name]) for name in names], dtype=float)
    row[names.index(vary_name)] = float(raw)
    snapped = snap_numeric(row, params)
    value = float(snapped[names.index(vary_name)])
    centre = float(level["tested_centre"])
    high = float(level["tested_high"])
    if value == centre and high != centre:
        step = level["resolution"] if level["resolution"] not in (None, 0, 0.0) else (high - centre)
        row[names.index(vary_name)] = min(high, centre + float(step))
        snapped = snap_numeric(row, params)
    return {name: float(snapped[index]) for index, name in enumerate(names)}
