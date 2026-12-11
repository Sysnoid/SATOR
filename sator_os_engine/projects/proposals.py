"""Build one optimizer problem from a saved plan, its measurements, and its pending runs."""

from __future__ import annotations

import json
import math
from typing import Any

from ..core.models.optimize import OptimizeRequest
from .errors import ProjectError

BECOMES_PENDING = (
    "A proposed run is not pending and has not started. "
    "It enters the pending queue only when a later booking inserts a bookable run."
)


def build_problem(
    *,
    design: dict[str, Any],
    seed: int | None,
    observations: list[dict[str, Any]],
    pending: list[dict[str, Any]],
    objectives: dict[str, Any],
    optimization_config: dict[str, Any] | None,
) -> OptimizeRequest:
    """Return the existing optimizer request, or name the configuration that is missing."""
    if not isinstance(objectives, dict) or len(objectives) != 1:
        raise ProjectError(
            422,
            {"missing": ["objectives"], "reason": "name the single measured outcome"},
        )
    objective = next(iter(objectives))
    parameters = _parameters(design)
    names = [str(parameter["name"]) for parameter in parameters]
    matched = [row for row in observations if row.get("measured_name") == objective]
    if not matched:
        seen = sorted({str(row.get("measured_name")) for row in observations})
        raise ProjectError(
            422,
            {
                "missing": ["objectives"],
                "observed_measures": seen,
                "reason": "no observation records this objective",
            },
        )
    dataset: dict[str, Any] = {
        "X": [_vector(row["actual_settings"], names, "measured settings") for row in matched],
        "Y": [[row["measured_value"]] for row in matched],
        "fresh_setting": True,
    }
    if pending:
        dataset["pending_X"] = [_vector(row["settings"], names, "pending settings") for row in pending]
    config = dict(optimization_config) if optimization_config else _default_config(seed)
    _apply_saved_restrictions(config, design)
    _pin_held(config, parameters, design)
    try:
        return OptimizeRequest.model_validate(
            {
                "dataset": dataset,
                "search_space": {"parameters": parameters},
                "objectives": objectives,
                "optimization_config": config,
            }
        )
    except ValueError as exc:
        raise ProjectError(422, {"missing": ["optimization_config"], "reason": str(exc)}) from exc


def measurement_deviations(
    problem: OptimizeRequest,
    observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Name measured rows that break the saved region. Those rows still enter the fit."""
    objective = next(iter(problem.objectives))
    flagged = []
    for row in observations:
        if row.get("measured_name") != objective:
            continue
        violations = _check_settings(row.get("actual_settings"), problem)
        if violations:
            flagged.append({"run_id": row.get("run_id"), "violations": violations})
    return flagged


def empty_proposal_detail(optimized: dict[str, Any]) -> dict[str, Any]:
    """Refusal for an optimizer result that contains no recipe.

    ``available`` is included only when an enumerated grid established the count.
    """
    diagnostics = optimized.get("diagnostics")
    report = diagnostics.get("physical_occupancy") if isinstance(diagnostics, dict) else None
    if not isinstance(report, dict):
        report = optimized.get("physical_occupancy")
    if not isinstance(report, dict):
        report = {}
    enumerated = report.get("grid_enumerated") is True
    status = report.get("status")
    if status == "exhausted" and enumerated:
        detail: dict[str, Any] = {
            "reason": "saved region is exhausted",
            "exhaustive": True,
            "available": _count(report.get("free_feasible")),
        }
        if isinstance(report.get("feasible_grid"), int):
            detail["feasible"] = report["feasible_grid"]
        if isinstance(report.get("occupied"), int):
            detail["occupied"] = report["occupied"]
        return detail
    if report and (status == "unresolved" or not enumerated):
        return {
            "reason": "search did not find a legal run",
            "exhaustive": False,
            "found": _count(report.get("returned_new")),
        }
    return {"reason": "optimizer returned no candidate"}


def _count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return value


def untried_candidates(
    problem: OptimizeRequest,
    predictions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reject a feasible occupied setting. Leave a free setting to the optimizer.

    A saved project sets ``dataset.fresh_setting``. One-shot optimizer requests
    omit it and stay unchanged. An empty prediction list is returned as-is so
    the optimizer report still distinguishes exhaustion from an inconclusive
    search. This function does not invent a replacement candidate. A point that
    is also a planned replicate or physically infeasible is kept so that check
    reports its own reason.
    """
    if problem.dataset.get("fresh_setting") is not True or not predictions:
        return predictions
    params = list(problem.search_space["parameters"])
    occupied = _occupied_keys(problem, params)
    kept: list[dict[str, Any]] = []
    occupied_settings: list[dict[str, Any]] = []
    for prediction in predictions:
        settings = prediction.get("candidate")
        if not isinstance(settings, dict):
            continue
        if _on_grid(settings, params) and _point_key(settings, params) in occupied:
            if prediction.get("planned_replicate") is True or _infeasible_prediction(prediction, problem):
                kept.append(prediction)
            else:
                occupied_settings.append(_plain_settings(settings))
            continue
        kept.append(prediction)
    if kept:
        return kept
    if occupied_settings:
        raise ProjectError(
            422,
            {"reason": "optimizer returned an occupied setting", "settings": occupied_settings},
        )
    return []


def _infeasible_prediction(prediction: dict[str, Any], problem: OptimizeRequest) -> bool:
    """Return whether this prediction would be refused as physically infeasible."""
    if prediction.get("candidate_feasible") is False:
        return True
    settings = prediction.get("candidate")
    return isinstance(settings, dict) and bool(_check_settings(settings, problem))


def _occupied_keys(problem: OptimizeRequest, params: list[dict[str, Any]]) -> set[tuple[Any, ...]]:
    names = [str(param["name"]) for param in params]
    keys = set()
    rows = list(problem.dataset.get("X") or [])
    rows.extend(problem.dataset.get("pending_X") or [])
    for row in rows:
        settings = row if isinstance(row, dict) else {name: row[index] for index, name in enumerate(names)}
        keys.add(_point_key(settings, params))
    return keys


def _on_grid(settings: dict[str, Any], params: list[dict[str, Any]]) -> bool:
    from ..core.optimizer.design import resolution_value

    for param in params:
        snapped = resolution_value(float(settings[str(param["name"])]), param)
        if snapped is None:
            continue
        step = abs(float(param.get("resolution") or 0.0))
        if abs(float(settings[str(param["name"])]) - snapped) > max(step * 1e-6, 1e-15):
            return False
    return True


def _point_key(settings: dict[str, Any], params: list[dict[str, Any]]) -> tuple[Any, ...]:
    from ..core.optimizer.design import resolution_value

    key = []
    for param in params:
        value = float(settings[str(param["name"])])
        snapped = resolution_value(value, param)
        if snapped is None:
            key.append(round(value, 8))
            continue
        step = abs(float(param.get("resolution") or 0.0))
        if abs(value - snapped) > max(step * 1e-6, 1e-15):
            key.append(("off", round(value, 8)))
        else:
            key.append(snapped)
    return tuple(key)


def same_setting(
    parameters: list[dict[str, Any]],
    left: dict[str, Any],
    right: dict[str, Any],
) -> bool:
    """Return whether two saved settings are the same physical point."""
    if set(left) != set(right):
        return False
    return _point_key(left, parameters) == _point_key(right, parameters)


def proposal_candidates(
    predictions: list[dict[str, Any]],
    problem: OptimizeRequest,
) -> list[dict[str, Any]]:
    """Keep feasible new recipes. Drop the control well and any extra replicate copy."""
    chosen = []
    rejected = []
    for prediction in predictions:
        if prediction.get("control") is True or _replicate(prediction) != 1:
            continue
        if prediction.get("planned_replicate") is True:
            raise ProjectError(
                422,
                {"reason": "optimizer returned a planned replicate", "settings": prediction.get("candidate")},
            )
        if prediction.get("candidate_feasible") is False:
            rejected.append(
                {
                    "settings": _plain_settings(prediction.get("candidate") or {}),
                    "violations": ["candidate_feasible is false"],
                }
            )
            continue
        settings = prediction.get("candidate")
        if not isinstance(settings, dict):
            continue
        violations = _check_settings(settings, problem)
        if violations:
            rejected.append({"settings": _plain_settings(settings), "violations": violations})
            continue
        plain = _plain_settings(settings)
        chosen.append(
            {
                "settings": plain,
                "predicted_objectives": _objective_predictions(prediction, len(problem.objectives), plain),
            }
        )
    if rejected:
        raise ProjectError(
            422,
            {"reason": "optimizer returned an infeasible candidate", "violations": rejected},
        )
    if not chosen:
        raise ProjectError(422, {"reason": "optimizer returned no candidate"})
    return chosen


def _parameters(design: dict[str, Any]) -> list[dict[str, Any]]:
    space = design.get("search_space") if isinstance(design, dict) else None
    parameters = space.get("parameters") if isinstance(space, dict) else None
    if not isinstance(parameters, list) or not parameters:
        raise ProjectError(
            422,
            {"missing": ["search_space.parameters"], "reason": "the saved plan has no factor bounds"},
        )
    copied = [dict(parameter) for parameter in parameters if isinstance(parameter, dict)]
    if len(copied) != len(parameters):
        raise ProjectError(
            422,
            {"missing": ["search_space.parameters"], "reason": "the saved plan has no factor bounds"},
        )
    return copied


def _pin_held(config: dict[str, Any], parameters: list[dict[str, Any]], design: dict[str, Any]) -> None:
    held = design.get("hold_fixed")
    if held is None or held == []:
        return
    if not isinstance(held, list):
        raise ProjectError(
            422,
            {
                "unsupported": ["hold_fixed"],
                "reason": "the saved plan uses a restriction the optimizer cannot enforce",
            },
        )
    names = {str(parameter.get("name")) for parameter in parameters}
    unknown = [str(name) for name in held if str(name) not in names]
    if unknown:
        raise ProjectError(
            422,
            {"missing": unknown, "reason": "hold_fixed names are not in the search space"},
        )
    held_names = {str(name) for name in held}
    categorical = [
        str(parameter.get("name"))
        for parameter in parameters
        if str(parameter.get("name")) in held_names and str(parameter.get("type", "float")) == "categorical"
    ]
    if categorical:
        raise ProjectError(
            422,
            {
                "unsupported": ["hold_fixed"],
                "reason": "the saved plan uses a restriction the optimizer cannot enforce",
            },
        )
    import numpy as np

    from ..core.optimizer.space import snap_numeric

    row = np.array([float(parameter["min"]) for parameter in parameters], dtype=float)
    for index, parameter in enumerate(parameters):
        if str(parameter.get("name")) not in held_names:
            continue
        row[index] = (float(parameter["min"]) + float(parameter["max"])) / 2.0
    snapped = snap_numeric(row, parameters)
    pins = [
        {"indices": [index], "target_sum": float(snapped[index])}
        for index, parameter in enumerate(parameters)
        if str(parameter.get("name")) in held_names
    ]
    config["sum_constraints"] = list(config.get("sum_constraints") or []) + pins


def _apply_saved_restrictions(config: dict[str, Any], design: dict[str, Any]) -> None:
    unsupported = _unsupported(design)
    if unsupported:
        raise ProjectError(
            422,
            {
                "unsupported": unsupported,
                "reason": "the saved plan uses a restriction the optimizer cannot enforce",
            },
        )
    saved_sum = _constraint_list(design, "sum_constraints")
    saved_ratio = _constraint_list(design, "ratio_constraints")
    saved_rules = _ingredient_rules(design)
    conflicts = []
    if "sum_constraints" in config and not _same(config.get("sum_constraints") or [], saved_sum):
        conflicts.append("sum_constraints")
    if "ratio_constraints" in config and not _same(config.get("ratio_constraints") or [], saved_ratio):
        conflicts.append("ratio_constraints")
    if "ingredient_rules" in config and not _same(config.get("ingredient_rules") or {}, saved_rules):
        conflicts.append("ingredient_rules")
    if conflicts:
        raise ProjectError(
            422,
            {"reason": "constraint override conflicts with the saved plan", "conflicts": conflicts},
        )
    if saved_sum:
        config["sum_constraints"] = saved_sum
    if saved_ratio:
        config["ratio_constraints"] = saved_ratio
    if saved_rules:
        config["ingredient_rules"] = saved_rules


def _unsupported(design: dict[str, Any]) -> list[str]:
    forbidden = design.get("forbidden")
    if isinstance(forbidden, list) and forbidden:
        return ["forbidden"]
    if forbidden not in (None, []):
        return ["forbidden"]
    return []


def _constraint_list(design: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = design.get(key)
    if value is None or value == []:
        return []
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise ProjectError(
            422,
            {
                "unsupported": [key],
                "reason": "the saved plan uses a restriction the optimizer cannot enforce",
            },
        )
    copied = json.loads(json.dumps(value))
    return copied if isinstance(copied, list) else []


def _ingredient_rules(design: dict[str, Any]) -> dict[str, Any]:
    rules: dict[str, Any] = {}
    if design.get("max_nonzero") is not None:
        rules["max_nonzero"] = design["max_nonzero"]
    if design.get("min_dose") is not None:
        rules["min_dose"] = design["min_dose"]
    return rules


def _same(left: object, right: object) -> bool:
    return json.dumps(left, sort_keys=True, separators=(",", ":")) == json.dumps(
        right, sort_keys=True, separators=(",", ":")
    )


def _vector(settings: object, names: list[str], kind: str) -> list[Any]:
    if not isinstance(settings, dict):
        raise ProjectError(422, {"missing": names, "reason": f"{kind} are missing a factor"})
    missing = [name for name in names if name not in settings]
    if missing:
        raise ProjectError(422, {"missing": missing, "reason": f"{kind} are missing a factor"})
    return [settings[name] for name in names]


def _default_config(seed: int | None) -> dict[str, Any]:
    return {
        "batch_size": 1,
        "seed": 0 if seed is None else seed,
        "acquisition": "qei",
        "algorithm": "qei",
        "model": "gp",
        "route": "direct",
        "mode": "throughput",
        "advanced": {"num_restarts": 2, "raw_samples": 8, "acq_maxiter": 8},
    }


def _replicate(prediction: dict[str, Any]) -> int:
    try:
        return int(prediction.get("replicate", 1))
    except (TypeError, ValueError):
        return 1


def _check_settings(settings: object, problem: OptimizeRequest) -> list[str]:
    params = list(problem.search_space["parameters"])
    config = problem.optimization_config
    if not isinstance(settings, dict):
        return ["settings are missing"]
    missing = [str(param["name"]) for param in params if str(param["name"]) not in settings]
    if missing:
        return [f"missing {name}" for name in missing]
    try:
        values = [_as_number(settings, param) for param in params]
    except ValueError as exc:
        return [str(exc)]
    from ..core.optimizer.project import feasibility_violations

    messages = feasibility_violations(
        values,
        _bounds(params),
        list(config.sum_constraints or []),
        list(config.ratio_constraints or []),
    )
    messages.extend(
        _cardinality_messages(
            values,
            params,
            list(config.sum_constraints or []),
            dict(config.ingredient_rules or {}),
        )
    )
    messages.extend(_off_grid(values, params))
    return messages


def _as_number(settings: dict[str, Any], param: dict[str, Any]) -> float:
    name = str(param["name"])
    value = settings[name]
    if str(param.get("type", "float")) == "categorical":
        choices = [str(choice) for choice in param.get("choices") or []]
        if isinstance(value, bool):
            raise ValueError(f"{name} is not a level")
        if isinstance(value, int) and 0 <= int(value) < len(choices):
            return float(int(value))
        if str(value) not in choices:
            raise ValueError(f"{name} value {value!r} is not a level")
        return float(choices.index(str(value)))
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is not a number") from exc
    return number


def _off_grid(values: list[float], params: list[dict[str, Any]]) -> list[str]:
    from ..core.optimizer.design import resolution_value

    messages = []
    for index, param in enumerate(params):
        snapped = resolution_value(float(values[index]), param)
        if snapped is None:
            continue
        step = abs(float(param.get("resolution") or 0.0))
        if abs(float(values[index]) - snapped) > max(step * 1e-6, 1e-15):
            messages.append(f"{param['name']} {values[index]} is off the resolution grid")
    return messages


def _bounds(params: list[dict[str, Any]]) -> list[tuple[float, float]]:
    bounds = []
    for param in params:
        if str(param.get("type", "float")) == "categorical":
            count = max(len(param.get("choices") or []), 1)
            bounds.append((0.0, float(count - 1)))
        else:
            bounds.append((float(param["min"]), float(param["max"])))
    return bounds


def _cardinality_messages(
    values: list[float],
    params: list[dict[str, Any]],
    sums: list[dict[str, Any]],
    rules: dict[str, Any],
) -> list[str]:
    max_nonzero = rules.get("max_nonzero")
    min_dose = rules.get("min_dose")
    if max_nonzero is None and min_dose is None:
        return []
    if sums:
        groups = [[int(index) for index in group.get("indices", [])] for group in sums]
    else:
        groups = [
            [
                index
                for index, param in enumerate(params)
                if str(param.get("type", "float")) == "float" and float(param.get("min", 0.0)) <= 0.0
            ]
        ]
    messages = []
    for indices in groups:
        usable = [index for index in indices if 0 <= index < len(values)]
        positive = [index for index in usable if values[index] > 1e-12]
        if max_nonzero is not None and len(positive) > int(max_nonzero):
            messages.append(f"cardinality {len(positive)} exceeds max_nonzero {int(max_nonzero)}")
        if min_dose is None:
            continue
        floor = float(min_dose)
        for index in usable:
            if 1e-12 < values[index] < floor - 1e-6:
                messages.append(f"dose x[{index}] is {values[index]:.6g}, minimum {floor}")
    return messages


def _plain_settings(settings: dict[str, Any]) -> dict[str, Any]:
    plain: dict[str, Any] = {}
    for name, value in settings.items():
        if isinstance(value, bool):
            plain[name] = value
        elif isinstance(value, int):
            plain[name] = int(value)
        elif isinstance(value, float):
            plain[name] = float(value)
        else:
            try:
                plain[name] = float(value)
            except (TypeError, ValueError):
                plain[name] = value
    return plain


def _objective_predictions(prediction: dict[str, Any], expected: int, settings: dict[str, Any]) -> list[float]:
    """Require one finite number for each requested objective.

    A stored draft from an older workspace is not read through this check.
    """
    if "objectives" not in prediction or not isinstance(prediction.get("objectives"), (list, tuple)):
        raise ProjectError(422, _incomplete_prediction(settings, expected, None, False))
    raw = prediction["objectives"]
    numbers: list[float] = []
    finite = True
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            finite = False
            break
        number = float(value)
        if not math.isfinite(number):
            finite = False
            break
        numbers.append(number)
    if not finite or len(raw) != expected:
        raise ProjectError(
            422,
            _incomplete_prediction(settings, expected, len(raw), finite and len(raw) > 0),
        )
    return numbers


def _incomplete_prediction(
    settings: dict[str, Any],
    expected: int,
    found: int | None,
    finite: bool,
) -> dict[str, Any]:
    return {
        "reason": "optimizer returned an incomplete prediction",
        "settings": settings,
        "expected": expected,
        "found": found,
        "finite": finite,
    }
