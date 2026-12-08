"""Fit on finished runs, predict from what is available, and score a later reveal.

The strength and cement callers stay in their example modules. This module
is the installed entry point, so both can be used in one process without
importing those modules under the same short names.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sator_os_engine.materials.loaders import hydration_curves, hydration_predict, strength_predict, strength_records

METHOD_VERSION = "1"
_STRENGTH_UNIT = "MPa"
_HEAT_UNIT = "J/g"
_STRENGTH_OPERATIONS = frozenset({"forecast", "retrospective"})
_STRENGTH_DOMAIN = "concrete-strength"
_HEAT_DOMAIN = "cement-heat"


@dataclass(frozen=True)
class Forecast:
    run_id: str
    operation: str
    forecast_origin: str
    last_observation_time: float | None
    last_observation_unit: str | None
    target: str
    horizon: str
    value: float | None
    unit: str | None
    method: str
    method_version: str
    training_identity: str
    support: str
    evidence: str
    uncertainty: float | None
    uncertainty_status: str
    outcome_status: str
    input_status: str
    score: float | None = None
    note: str = ""


@dataclass(frozen=True)
class Fit:
    method_version: str
    domain: str
    training_identity: str
    evidence: str
    seed: int
    rows: tuple[dict[str, Any], ...]


def save_strength_fit(path: Path, mixes: list[Any], evidence: str) -> Fit:
    rows = tuple(_mix_row(mix) for mix in mixes)
    return _save(path, _STRENGTH_DOMAIN, rows, evidence)


def save_cement_fit(path: Path, pastes: list[Any], evidence: str) -> Fit:
    rows = tuple(_paste_row(paste) for paste in pastes)
    return _save(path, _HEAT_DOMAIN, rows, evidence)


def load_fit(path: Path) -> Fit:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = tuple(payload["rows"])
    identity = _identity(rows)
    if payload["training_identity"] != identity:
        raise RuntimeError("the fit file does not match its training rows")
    return Fit(
        payload["method_version"],
        payload["domain"],
        identity,
        payload["evidence"],
        int(payload["seed"]),
        rows,
    )


def predict_strength(
    fit: Fit,
    query: Any,
    *,
    unit: str | None = _STRENGTH_UNIT,
    operation: str = "forecast",
    failed: bool = False,
    run_id: str | None = None,
) -> Forecast:
    if fit.domain != _STRENGTH_DOMAIN:
        raise RuntimeError(f"{fit.domain} is not a concrete-strength fit")
    if operation not in _STRENGTH_OPERATIONS:
        raise ValueError(f"operation {operation!r} is unsupported; use 'forecast' or 'retrospective'")
    blocked = _blocked(unit, _STRENGTH_UNIT, failed)
    records = strength_records()
    predict = strength_predict()
    mix = _as_mix(query, records)
    visible = _strip_future(mix, records) if operation == "forecast" else mix
    last_age = max(visible.ages(), default=None)
    base = _blank(
        run_id or _mix_id(mix),
        operation,
        "7 day",
        None if last_age is None else float(last_age),
        None if last_age is None else "day",
        "compressive strength",
        "28 day",
        _STRENGTH_UNIT,
        fit,
        "recipe only" if last_age is None else predict.forecast_group(visible),
    )
    if blocked is not None:
        return _replace(base, outcome_status=blocked, input_status=blocked)
    train = [_as_mix(row, records) for row in fit.rows]
    if operation == "retrospective":
        result = predict.predict_holdout(train, visible)
        chosen = "interpolation"
    else:
        result = predict.forecast_holdout(train, visible)
        chosen = "gp"
    method = _by_name(result, chosen)
    if method is None or method.strength_mpa is None:
        method = next((item for item in result.methods if item.strength_mpa is not None), None)
    if method is None:
        return _replace(base, method="unavailable", outcome_status="unknown", uncertainty_status="unavailable")
    uncertainty = _numeric_uncertainty(method)
    return _replace(
        base,
        value=method.strength_mpa,
        method=method.name,
        support=result.support,
        uncertainty=uncertainty,
        uncertainty_status="reported" if uncertainty is not None else "unavailable",
        note=_method_note(result),
        input_status="recipe only" if last_age is None else "available",
    )


def predict_heat(
    fit: Fit,
    query: Any,
    *,
    unit: str | None = _HEAT_UNIT,
    run_id: str | None = None,
) -> Forecast:
    if fit.domain != _HEAT_DOMAIN:
        raise RuntimeError(f"{fit.domain} is not a cement-heat fit")
    blocked = _blocked(unit, _HEAT_UNIT, False)
    curves = hydration_curves()
    predict = hydration_predict()
    paste = _as_paste(query, curves)
    base = _blank(
        run_id or paste.cement_id,
        "forecast",
        "8 h",
        None,
        "h",
        "released heat",
        "168 h",
        _HEAT_UNIT,
        fit,
        "empty prefix",
    )
    if blocked is not None:
        return _replace(base, outcome_status=blocked, input_status=blocked)
    try:
        view = paste.through(predict.WINDOW_H)
    except RuntimeError:
        return _replace(base, method="unavailable", outcome_status="unobserved", uncertainty_status="unavailable")
    train = [_as_paste(row, curves) for row in fit.rows]
    library = predict.fit_library(train)
    result = predict.predict_holdout(train, view, library)
    method = _by_name(result, "gp")
    uncertainty = None if method is None else _uncertainty(method.note)
    peak_state = "censored" if predict.main_peak(view) is None else "available"
    return _replace(
        base,
        last_observation_time=result.decision_age_h,
        value=None if method is None else method.heat_j_g,
        method="unavailable" if method is None else method.name,
        support=result.support,
        uncertainty=uncertainty,
        uncertainty_status="reported" if uncertainty is not None else "unavailable",
        outcome_status="unknown" if method is None or method.heat_j_g is None else "unobserved",
        input_status=peak_state,
        note="" if method is None else method.note,
    )


def attach_observation(forecast: Forecast, value: float | None, unit: str | None) -> Forecast:
    """Score a revealed measurement. The saved prediction value is not refit."""
    if unit is None or unit == "":
        return _replace(forecast, outcome_status="missing units", score=None)
    if unit != forecast.unit:
        return _replace(forecast, outcome_status="incompatible units", score=None)
    if value is None or forecast.value is None:
        return _replace(forecast, outcome_status="unobserved", score=None)
    if not math.isfinite(value) or not math.isfinite(forecast.value):
        return _replace(forecast, outcome_status="nonfinite observation", score=None)
    return _replace(forecast, outcome_status="observed", score=forecast.value - value)


def _save(path: Path, domain: str, rows: tuple[dict[str, Any], ...], evidence: str) -> Fit:
    identity = _identity(rows)
    fit = Fit(METHOD_VERSION, domain, identity, evidence, 0, rows)
    payload = {
        "method_version": fit.method_version,
        "domain": fit.domain,
        "training_identity": fit.training_identity,
        "evidence": fit.evidence,
        "seed": fit.seed,
        "rows": list(rows),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload), encoding="utf-8")
    return fit


def _identity(rows: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> str:
    encoded = json.dumps(list(rows), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _blank(
    run_id: str,
    operation: str,
    origin: str,
    last_time: float | None,
    last_unit: str | None,
    target: str,
    horizon: str,
    unit: str,
    fit: Fit,
    support: str,
) -> Forecast:
    return Forecast(
        run_id,
        operation,
        origin,
        last_time,
        last_unit,
        target,
        horizon,
        None,
        unit,
        "unavailable",
        fit.method_version,
        fit.training_identity,
        support,
        fit.evidence,
        None,
        "unavailable",
        "unobserved",
        support,
    )


def _blocked(unit: str | None, expected: str, failed: bool) -> str | None:
    if failed:
        return "failed"
    if unit is None or unit == "":
        return "missing units"
    if unit != expected:
        return "incompatible units"
    return None


def _replace(forecast: Forecast, **changes: Any) -> Forecast:
    data = forecast.__dict__.copy()
    data.update(changes)
    return Forecast(**data)


def _residual_note(result: Any) -> str:
    parts = []
    for method in result.methods:
        value = getattr(method, "strength_mpa", None)
        if value is None:
            value = getattr(method, "heat_j_g", None)
        text = "n/a" if value is None else f"{value:.3f}"
        parts.append(f"{method.name} {text}")
    return "; ".join(parts)


def _method_note(result: Any) -> str:
    return _residual_note(result)


def _by_name(result: Any, name: str) -> Any:
    for method in result.methods:
        if method.name == name:
            return method
    return None


def _numeric_uncertainty(method: Any) -> float | None:
    value = getattr(method, "uncertainty_mpa", None)
    if value is not None:
        return float(value)
    return _uncertainty(getattr(method, "note", ""))


def _uncertainty(note: str) -> float | None:
    match = re.search(r"sd ([0-9]+(?:\.[0-9]+)?)", note)
    if match is None:
        return None
    return float(match.group(1))


def _mix_row(mix: Any) -> dict[str, Any]:
    breaks = []
    for age, values in mix.strengths_by_age:
        breaks.append({"age": _whole_day(age), "values": [float(value) for value in values]})
    return {"ingredients": [float(value) for value in mix.ingredients], "breaks": breaks}


def _paste_row(paste: Any) -> dict[str, Any]:
    return {
        "cement_id": paste.cement_id,
        "filename": paste.filename,
        "name": paste.name,
        "family": paste.family,
        "blaine_m2_kg": float(paste.blaine_m2_kg),
        "water_binder": float(paste.water_binder),
        "time_h": [float(value) for value in paste.time_h],
        "flow_w_g": [float(value) for value in paste.flow_w_g],
        "heat_j_g": [float(value) for value in paste.heat_j_g],
    }


def _as_mix(payload: Any, records: Any) -> Any:
    if hasattr(payload, "ingredients") and hasattr(payload, "strengths_by_age"):
        ingredients = tuple(float(value) for value in payload.ingredients)
        stored = payload.strengths_by_age
    else:
        ingredients = tuple(float(value) for value in payload["ingredients"])
        stored = [(item["age"], tuple(float(value) for value in item["values"])) for item in payload.get("breaks", [])]
    breaks = tuple((_whole_day(age), tuple(float(value) for value in values)) for age, values in stored)
    return records.Mix(ingredients, breaks)


def _whole_day(age: Any) -> int:
    if isinstance(age, bool):
        raise ValueError(f"age {age!r} is not a whole number of days")
    try:
        number = float(age)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"age {age!r} is not a whole number of days") from exc
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError(f"age {number} is not a whole number of days")
    return int(number)


def _strip_future(mix: Any, records: Any) -> Any:
    kept = tuple((age, values) for age, values in mix.strengths_by_age if age <= 7)
    return records.Mix(mix.ingredients, kept)


def _as_paste(payload: Any, curves: Any) -> Any:
    if hasattr(payload, "time_h") and hasattr(payload, "heat_j_g"):
        return payload
    return curves.Paste(
        str(payload["cement_id"]),
        str(payload["filename"]),
        str(payload["name"]),
        str(payload["family"]),
        float(payload["blaine_m2_kg"]),
        float(payload["water_binder"]),
        np.asarray(payload["time_h"], dtype=float),
        np.asarray(payload["flow_w_g"], dtype=float),
        np.asarray(payload["heat_j_g"], dtype=float),
    )


def _mix_id(mix: Any) -> str:
    joined = ",".join(f"{value:.4f}" for value in mix.ingredients)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:12]
