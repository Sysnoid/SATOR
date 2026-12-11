"""Caller body for a sealed forecast.

The service assigns the outcome, the forecast id, the digest, the clock, and
the commit order. This module does not invent a value or a booked setting.
"""

from __future__ import annotations

import copy
from typing import Any


class ForecastInputError(ValueError):
    """The caller omitted a required forecast field or sent a boolean as a number."""


def forecast_body(
    *,
    expected_revision: int,
    plan_id: str,
    run_id: str,
    booked_settings: dict[str, Any],
    context: dict[str, Any],
    content: dict[str, Any],
) -> dict[str, Any]:
    """Return the caller body. The service copies the outcome from the booked run."""
    if not isinstance(context, dict):
        raise ForecastInputError("context must be an object")
    settings = copy.deepcopy(booked_settings)
    if not isinstance(settings, dict):
        raise ForecastInputError("booked_settings must name the planned factors")
    for name, value in settings.items():
        if isinstance(value, bool):
            raise ForecastInputError(f"booked_settings.{name} must be a finite number")
    stored = copy.deepcopy(content)
    if not isinstance(stored, dict) or "value" not in stored or isinstance(stored.get("value"), bool):
        raise ForecastInputError("content.value must be a finite number")
    unit = stored.get("unit")
    if not isinstance(unit, str) or not unit.strip():
        raise ForecastInputError("content.unit is required")
    return {
        "expected_revision": expected_revision,
        "plan_id": plan_id,
        "run_id": run_id,
        "booked_settings": settings,
        "context": copy.deepcopy(context),
        "content": stored,
    }


def forecast_query(*, plan_id: str | None = None, run_id: str | None = None) -> dict[str, str] | None:
    """Project-scoped filters. Omit a filter the caller did not set."""
    query: dict[str, str] = {}
    if plan_id is not None:
        query["plan_id"] = plan_id
    if run_id is not None:
        query["run_id"] = run_id
    return query or None
