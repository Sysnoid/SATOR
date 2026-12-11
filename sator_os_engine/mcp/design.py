"""Planning input advertised to an MCP host.

The envelope matches ``DesignRequest``: the same wire names, aliases, and defaults.
The saved-plan tool publishes screening and split_plot. Omitting intent still
sends screening. The one-shot route keeps its space_filling default. The bytes
sent to the service stay the caller's JSON, plus screening when intent was omitted.
"""

from __future__ import annotations

import copy
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from sator_os_engine.core.models.design import DesignRequest


class ScreeningFactor(BaseModel):
    """One factor. Float and int factors use min, max, and unit. A categorical factor uses choices."""

    model_config = ConfigDict(extra="forbid")

    name: str
    type: Literal["float", "int", "categorical"] = "float"
    min: float | None = Field(default=None, description="Lower bound for a float or int factor.")
    max: float | None = Field(default=None, description="Upper bound for a float or int factor.")
    unit: str | None = Field(default=None, description="Unit shown to the lab, such as % or C.")
    resolution: float | None = Field(
        default=None, gt=0, description="Smallest practical step. Omit to use the raw bounds."
    )
    choices: list[str] | None = Field(default=None, description="Levels for a categorical factor.")
    hard_to_change: bool | None = Field(
        default=None,
        description="True when this factor stays fixed for a whole cycle and the sheet needs blocking.",
    )
    source: str | None = None
    scope: str | None = None


class ScreeningSpace(BaseModel):
    """Factors the first screen may set. The key on the wire is ``parameters``."""

    model_config = ConfigDict(extra="forbid")

    parameters: list[ScreeningFactor] = Field(min_length=1)


class PlanDesign(BaseModel):
    """Saved-plan body. Defaults are the ``DesignRequest`` defaults, including ``intent=space_filling``.

    A project plan stores ``intent=screening`` or ``intent=split_plot``. ``space_filling`` remains
    the model default so an omitted intent is visible rather than silently rewritten.
    """

    model_config = ConfigDict(extra="forbid")

    search_space: ScreeningSpace
    n: int = Field(8, ge=1, le=64, description="Run budget, including centre repeats and reserve slots.")
    seed: int | None = None
    sum_constraints: list[dict[str, Any]] | None = None
    ratio_constraints: list[dict[str, Any]] | None = None
    max_nonzero: int | None = Field(default=None, ge=1)
    min_dose: float | None = Field(default=None, ge=0)
    intent: Literal["space_filling", "screening", "split_plot"] = "space_filling"
    centre_replicates: int = Field(3, ge=0, le=16)
    reserve: int = Field(
        0, ge=0, le=64, description="Slots kept open. A reserve slot has no run id and is not bookable."
    )
    cycle_factor: str | None = Field(
        default=None,
        description="Factor set once per cycle. Send it when intent is split_plot.",
    )
    panel_factor: str | None = Field(
        default=None,
        description="Factor that can change between panels inside one cycle. Send it when intent is split_plot.",
    )
    block: str | None = Field(
        default=None,
        description="Name of the blocking unit, such as day. Send it when intent is split_plot.",
    )
    days: int | None = Field(
        default=None,
        ge=1,
        le=16,
        description="How many blocks the budget contains, including a reserved block.",
    )
    cycles_per_day: int = Field(2, ge=1, le=8, description="Independent cycles booked inside one block.")
    reserve_days: int = Field(
        0,
        ge=0,
        le=16,
        description="Whole blocks held off the pending sheet. Spending them is not a project operation yet.",
    )
    improvement: Literal["decrease", "increase"] | None = Field(
        default=None,
        description="Whether a smaller or larger outcome is the improvement. Send it when intent is split_plot.",
    )
    measure: str | None = None
    outcome_unit: str | None = Field(default=None, description="Unit of the measured outcome, such as min or MPa.")
    hold_fixed: list[str] | None = None
    forbidden: list[dict[str, Any]] | None = None
    references: list[dict[str, Any]] | None = None
    endpoint_source: str | None = None
    endpoint_scope: str | None = None
    practical_margin: float | None = Field(default=None, ge=0)


def saved_plan_schema() -> dict[str, Any]:
    """Tool schema for ``design``. Saved intents are screening and split_plot."""
    schema = _inline(PlanDesign.model_json_schema())
    intent = schema["properties"]["intent"]
    intent["default"] = "screening"
    intent["enum"] = ["screening", "split_plot", "space_filling"]
    intent["description"] = (
        "Omit this field, or set screening, for a factorial sheet. "
        "Set space_filling to save a batch on the factor bounds and resolution grid. "
        "Send sum_constraints and ratio_constraints with that intent. "
        "The service books nothing when the legal set is smaller than n. "
        "Set split_plot to book one cycle factor and one panel factor inside named blocks. "
        "A split_plot request must include cycle_factor, panel_factor, block, days, and improvement, "
        "and none of those five may be null. "
        "The one-shot design route still defaults to space_filling."
    )
    schema["allOf"] = [_split_plot_requirements()]
    return schema


def _split_plot_requirements() -> dict[str, Any]:
    """Machine-readable rule: a split-plot body names its five schedule fields and none are null."""
    return {
        "if": {
            "properties": {"intent": {"const": "split_plot"}},
            "required": ["intent"],
        },
        "then": {
            "required": ["cycle_factor", "panel_factor", "block", "days", "improvement"],
            "properties": {
                "cycle_factor": {"type": "string"},
                "panel_factor": {"type": "string"},
                "block": {"type": "string"},
                "days": {"type": "integer"},
                "improvement": {"type": "string", "enum": ["decrease", "increase"]},
            },
        },
    }


def design_payload(design: dict[str, Any]) -> dict[str, Any]:
    """Caller JSON, unchanged, with ``intent=screening`` inserted only when it was omitted.

    A caller-supplied split_plot intent stays split_plot. Other omitted fields stay omitted.
    Integer bounds stay integers.
    """
    payload = copy.deepcopy(design)
    if "intent" not in payload:
        payload["intent"] = "screening"
    return payload


def _inline(schema: dict[str, Any]) -> dict[str, Any]:
    definitions = schema.get("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                name = str(node["$ref"]).rsplit("/", 1)[-1]
                return walk(copy.deepcopy(definitions[name]))
            return {key: walk(value) for key, value in node.items() if key != "$defs"}
        if isinstance(node, list):
            return [walk(item) for item in node]
        return node

    return walk(schema)


def shared_request_fields_match() -> None:
    """The envelope fields, aliases, and defaults stay those of ``DesignRequest``."""
    for name, backend in DesignRequest.model_fields.items():
        if name == "search_space":
            continue
        advertised = PlanDesign.model_fields[name]
        if advertised.alias != backend.alias or advertised.default != backend.default:
            raise RuntimeError(f"{name} does not match DesignRequest")
