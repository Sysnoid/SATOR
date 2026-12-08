from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DesignRequest(BaseModel):
    """Initial design over a search space with no observations. Runs synchronously.

    ``intent`` ``space_filling`` keeps the Sobol design. ``screening`` asks for a
    two-level factorial on two or three independent continuous factors.
    ``split_plot`` books one cycle factor and one panel factor inside named blocks.
    """

    model_config = ConfigDict(extra="forbid")

    search_space: dict[str, Any]
    n: int = Field(8, ge=1, le=64)
    seed: int | None = None
    sum_constraints: list[dict[str, Any]] | None = None
    ratio_constraints: list[dict[str, Any]] | None = None
    max_nonzero: int | None = Field(default=None, ge=1)
    min_dose: float | None = Field(default=None, ge=0)
    intent: Literal["space_filling", "screening", "split_plot"] = "space_filling"
    centre_replicates: int = Field(3, ge=0, le=16)
    reserve: int = Field(0, ge=0, le=64)
    cycle_factor: str | None = None
    panel_factor: str | None = None
    block: str | None = None
    days: int | None = Field(default=None, ge=1, le=16)
    cycles_per_day: int = Field(2, ge=1, le=8)
    reserve_days: int = Field(0, ge=0, le=16)
    improvement: Literal["decrease", "increase"] | None = None
    measure: str | None = None
    outcome_unit: str | None = None
    hold_fixed: list[str] | None = None
    forbidden: list[dict[str, Any]] | None = None
    references: list[dict[str, Any]] | None = None
    endpoint_source: str | None = None
    endpoint_scope: str | None = None
    practical_margin: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _parameters(self) -> DesignRequest:
        params = self.search_space.get("parameters") if isinstance(self.search_space, dict) else None
        if not isinstance(params, list) or not params:
            raise ValueError("search_space.parameters must be a non-empty list")
        if self.intent == "space_filling":
            return self
        if self.intent == "split_plot":
            missing = [
                name
                for name, value in (
                    ("cycle_factor", self.cycle_factor),
                    ("panel_factor", self.panel_factor),
                    ("block", self.block),
                    ("days", self.days),
                    ("improvement", self.improvement),
                )
                if value is None
            ]
            if missing:
                raise ValueError(f"split_plot requires {', '.join(missing)}")
            if self.reserve_days > int(self.days or 0):
                raise ValueError("reserve_days cannot exceed days")
        elif self.reserve > self.n:
            raise ValueError("reserve cannot exceed n")
        names = [str(param["name"]) for param in params if isinstance(param, dict) and param.get("name") is not None]
        held = list(self.hold_fixed or [])
        unknown = [name for name in held if name not in names]
        if unknown:
            raise ValueError(f"hold_fixed names are not in the search space: {unknown}")
        if len(held) != len(set(held)):
            raise ValueError("hold_fixed repeats a factor")
        return self
