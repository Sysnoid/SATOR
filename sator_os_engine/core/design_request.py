"""Run a design request through the production planners."""

from __future__ import annotations

from typing import Any

from .models.design import DesignRequest
from .optimizer.design import initial_design, space_filling_sheet
from .optimizer.screening import screening_design
from .optimizer.split_plot import split_plot_design


def execute_design(payload: DesignRequest) -> dict[str, Any]:
    """Return the planner result used to save a plan.

    Screening and split-plot match their public responses. Space-filling wraps
    the same initial design in a run sheet; `POST /v1/design` returns that
    design without the sheet.
    """
    params = list(payload.search_space.get("parameters") or [])
    if payload.intent == "split_plot":
        return split_plot_design(
            params,
            int(payload.n),
            seed=payload.seed,
            cycle_factor=str(payload.cycle_factor),
            panel_factor=str(payload.panel_factor),
            block=str(payload.block),
            days=int(payload.days or 0),
            cycles_per_day=int(payload.cycles_per_day),
            reserve_days=int(payload.reserve_days),
            measure=payload.measure,
            outcome_unit=payload.outcome_unit,
            hold_fixed=list(payload.hold_fixed or []),
            forbidden=payload.forbidden,
            references=payload.references,
            endpoint_source=payload.endpoint_source,
            endpoint_scope=payload.endpoint_scope,
            practical_margin=payload.practical_margin,
            improvement=payload.improvement,
            ratio_constraints=payload.ratio_constraints,
        )
    if payload.intent == "screening":
        return screening_design(
            params,
            int(payload.n),
            seed=payload.seed,
            centre_replicates=int(payload.centre_replicates),
            reserve=int(payload.reserve),
            measure=payload.measure,
            outcome_unit=payload.outcome_unit,
            hold_fixed=list(payload.hold_fixed or []),
            forbidden=payload.forbidden,
            references=payload.references,
            endpoint_source=payload.endpoint_source,
            endpoint_scope=payload.endpoint_scope,
            practical_margin=payload.practical_margin,
            sum_constraints=payload.sum_constraints,
            ratio_constraints=payload.ratio_constraints,
            max_nonzero=payload.max_nonzero,
            min_dose=payload.min_dose,
        )
    produced = initial_design(
        params,
        int(payload.n),
        seed=payload.seed,
        sum_constraints=payload.sum_constraints,
        ratio_constraints=payload.ratio_constraints,
        max_nonzero=payload.max_nonzero,
        min_dose=payload.min_dose,
    )
    return space_filling_sheet(
        params,
        produced,
        measure=payload.measure,
        outcome_unit=payload.outcome_unit,
    )
