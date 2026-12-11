from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from ...core.models.design import DesignRequest
from ...core.optimizer.design import DesignCapacityError, SumBoundError, SumConstraintError, initial_design
from ...core.optimizer.screening import screening_design
from ...core.optimizer.split_plot import split_plot_design
from ..deps import rate_limit

router = APIRouter()


@router.post("/design")
async def submit_design(payload: DesignRequest, api_key: str = Depends(rate_limit)):
    del api_key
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
    try:
        return initial_design(
            params,
            int(payload.n),
            seed=payload.seed,
            sum_constraints=payload.sum_constraints,
            ratio_constraints=payload.ratio_constraints,
            max_nonzero=payload.max_nonzero,
            min_dose=payload.min_dose,
        )
    except DesignCapacityError as exc:
        raise HTTPException(status_code=422, detail=exc.detail()) from exc
    except SumConstraintError as exc:
        raise HTTPException(status_code=422, detail=exc.detail()) from exc
    except SumBoundError as exc:
        raise HTTPException(status_code=422, detail=exc.detail()) from exc
