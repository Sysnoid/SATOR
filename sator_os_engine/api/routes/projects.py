"""Persisted study routes. One-shot design stays on `/v1/design`."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from ...core.models.project import (
    BookCandidateRequest,
    CreateProjectRequest,
    ExtendRetentionRequest,
    FreezeForecastRequest,
    ImportBundleRequest,
    ProposeFollowUpRequest,
    RecordObservationRequest,
    SavePlanRequest,
)
from ...projects.errors import ProjectError
from ...projects.service import ProjectService
from ...settings import Settings, get_settings
from ..deps import rate_limit

router = APIRouter()


def get_project_service(settings: Settings = Depends(get_settings)) -> ProjectService:
    workspace = (settings.workspace_dir or "").strip()
    owner = (settings.deployment_owner or "").strip()
    if not workspace:
        raise HTTPException(status_code=503, detail="project workspace is not configured")
    if not owner:
        raise HTTPException(status_code=503, detail="deployment owner is not configured")
    return ProjectService(Path(workspace), owner)


def _idempotency_key(value: str | None) -> str:
    key = (value or "").strip()
    if not key or len(key) > 200:
        raise HTTPException(status_code=400, detail="Idempotency-Key is required")
    return key


def _validated(
    model: type[CreateProjectRequest]
    | type[SavePlanRequest]
    | type[RecordObservationRequest]
    | type[ImportBundleRequest]
    | type[ExtendRetentionRequest]
    | type[FreezeForecastRequest]
    | type[ProposeFollowUpRequest],
    raw: object,
) -> Any:
    try:
        return model.model_validate(raw)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc


async def _raw_body(request: Request) -> Any:
    try:
        return await request.json()
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail="request body must be JSON") from exc


def _result(call: Callable[[], tuple[int, dict[str, Any]]]) -> JSONResponse:
    try:
        status, body = call()
    except ProjectError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return JSONResponse(status_code=status, content=body)


@router.post("/projects")
async def create_project(
    request: Request,
    api_key: str = Depends(rate_limit),
    service: ProjectService = Depends(get_project_service),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> JSONResponse:
    del api_key
    key = _idempotency_key(idempotency_key)
    raw = await _raw_body(request)
    payload = _validated(CreateProjectRequest, raw)
    return _result(
        lambda: service.create_project(
            title=payload.title,
            decision=payload.decision,
            idempotency_key=key,
            method=request.method,
            path=request.url.path,
            body=raw,
        )
    )


@router.get("/projects")
def list_projects(
    api_key: str = Depends(rate_limit),
    service: ProjectService = Depends(get_project_service),
) -> dict[str, Any]:
    del api_key
    try:
        return service.list_projects()
    except ProjectError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.get("/projects/{project_id}")
def open_project(
    project_id: str,
    api_key: str = Depends(rate_limit),
    service: ProjectService = Depends(get_project_service),
) -> dict[str, Any]:
    del api_key
    try:
        return service.open_project(project_id)
    except ProjectError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.post("/projects/{project_id}/plans")
async def save_plan(
    project_id: str,
    request: Request,
    api_key: str = Depends(rate_limit),
    service: ProjectService = Depends(get_project_service),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> JSONResponse:
    del api_key
    key = _idempotency_key(idempotency_key)
    raw = await _raw_body(request)
    payload = _validated(SavePlanRequest, raw)
    design = raw.get("design") if isinstance(raw, dict) else None
    if not isinstance(design, dict):
        design = {}
    return _result(
        lambda: service.save_plan(
            project_id,
            expected_revision=payload.expected_revision,
            design=design,
            design_model=payload.design,
            idempotency_key=key,
            method=request.method,
            path=request.url.path,
            body=raw,
        )
    )


@router.get("/projects/{project_id}/runs")
def list_runs(
    project_id: str,
    status: str | None = None,
    api_key: str = Depends(rate_limit),
    service: ProjectService = Depends(get_project_service),
) -> dict[str, Any]:
    del api_key
    if status != "pending":
        raise HTTPException(status_code=422, detail="status must be pending")
    try:
        return service.pending_runs(project_id)
    except ProjectError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.post("/projects/{project_id}/observations")
async def record_observation(
    project_id: str,
    request: Request,
    api_key: str = Depends(rate_limit),
    service: ProjectService = Depends(get_project_service),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> JSONResponse:
    del api_key
    key = _idempotency_key(idempotency_key)
    raw = await _raw_body(request)
    payload = _validated(RecordObservationRequest, raw)
    return _result(
        lambda: service.record_observation(
            project_id,
            expected_revision=payload.expected_revision,
            plan_id=payload.plan_id,
            run_id=payload.run_id,
            actual_settings=payload.actual_settings,
            measured_name=payload.measured_name,
            measured_value=payload.measured_value,
            units=payload.units,
            measured_at=payload.measured_at,
            source=payload.source,
            supplemental=[item.model_dump() for item in payload.supplemental],
            missing_settings=list(payload.missing_settings),
            idempotency_key=key,
            method=request.method,
            path=request.url.path,
            body=raw,
        )
    )


@router.post("/projects/{project_id}/forecasts")
async def freeze_forecast(
    project_id: str,
    request: Request,
    api_key: str = Depends(rate_limit),
    service: ProjectService = Depends(get_project_service),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> JSONResponse:
    del api_key
    key = _idempotency_key(idempotency_key)
    raw = await _raw_body(request)
    payload = _validated(FreezeForecastRequest, raw)
    return _result(
        lambda: service.freeze_forecast(
            project_id,
            expected_revision=payload.expected_revision,
            plan_id=payload.plan_id,
            run_id=payload.run_id,
            booked_settings=raw["booked_settings"],
            context=raw["context"],
            content=raw["content"],
            idempotency_key=key,
            method=request.method,
            path=request.url.path,
            body=raw,
        )
    )


@router.get("/projects/{project_id}/forecasts")
def list_forecasts(
    project_id: str,
    plan_id: str | None = None,
    run_id: str | None = None,
    api_key: str = Depends(rate_limit),
    service: ProjectService = Depends(get_project_service),
) -> dict[str, Any]:
    del api_key
    try:
        return service.list_forecasts(project_id, plan_id=plan_id, run_id=run_id)
    except ProjectError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.post("/projects/{project_id}/proposals")
async def propose_follow_up(
    project_id: str,
    request: Request,
    api_key: str = Depends(rate_limit),
    service: ProjectService = Depends(get_project_service),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> JSONResponse:
    del api_key
    key = _idempotency_key(idempotency_key)
    raw = await _raw_body(request)
    payload = _validated(ProposeFollowUpRequest, raw)
    return _result(
        lambda: service.propose_follow_up(
            project_id,
            expected_revision=payload.expected_revision,
            plan_id=payload.plan_id,
            objectives=raw["objectives"],
            optimization_config=raw.get("optimization_config"),
            idempotency_key=key,
            method=request.method,
            path=request.url.path,
            body=raw,
        )
    )


@router.post("/projects/{project_id}/proposals/{proposal_id}/bookings")
async def book_candidate(
    project_id: str,
    proposal_id: str,
    request: Request,
    api_key: str = Depends(rate_limit),
    service: ProjectService = Depends(get_project_service),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> JSONResponse:
    del api_key
    key = _idempotency_key(idempotency_key)
    raw = await _raw_body(request)
    payload = _validated(BookCandidateRequest, raw)
    return _result(
        lambda: service.book_candidate(
            project_id,
            proposal_id,
            expected_revision=payload.expected_revision,
            candidate_id=payload.candidate_id,
            idempotency_key=key,
            method=request.method,
            path=request.url.path,
            body=raw,
        )
    )


@router.get("/projects/{project_id}/proposals")
def list_proposals(
    project_id: str,
    api_key: str = Depends(rate_limit),
    service: ProjectService = Depends(get_project_service),
) -> dict[str, Any]:
    del api_key
    try:
        return service.list_proposals(project_id)
    except ProjectError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.post("/projects/{project_id}/exports")
async def export_project(
    project_id: str,
    request: Request,
    api_key: str = Depends(rate_limit),
    service: ProjectService = Depends(get_project_service),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> JSONResponse:
    del api_key
    key = _idempotency_key(idempotency_key)
    raw = await _raw_body(request)
    if raw != {}:
        raise HTTPException(status_code=422, detail="export body must be an empty object")
    return _result(
        lambda: service.export_study(
            project_id,
            idempotency_key=key,
            method=request.method,
            path=request.url.path,
            body=raw,
        )
    )


@router.post("/projects/{project_id}/retention")
async def extend_retention(
    project_id: str,
    request: Request,
    api_key: str = Depends(rate_limit),
    service: ProjectService = Depends(get_project_service),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> JSONResponse:
    del api_key
    key = _idempotency_key(idempotency_key)
    raw = await _raw_body(request)
    payload = _validated(ExtendRetentionRequest, raw)
    return _result(
        lambda: service.extend_retention(
            project_id,
            payload.expected_measurement_at,
            idempotency_key=key,
            method=request.method,
            path=request.url.path,
            body=raw,
        )
    )


@router.post("/imports")
async def import_project(
    request: Request,
    api_key: str = Depends(rate_limit),
    service: ProjectService = Depends(get_project_service),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> JSONResponse:
    del api_key
    key = _idempotency_key(idempotency_key)
    raw = await _raw_body(request)
    payload = _validated(ImportBundleRequest, raw)
    return _result(
        lambda: service.import_study(
            payload.bundle_directory,
            idempotency_key=key,
            method=request.method,
            path=request.url.path,
            body=raw,
        )
    )


@router.get("/projects/{project_id}/observations")
def list_observations(
    project_id: str,
    plan_id: str | None = None,
    run_id: str | None = None,
    api_key: str = Depends(rate_limit),
    service: ProjectService = Depends(get_project_service),
) -> dict[str, Any]:
    del api_key
    try:
        return service.list_observations(project_id, plan_id=plan_id, run_id=run_id)
    except ProjectError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
