"""Request bodies for persisted studies."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .design import DesignRequest


class CreateProjectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    decision: str

    @field_validator("title", "decision", mode="before")
    @classmethod
    def _strip(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("title")
    @classmethod
    def _title(cls, value: str) -> str:
        if not value or len(value) > 200:
            raise ValueError("title must be 1..200 characters")
        return value

    @field_validator("decision")
    @classmethod
    def _decision(cls, value: str) -> str:
        if not value or len(value) > 2000:
            raise ValueError("decision must be 1..2000 characters")
        return value


class ImportBundleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bundle_directory: str

    @field_validator("bundle_directory", mode="before")
    @classmethod
    def _strip_directory(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("bundle_directory")
    @classmethod
    def _directory(cls, value: str) -> str:
        if not value or len(value) > 300:
            raise ValueError("bundle_directory must be 1..300 characters")
        return value


class ExtendRetentionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_measurement_at: str

    @field_validator("expected_measurement_at", mode="before")
    @classmethod
    def _strip_expected(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("expected_measurement_at")
    @classmethod
    def _expected(cls, value: str) -> str:
        measured_instant(value)
        return value


class SavePlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_revision: int = Field(ge=1)
    design: DesignRequest


class RecordObservationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_revision: int = Field(ge=1)
    plan_id: str
    run_id: str
    actual_settings: dict[str, Any]
    measured_name: str
    measured_value: float
    units: str
    measured_at: str
    source: str
    supplemental: list[SupplementalEvidence] = Field(default_factory=list)
    missing_settings: list[str] = Field(default_factory=list)

    @field_validator("plan_id", "run_id", "measured_name", "units", "source", "measured_at", mode="before")
    @classmethod
    def _strip(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("plan_id", "run_id")
    @classmethod
    def _identity(cls, value: str) -> str:
        if not value or len(value) > 80:
            raise ValueError("plan_id and run_id must be 1..80 characters")
        return value

    @field_validator("measured_name")
    @classmethod
    def _measured_name(cls, value: str) -> str:
        if not value or len(value) > 200:
            raise ValueError("measured_name must be 1..200 characters")
        return value

    @field_validator("units")
    @classmethod
    def _units(cls, value: str) -> str:
        if not value or len(value) > 40:
            raise ValueError("units must be 1..40 characters")
        return value

    @field_validator("source")
    @classmethod
    def _source(cls, value: str) -> str:
        if not value or len(value) > 500:
            raise ValueError("source must be 1..500 characters")
        return value

    @field_validator("measured_value", mode="before")
    @classmethod
    def _measured_value(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("measured_value must be a finite number")
        return value

    @field_validator("measured_at")
    @classmethod
    def _measured_at(cls, value: str) -> str:
        measured_instant(value)
        return value

    @field_validator("actual_settings")
    @classmethod
    def _actual_settings(cls, value: dict[str, Any]) -> dict[str, Any]:
        for name, number in value.items():
            if not isinstance(name, str) or not name:
                raise ValueError("actual_settings keys must be factor names")
            if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(float(number)):
                raise ValueError("actual_settings values must be finite numbers")
        return value

    @field_validator("missing_settings")
    @classmethod
    def _missing_settings(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("missing_settings must name each planned factor once")
        for name in value:
            if not isinstance(name, str) or not name or len(name) > 80:
                raise ValueError("missing_settings names must be 1..80 characters")
        return value


class SupplementalEvidence(BaseModel):
    """One fixed ingredient the laboratory measured. It is not a booked factor."""

    model_config = ConfigDict(extra="forbid")

    name: str
    value: float
    unit: str
    source: str

    @field_validator("name", "unit", "source", mode="before")
    @classmethod
    def _strip_evidence(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("name")
    @classmethod
    def _evidence_name(cls, value: str) -> str:
        if not value or len(value) > 200:
            raise ValueError("supplemental name must be 1..200 characters")
        return value

    @field_validator("unit", "source")
    @classmethod
    def _evidence_text(cls, value: str) -> str:
        if not value or len(value) > 500:
            raise ValueError("supplemental unit and source must be 1..500 characters")
        return value

    @field_validator("value", mode="before")
    @classmethod
    def _evidence_value(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("supplemental value must be a finite number")
        return value


class ForecastContent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: float
    unit: str
    method: str
    method_version: str
    training_identity: str
    cutoff: str | None = None
    decision: Any = None

    @field_validator("unit", "method", "method_version", "training_identity", "cutoff", mode="before")
    @classmethod
    def _strip_content(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("value", mode="before")
    @classmethod
    def _content_value(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("content.value must be a finite number")
        return value

    @field_validator("unit", "method", "method_version", "training_identity")
    @classmethod
    def _content_text(cls, value: str) -> str:
        if not value or len(value) > 500:
            raise ValueError("forecast content fields must be 1..500 characters")
        return value

    @field_validator("cutoff")
    @classmethod
    def _cutoff(cls, value: str | None) -> str | None:
        if value is not None and len(value) > 500:
            raise ValueError("cutoff must be 1..500 characters")
        return value

    @field_validator("decision")
    @classmethod
    def _decision_json(cls, value: Any) -> Any:
        try:
            json.dumps(value)
        except TypeError as exc:
            raise ValueError("decision must be JSON") from exc
        return value


class FreezeForecastRequest(BaseModel):
    """Caller body for one immutable forecast. The service assigns identity, digest, and order."""

    model_config = ConfigDict(extra="forbid")

    expected_revision: int = Field(ge=1)
    plan_id: str
    run_id: str
    booked_settings: dict[str, Any]
    context: dict[str, Any]
    content: ForecastContent

    @field_validator("plan_id", "run_id", mode="before")
    @classmethod
    def _strip_forecast_id(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("plan_id", "run_id")
    @classmethod
    def _forecast_identity(cls, value: str) -> str:
        if not value or len(value) > 80:
            raise ValueError("plan_id and run_id must be 1..80 characters")
        return value

    @field_validator("booked_settings")
    @classmethod
    def _booked(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not value:
            raise ValueError("booked_settings must name the planned factors")
        for name, number in value.items():
            if not isinstance(name, str) or not name:
                raise ValueError("booked_settings keys must be factor names")
            if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(float(number)):
                raise ValueError("booked_settings values must be finite numbers")
        return value

    @field_validator("context")
    @classmethod
    def _context_json(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            json.dumps(value)
        except TypeError as exc:
            raise ValueError("context must be JSON") from exc
        return value


class ProposeFollowUpRequest(BaseModel):
    """Ask the existing optimizer for the next settings of one saved plan."""

    model_config = ConfigDict(extra="forbid")

    expected_revision: int = Field(ge=1)
    plan_id: str | None = None
    objectives: dict[str, Any]
    optimization_config: dict[str, Any] | None = None

    @field_validator("plan_id", mode="before")
    @classmethod
    def _strip_plan(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("plan_id")
    @classmethod
    def _plan_present(cls, value: str | None) -> str | None:
        if value is not None and (not value or len(value) > 80):
            raise ValueError("plan_id must be 1..80 characters")
        return value


class BookCandidateRequest(BaseModel):
    """Book one stored candidate as a pending run."""

    model_config = ConfigDict(extra="forbid")

    expected_revision: int = Field(ge=1)
    candidate_id: str

    @field_validator("candidate_id", mode="before")
    @classmethod
    def _strip_candidate(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("candidate_id")
    @classmethod
    def _candidate_present(cls, value: str) -> str:
        if not value or len(value) > 80:
            raise ValueError("candidate_id must be 1..80 characters")
        return value


_EXTRA_FRACTION = re.compile(r"[.,](?P<digits>\d+)\s*(?:Z|[+-]\d{2}(?::?\d{2}){0,2})?\s*$")


def measured_instant(value: str) -> Decimal:
    """UTC seconds, accepting every offset spelling ``datetime.fromisoformat`` accepts.

    Digits past microseconds stay in the ordering key. The submitted text is unchanged.
    """
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("measured_at must be an ISO-8601 datetime with an offset") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("measured_at must be an ISO-8601 datetime with an offset")
    utc = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    delta = utc - datetime(1970, 1, 1)
    seconds = (
        Decimal(delta.days) * Decimal(86400)
        + Decimal(delta.seconds)
        + (Decimal(delta.microseconds) / Decimal(1_000_000))
    )
    match = _EXTRA_FRACTION.search(value)
    if match is None:
        return seconds
    digits = match.group("digits")
    if len(digits) <= 6:
        return seconds
    return seconds + (Decimal(digits[6:]) / (Decimal(10) ** len(digits)))
