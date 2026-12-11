"""HTTP calls for the project operations in contract v1.

The adapter uses ``SatorClient`` when that class already exposes the project
methods. Until then it sends the same paths, headers, and bodies itself.
"""

from __future__ import annotations

import json
import os
from typing import Any
from urllib.parse import quote

import httpx

from .forecasts import forecast_query

_PROJECT_METHODS = (
    "create_project",
    "list_projects",
    "open_project",
    "save_plan",
    "pending_runs",
    "record_observation",
    "list_observations",
    "freeze_forecast",
    "list_forecasts",
)


class MissingCredentials(Exception):
    """``SATOR_BASE_URL`` or ``SATOR_API_KEY`` is absent. The message names the variables only."""


class ProjectProtocolError(Exception):
    """The service answered with a body this client cannot read as a JSON object."""


class ProjectHttpClient:
    """Sync project calls. The API key stays on the request header."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout: float = 30.0,
        http: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key
        self._owns_http = http is None
        self._http = http or httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def create_project(self, title: str, decision: str, *, idempotency_key: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/v1/projects",
            payload={"title": title, "decision": decision},
            idempotency_key=idempotency_key,
        )

    def list_projects(self) -> dict[str, Any]:
        return self._request("GET", "/v1/projects")

    def open_project(self, project_id: str) -> dict[str, Any]:
        return self._request("GET", _project_path(project_id, ""))

    def save_plan(
        self,
        project_id: str,
        design: dict[str, Any],
        *,
        expected_revision: int,
        idempotency_key: str,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            _project_path(project_id, "/plans"),
            payload={"expected_revision": expected_revision, "design": design},
            idempotency_key=idempotency_key,
        )

    def pending_runs(self, project_id: str) -> dict[str, Any]:
        return self._request("GET", _project_path(project_id, "/runs"), query={"status": "pending"})

    def list_observations(
        self,
        project_id: str,
        *,
        plan_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        query: dict[str, str] = {}
        if plan_id is not None:
            query["plan_id"] = plan_id
        if run_id is not None:
            query["run_id"] = run_id
        return self._request("GET", _project_path(project_id, "/observations"), query=query or None)

    def list_forecasts(
        self,
        project_id: str,
        *,
        plan_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        query = forecast_query(plan_id=plan_id, run_id=run_id)
        return self._request("GET", _project_path(project_id, "/forecasts"), query=query)

    def freeze_forecast(
        self,
        project_id: str,
        forecast: dict[str, Any],
        *,
        idempotency_key: str,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            _project_path(project_id, "/forecasts"),
            payload=forecast,
            idempotency_key=idempotency_key,
        )

    def record_observation(
        self,
        project_id: str,
        observation: dict[str, Any],
        *,
        idempotency_key: str,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            _project_path(project_id, "/observations"),
            payload=observation,
            idempotency_key=idempotency_key,
        )

    def propose_follow_up(
        self,
        project_id: str,
        proposal: dict[str, Any],
        *,
        idempotency_key: str,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            _project_path(project_id, "/proposals"),
            payload=proposal,
            idempotency_key=idempotency_key,
        )

    def list_proposals(self, project_id: str) -> dict[str, Any]:
        return self._request("GET", _project_path(project_id, "/proposals"))

    def book_candidate(
        self,
        project_id: str,
        proposal_id: str,
        booking: dict[str, Any],
        *,
        idempotency_key: str,
    ) -> dict[str, Any]:
        """POST one stored candidate. The body names the revision and the candidate id."""
        return self._request(
            "POST",
            _project_path(project_id, f"/proposals/{quote(proposal_id, safe='')}/bookings"),
            payload=booking,
            idempotency_key=idempotency_key,
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        query: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        headers = {"x-api-key": self._api_key}
        if idempotency_key is not None:
            headers["Idempotency-Key"] = idempotency_key
        response = self._http.request(method, path, json=payload, headers=headers, params=query)
        response.raise_for_status()
        try:
            body = response.json()
        except json.JSONDecodeError as exc:
            raise ProjectProtocolError("The service returned a non-JSON response.") from exc
        if not isinstance(body, dict):
            return {"result": body}
        return body


def client_from_environment() -> Any:
    """Build a project client from ``SATOR_BASE_URL`` and ``SATOR_API_KEY``.

    Raises ``MissingCredentials`` before opening a socket when either value is missing.
    """
    base_url = os.environ.get("SATOR_BASE_URL", "").strip()
    api_key = os.environ.get("SATOR_API_KEY", "").strip()
    missing = [name for name, value in (("SATOR_BASE_URL", base_url), ("SATOR_API_KEY", api_key)) if not value]
    if missing:
        joined = " and ".join(missing)
        raise MissingCredentials(f"Set {joined} for the sator-mcp process and start it again.")
    from sator_os_engine.client import SatorClient

    if all(callable(getattr(SatorClient, name, None)) for name in _PROJECT_METHODS):
        inner: Any = SatorClient(base_url, api_key, timeout=120.0)
    else:
        inner = ProjectHttpClient(base_url, api_key, timeout=120.0)
    return ProposalRoute(inner, base_url, api_key)


class ProposalRoute:
    """Call the client's proposal methods, or the same HTTP paths when they are absent.

    The study service owns the optimizer. This object does not generate settings.
    """

    def __init__(self, inner: Any, base_url: str, api_key: str, *, http: httpx.Client | None = None) -> None:
        self._inner = inner
        self._base_url = base_url
        self._api_key = api_key
        self._supplied = http
        self._fallback: ProjectHttpClient | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def propose_follow_up(
        self,
        project_id: str,
        proposal: dict[str, Any],
        *,
        idempotency_key: str,
    ) -> dict[str, Any]:
        method = getattr(self._inner, "propose_follow_up", None)
        if callable(method):
            return method(project_id, proposal, idempotency_key=idempotency_key)
        return self._direct().propose_follow_up(project_id, proposal, idempotency_key=idempotency_key)

    def list_proposals(self, project_id: str) -> dict[str, Any]:
        method = getattr(self._inner, "list_proposals", None)
        if callable(method):
            return method(project_id)
        return self._direct().list_proposals(project_id)

    def book_candidate(
        self,
        project_id: str,
        proposal_id: str,
        booking: dict[str, Any],
        *,
        idempotency_key: str,
    ) -> dict[str, Any]:
        method = getattr(self._inner, "book_candidate", None)
        if callable(method):
            return method(project_id, proposal_id, booking, idempotency_key=idempotency_key)
        return self._direct().book_candidate(
            project_id,
            proposal_id,
            booking,
            idempotency_key=idempotency_key,
        )

    def _direct(self) -> ProjectHttpClient:
        if self._fallback is None:
            self._fallback = ProjectHttpClient(
                self._base_url,
                self._api_key,
                timeout=120.0,
                http=self._supplied,
            )
        return self._fallback


def _project_path(project_id: str, suffix: str) -> str:
    return f"/v1/projects/{quote(project_id, safe='')}{suffix}"
