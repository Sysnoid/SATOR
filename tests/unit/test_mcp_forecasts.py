"""Forecast client and discovery. Live recovery is a separate installed replay.

These tests check the request the service accepts and the error mapping.
They do not invent a forecast value.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from sator_os_engine.mcp.forecasts import ForecastInputError, forecast_body
from sator_os_engine.mcp.projects import ProjectHttpClient
from sator_os_engine.mcp.server import _from_status, build_server, observation_body

STORED = {
    "project_id": "prj_restart",
    "plan_id": "pln_a",
    "run_id": "R01",
    "forecast_id": "fct_0001",
    "commit_seq": 15,
    "frozen_at": "2026-12-08T16:00:00+00:00",
    "digest": "digest-fct-0001",
    "revision": 4,
}


def _client(handler) -> ProjectHttpClient:
    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport, base_url="http://sator.test")
    return ProjectHttpClient("http://sator.test", "forecast-test-key", http=http)


def _freeze_payload() -> dict:
    return forecast_body(
        expected_revision=3,
        plan_id="pln_a",
        run_id="R01",
        booked_settings={"binder_pct": 12, "cure_temperature_c": 60},
        context={
            "fixed_ingredients": [
                {
                    "name": "Blast Furnace Slag",
                    "value": 0.0,
                    "unit": "kg/m3",
                    "source": "example only; not a booked factor",
                }
            ]
        },
        content={
            "value": 42.5,
            "unit": "MPa",
            "method": "gp",
            "method_version": "1",
            "training_identity": "example-training",
            "cutoff": "7 day",
            "decision": "withheld",
        },
    )


def test_freeze_sends_revision_request_id_and_returns_service_order() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["path"] = request.url.path
        seen["key"] = request.headers["Idempotency-Key"]
        seen["body"] = json.loads(request.content.decode())
        return httpx.Response(201, json=STORED)

    result = _client(handler).freeze_forecast("prj_restart", _freeze_payload(), idempotency_key="req-forecast-restart")
    assert seen["method"] == "POST"
    assert seen["path"] == "/v1/projects/prj_restart/forecasts"
    assert seen["key"] == "req-forecast-restart"
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["expected_revision"] == 3
    assert "outcome" not in body
    assert body["booked_settings"] == {"binder_pct": 12, "cure_temperature_c": 60}
    assert result["forecast_id"] == "fct_0001"
    assert result["commit_seq"] == 15
    assert result["digest"] == "digest-fct-0001"
    assert result["frozen_at"] == "2026-12-08T16:00:00+00:00"


def test_exact_retry_returns_the_original_forecast() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Idempotency-Key"] == "req-forecast-restart"
        return httpx.Response(201, json=STORED)

    client = _client(handler)
    payload = _freeze_payload()
    first = client.freeze_forecast("prj_restart", payload, idempotency_key="req-forecast-restart")
    second = client.freeze_forecast("prj_restart", payload, idempotency_key="req-forecast-restart")
    assert second == first
    assert second["forecast_id"] == "fct_0001"
    assert second["commit_seq"] == 15


def test_conflicting_replacement_and_freeze_after_a_reading() -> None:
    conflict = _from_status(
        httpx.Response(
            409,
            json={"detail": {"reason": "forecast conflict", "forecast_id": "fct_0001"}},
        )
    )
    assert conflict["ok"] is False
    assert conflict["code"] == "forecast_conflict"
    assert conflict["detail"]["forecast_id"] == "fct_0001"
    assert "cannot replace" in conflict["corrective_action"]

    after = _from_status(
        httpx.Response(
            409,
            json={"detail": {"reason": "forecast after measurement", "observation_id": "obs_0009"}},
        )
    )
    assert after["code"] == "forecast_after_measurement"
    assert after["detail"]["observation_id"] == "obs_0009"
    assert "already has a reading" in after["corrective_action"]


def test_project_filters_together_and_separately() -> None:
    seen: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.url.params))
        return httpx.Response(200, json={"project_id": "prj_restart", "revision": 4, "forecasts": []})

    client = _client(handler)
    client.list_forecasts("prj_restart", plan_id="pln_a")
    client.list_forecasts("prj_restart", run_id="R01")
    client.list_forecasts("prj_restart", plan_id="pln_b", run_id="R01")
    client.list_forecasts("prj_restart", plan_id="pln_a", run_id="R02")
    client.list_forecasts("prj_restart")
    assert seen == [
        {"plan_id": "pln_a"},
        {"run_id": "R01"},
        {"plan_id": "pln_b", "run_id": "R01"},
        {"plan_id": "pln_a", "run_id": "R02"},
        {},
    ]


def test_omitted_forecast_value_is_rejected() -> None:
    with pytest.raises(ForecastInputError, match="content.value"):
        forecast_body(
            expected_revision=4,
            plan_id="pln_a",
            run_id="R03",
            booked_settings={"binder_pct": 12},
            context={},
            content={"unit": "MPa", "method": "gp", "method_version": "1", "training_identity": "example"},
        )


def test_missing_settings_are_not_filled_from_the_plan() -> None:
    body = observation_body(
        expected_revision=4,
        plan_id="pln_a",
        run_id="R02",
        actual_settings={"gap_mm": 0.0},
        measured_name="panel strength",
        measured_value=40.0,
        units="MPa",
        measured_at="2026-12-08T17:00:00+00:00",
        source="lab-book",
        supplemental=[{"name": "Fine Aggregate", "value": 760.0, "unit": "kg/m3", "source": "lab-book"}],
        missing_settings=["temp_c"],
    )
    assert body["actual_settings"] == {"gap_mm": 0.0}
    assert "temp_c" not in body["actual_settings"]
    assert body["missing_settings"] == ["temp_c"]
    assert body["supplemental"][0]["name"] == "Fine Aggregate"


def test_live_422_details_keep_their_codes() -> None:
    mismatch = _from_status(httpx.Response(422, json={"detail": "booked_settings must match the planned settings"}))
    assert mismatch["code"] == "booked_settings_mismatch"
    unit = _from_status(httpx.Response(422, json={"detail": "content.unit must match the planned outcome unit"}))
    assert unit["code"] == "unit_mismatch"


def test_forecast_tools_are_registered() -> None:
    server = build_server()
    listed = asyncio.run(server.list_tools())
    names = [tool.name for tool in listed]
    assert names == [
        "create_project",
        "list_projects",
        "open_project",
        "plan_initial_experiments",
        "list_pending_runs",
        "list_observations",
        "record_observation",
        "freeze_forecast",
        "list_forecasts",
        "propose_follow_up",
        "list_proposals",
        "book_candidate",
        "get_sator_guide",
    ]
