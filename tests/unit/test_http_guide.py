"""The HTTP service points at the same study guide the MCP host reads."""

from __future__ import annotations

import subprocess
import sys

from fastapi import FastAPI
from fastapi.testclient import TestClient

from sator_os_engine.api.app import create_app
from sator_os_engine.settings import Settings, get_settings
from sator_os_engine.study_guide import EXPIRED_REQUEST_ACTION, GUIDE_LINK, get_sator_guide, guide_link, openapi_link

_KEY = "guide-key"


def _client(monkeypatch) -> TestClient:
    monkeypatch.setenv("SATOR_API_KEY", _KEY)
    get_settings.cache_clear()
    return TestClient(create_app(Settings()))


def test_service_root_links_the_canonical_study_guide(monkeypatch):
    client = _client(monkeypatch)
    with_key = client.get("/", headers={"x-api-key": _KEY})
    without_key = client.get("/")

    for response in (with_key, without_key):
        assert response.status_code == 404
        assert response.json() == {"detail": "Not Found"}
        assert response.headers["link"] == GUIDE_LINK

    live = client.get("/livez")
    assert live.status_code == 200 and live.json() == {"status": "ok"}
    assert live.headers.get("link") is None

    missing = client.get("/v1/guide")
    rejected = client.get("/v1/guide", headers={"x-api-key": "other-key"})
    assert missing.status_code == 401
    assert rejected.status_code == 401
    assert "Working with a SATOR study" not in missing.text

    posted = client.post("/v1/guide", headers={"x-api-key": _KEY})
    assert posted.status_code == 405

    guide = client.get("/v1/guide", headers={"x-api-key": _KEY})
    assert guide.status_code == 200
    assert guide.headers["content-type"].startswith("text/markdown")
    assert guide.headers["link"] == openapi_link("")
    assert guide.text == get_sator_guide()
    for phrase in (
        "x-api-key",
        "POST /v1/projects",
        "Idempotency-Key",
        "expected_revision",
        "GET /v1/projects/{project_id}/runs?status=pending",
        "GET /v1/projects/{project_id}/observations",
        "POST /v1/projects/{project_id}/observations",
        "POST /v1/projects/{project_id}/forecasts",
        "GET /v1/projects/{project_id}/forecasts",
        "supplemental",
        "missing_settings",
        "booked_settings",
        "commit_seq",
        "measured_at",
        "2026-12-10T21:50:00+02:00",
        "laboratory clock",
        "receipt time",
        "send unspecified",
        '{"strength": {"goal": "maximize"}}',
        "ask before propose_follow_up",
        "reconcile the study, plan, run identity and actual settings",
        "ask which run was actually executed",
        "Do not assign a reading to the first pending run",
        "Do not create another study to make the sheet match the readings",
        "The planned settings stay the plan",
        "no separate historical-intake operation",
        "sealed",
        "physical measurement",
        "GET /openapi.json",
    ):
        assert phrase in guide.text
    for name in (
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
    ):
        assert name in guide.text
    assert "first screening study" in guide.text
    assert "list_projects and open_project" in guide.text
    assert "units" in guide.text
    assert EXPIRED_REQUEST_ACTION in guide.text

    schema = client.get("/openapi.json").json()
    assert schema["info"] == {"title": "SATOR OS Engine", "version": "0.2.1"}
    assert "/v1/guide" in schema["paths"]
    assert "get" in schema["paths"]["/v1/guide"]
    content = schema["paths"]["/v1/guide"]["get"]["responses"]["200"]["content"]
    assert list(content) == ["text/markdown"]
    assert "/" not in schema["paths"]
    get_settings.cache_clear()


def test_mounted_service_advertises_the_guide_under_its_prefix(monkeypatch):
    monkeypatch.setenv("SATOR_API_KEY", _KEY)
    get_settings.cache_clear()
    outer = FastAPI()
    outer.mount("/lab/sator", create_app(Settings()))
    client = TestClient(outer)

    root = client.get("/lab/sator", headers={"x-api-key": _KEY})
    assert root.status_code == 404
    assert root.json() == {"detail": "Not Found"}
    assert root.headers["link"] == guide_link("/lab/sator")
    assert client.get("/v1/guide", headers={"x-api-key": _KEY}).status_code == 404

    guide = client.get("/lab/sator/v1/guide", headers={"x-api-key": _KEY})
    assert guide.status_code == 200
    assert guide.text == get_sator_guide()
    assert guide.headers["link"] == openapi_link("/lab/sator")
    assert guide.headers["content-type"].startswith("text/markdown")
    get_settings.cache_clear()


def test_http_app_imports_without_the_mcp_sdk():
    code = (
        "import sys\n"
        "import sator_os_engine.api.app\n"
        "import sator_os_engine.api.routes.guide\n"
        "import sator_os_engine.study_guide\n"
        "raise SystemExit(0 if 'mcp' not in sys.modules else 1)\n"
    )
    completed = subprocess.run([sys.executable, "-c", code], check=False)
    assert completed.returncode == 0
