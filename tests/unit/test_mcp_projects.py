"""Mock-backed MCP tools for the accepted project contract v1.

Label: mock-backed. The stdio case talks to a local HTTP double. No test here
opens the real persistence service.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from sator_os_engine.mcp.projects import ProjectHttpClient
from sator_os_engine.mcp.server import build_server

SENTINEL = "sentinel-s2-api-key"

DESIGN = {
    "intent": "screening",
    "n": 8,
    "seed": 4,
    "centre_replicates": 2,
    "reserve": 1,
    "measure": "panel strength",
    "outcome_unit": "MPa",
    "search_space": {
        "parameters": [
            {"name": "gap_mm", "type": "float", "min": 0.0, "max": 0.4, "resolution": 0.1, "unit": "mm"},
            {"name": "temp_c", "type": "float", "min": 20.0, "max": 40.0, "resolution": 1.0, "unit": "°C"},
        ]
    },
}

OBSERVATION_ARGS = {
    "project_id": "prj_a",
    "plan_id": "pln_a",
    "run_id": "R01",
    "expected_revision": 2,
    "request_id": "req-obs-1",
    "actual_settings": {"gap_mm": 0.2, "temp_c": 31.0},
    "measured_name": "panel strength",
    "measured_value": 12.5,
    "units": "MPa",
    "measured_at": "2026-12-08T08:30:00+00:00",
    "source": "bench notebook p.4",
}


def _mcp():
    """Import the SDK only when a test runs. Collection stays usable without the extra."""
    pytest.importorskip("mcp")
    from mcp import Client, StdioServerParameters, stdio_client

    return Client, StdioServerParameters, stdio_client


def _schema(tool: Any) -> dict[str, Any]:
    raw = tool.input_schema
    if isinstance(raw, dict):
        return raw
    return raw.model_dump(mode="json", by_alias=True, exclude_none=True)


def _payload(result: Any) -> dict[str, Any]:
    data = result.structured_content
    assert isinstance(data, dict)
    assert SENTINEL not in json.dumps(data)
    return data


def _run(projects: Any, check) -> None:
    client_cls, _, _ = _mcp()

    async def _session() -> None:
        async with client_cls(build_server(projects)) as client:
            await check(client)

    asyncio.run(_session())


def _status_error(status: int, detail: Any, path: str) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", f"http://sator.test{path}")
    response = httpx.Response(status, json={"detail": detail}, request=request)
    return httpx.HTTPStatusError("status", request=request, response=response)


class _RecordingTransport:
    """Deployment-owner idempotency. The fingerprint includes the method, path, and canonical body."""

    def __init__(self, replies: dict[tuple[str, str], tuple[int, dict[str, Any]]]) -> None:
        self.seen: list[dict[str, Any]] = []
        self.committed: list[str] = []
        self._replies = replies
        self._bound: dict[str, tuple[tuple[str, str, str], int, dict[str, Any]]] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else None
        method = request.method
        path = request.url.path
        idempotency_key = request.headers.get("idempotency-key")
        self.seen.append(
            {
                "method": method,
                "path": path,
                "query": dict(request.url.params),
                "idempotency_key": idempotency_key,
                "api_key": request.headers.get("x-api-key"),
                "json": body,
            }
        )
        if method == "POST" and idempotency_key:
            fingerprint = (method, path, _canonical_json(body))
            stored = self._bound.get(idempotency_key)
            if stored is not None:
                previous, status, payload = stored
                if previous != fingerprint:
                    return httpx.Response(
                        409,
                        json={"detail": {"reason": "idempotency conflict", "idempotency_key": idempotency_key}},
                    )
                return httpx.Response(status, json=payload)
            status, payload = self._replies[(method, path)]
            if status == 201:
                self._bound[idempotency_key] = (fingerprint, status, payload)
                self.committed.append(path)
            return httpx.Response(status, json=payload)
        status, payload = self._replies[(method, path)]
        return httpx.Response(status, json=payload)


def _canonical_json(body: Any) -> str:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _http_projects(
    replies: dict[tuple[str, str], tuple[int, dict[str, Any]]],
) -> tuple[ProjectHttpClient, _RecordingTransport]:
    transport = _RecordingTransport(replies)
    http = httpx.Client(
        base_url="http://sator.test",
        transport=httpx.MockTransport(transport),
    )
    return ProjectHttpClient("http://sator.test", SENTINEL, http=http), transport


def test_client_import_does_not_load_mcp() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "import sator_os_engine.client\n"
            "assert 'mcp' not in sys.modules\n"
            "assert 'sator_os_engine.mcp' not in sys.modules\n"
            "print(sator_os_engine.client.__file__)\n",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "client.py" in completed.stdout.replace("\\", "/")


def test_sator_mcp_console_script_is_installed() -> None:
    from importlib.metadata import distribution

    matches = list(distribution("sator-os-engine").entry_points.select(group="console_scripts", name="sator-mcp"))
    assert len(matches) == 1
    assert matches[0].value == "sator_os_engine.mcp.server:main"
    bindir = Path(sys.executable).parent
    installed = [path for path in (bindir / "sator-mcp", bindir / "sator-mcp.exe") if path.is_file()]
    assert len(installed) == 1


def test_plan_schema_names_intent_budget_and_factors() -> None:
    from sator_os_engine.core.models.design import DesignRequest
    from sator_os_engine.mcp.design import shared_request_fields_match

    assert DesignRequest.model_fields["intent"].default == "space_filling"
    shared_request_fields_match()
    client_cls, _, _ = _mcp()

    async def check(client: Any) -> None:
        listed = await client.list_tools()
        tool = next(item for item in listed.tools if item.name == "plan_initial_experiments")
        schema = _schema(tool)
        design = _deref(schema, schema["properties"]["design"])
        assert design["required"] == ["search_space"]
        assert design["properties"]["intent"]["default"] == "screening"
        assert design["properties"]["intent"]["enum"] == ["screening", "split_plot", "space_filling"]
        assert "space_filling" in design["properties"]["intent"]["description"]
        for field in (
            "cycle_factor",
            "panel_factor",
            "block",
            "days",
            "cycles_per_day",
            "reserve_days",
            "improvement",
            "outcome_unit",
            "n",
        ):
            assert field in design["properties"]
        assert design["properties"]["n"]["default"] == 8
        assert design["properties"]["centre_replicates"]["default"] == 3
        assert design["properties"]["reserve"]["default"] == 0
        space = _deref(schema, design["properties"]["search_space"])
        factor = _deref(schema, space["properties"]["parameters"]["items"])
        assert factor["required"] == ["name"]
        for field in ("name", "type", "min", "max", "unit"):
            assert field in factor["properties"]
        assert factor["properties"]["type"]["default"] == "float"
        assert "screening" in (tool.description or "")
        _assert_split_plot_schema(design)

    async def session() -> None:
        async with client_cls(build_server(object())) as client:
            await check(client)

    asyncio.run(session())


def test_expired_request_tells_the_host_to_read_the_ledger_before_a_new_write() -> None:
    from sator_os_engine.mcp.guidance import EXPIRED_REQUEST_ACTION

    projects, _transport = _http_projects(
        {
            ("POST", "/v1/projects/prj_a/observations"): (
                409,
                {"detail": {"reason": "expired request", "idempotency_key": "req-obs-1"}},
            )
        }
    )
    client_cls, _, _ = _mcp()

    async def session() -> dict[str, Any]:
        async with client_cls(build_server(projects)) as client:
            return _payload(await client.call_tool("record_observation", OBSERVATION_ARGS))

    refused = asyncio.run(session())
    assert refused["ok"] is False
    assert refused["code"] == "expired_request"
    assert refused["corrective_action"] == EXPIRED_REQUEST_ACTION
    assert "Retry this call with the same request_id" not in refused["corrective_action"]
    assert SENTINEL not in json.dumps(refused)


def test_list_observations_forwards_the_project_and_optional_filters() -> None:
    ledger = {
        "project_id": "prj_a",
        "revision": 3,
        "observations": [
            {
                "observation_id": "obs_a",
                "plan_id": "pln_a",
                "run_id": "R01",
                "measured_value": 42,
                "units": "MPa",
                "source": "bench sheet line 1",
                "measured_at": "2026-12-08T09:00:00+00:00",
                "planned_settings": {"binder_pct": 8},
                "actual_settings": {"binder_pct": 8},
            }
        ],
    }
    projects, transport = _http_projects({("GET", "/v1/projects/prj_a/observations"): (200, ledger)})
    client_cls, _, _ = _mcp()

    async def session() -> tuple[dict[str, Any], dict[str, Any]]:
        async with client_cls(build_server(projects)) as client:
            full = _payload(await client.call_tool("list_observations", {"project_id": "prj_a"}))
            scoped = _payload(
                await client.call_tool(
                    "list_observations",
                    {"project_id": "prj_a", "plan_id": "pln_a", "run_id": "R01"},
                )
            )
        return full, scoped

    full, scoped = asyncio.run(session())
    assert full["ok"] is True
    assert full["result"] == ledger
    assert scoped["result"]["revision"] == 3
    assert transport.seen[0]["method"] == "GET"
    assert transport.seen[0]["path"] == "/v1/projects/prj_a/observations"
    assert transport.seen[0]["query"] == {}
    assert transport.seen[1]["query"] == {"plan_id": "pln_a", "run_id": "R01"}
    assert SENTINEL not in json.dumps(full)


def _assert_split_plot_schema(design: dict[str, Any]) -> None:
    import jsonschema

    clause = design["allOf"][0]
    assert clause["then"]["required"] == ["cycle_factor", "panel_factor", "block", "days", "improvement"]
    factors = {
        "search_space": {
            "parameters": [
                {"name": "thickness", "min": 40, "max": 120},
                {"name": "temperature", "min": 40, "max": 80},
            ]
        }
    }
    valid = {
        "intent": "split_plot",
        "cycle_factor": "temperature",
        "panel_factor": "thickness",
        "block": "day",
        "days": 4,
        "improvement": "decrease",
        **factors,
    }
    validator = jsonschema.Draft202012Validator(design)
    validator.validate(valid)
    validator.validate(factors)
    validator.validate({"intent": "screening", **factors})
    bare = {"intent": "split_plot", **factors}
    assert list(validator.iter_errors(bare))
    for field in ("cycle_factor", "panel_factor", "block", "days", "improvement"):
        omitted = dict(valid)
        omitted.pop(field)
        assert list(validator.iter_errors(omitted))
        nulled = dict(valid)
        nulled[field] = None
        assert list(validator.iter_errors(nulled))


def test_omitted_design_defaults_are_sent_with_wire_names() -> None:
    from sator_os_engine.mcp.design import design_payload

    minimal = {
        "measure": "7-day compressive strength",
        "outcome_unit": "MPa",
        "search_space": {
            "parameters": [
                {"name": "binder_pct", "min": 8, "max": 16, "unit": "%"},
                {"name": "cure_temperature_c", "min": 40, "max": 80, "unit": "C"},
            ]
        },
    }
    approved = design_payload(minimal)
    assert approved["intent"] == "screening"
    assert "n" not in approved
    assert "centre_replicates" not in approved
    assert "reserve" not in approved
    assert "type" not in approved["search_space"]["parameters"][0]
    assert approved["search_space"]["parameters"][0]["min"] == 8
    assert type(approved["search_space"]["parameters"][0]["min"]) is int
    assert "seed" not in approved
    projects, transport = _http_projects(
        {("POST", "/v1/projects/prj_a/plans"): (201, {"plan_id": "pln_min", "revision": 2})}
    )

    async def check(client: Any) -> None:
        saved = _payload(
            await client.call_tool(
                "plan_initial_experiments",
                {
                    "project_id": "prj_a",
                    "expected_revision": 1,
                    "request_id": "req-plan-min",
                    "design": minimal,
                },
            )
        )
        assert saved["result"]["plan_id"] == "pln_min"

    _run(projects, check)
    assert transport.seen[0]["json"] == {"expected_revision": 1, "design": approved}
    assert transport.committed == ["/v1/projects/prj_a/plans"]
    oven = dict(minimal)
    oven["intent"] = "split_plot"
    oven["cycle_factor"] = "chamber_temperature_c"
    oven["panel_factor"] = "wet_film_thickness_um"
    oven["block"] = "day"
    oven["days"] = 4
    oven["improvement"] = "decrease"
    forwarded = design_payload(oven)
    assert forwarded["intent"] == "split_plot"
    assert forwarded["days"] == 4
    assert "n" not in forwarded
    assert "cycles_per_day" not in forwarded


def _deref(schema: dict[str, Any], node: Any) -> dict[str, Any]:
    seen = node
    while isinstance(seen, dict) and "$ref" in seen:
        name = str(seen["$ref"]).rsplit("/", 1)[-1]
        seen = schema["$defs"][name]
    assert isinstance(seen, dict)
    return seen


def test_stdio_lists_six_schemas_and_creates_a_project() -> None:
    asyncio.run(_stdio_create())


async def _stdio_create() -> None:
    client_cls, server_parameters, stdio_client = _mcp()
    seen: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            seen.append(
                {
                    "path": self.path,
                    "idempotency_key": self.headers.get("Idempotency-Key"),
                    "has_api_key": self.headers.get("x-api-key") == SENTINEL,
                    "json": json.loads(raw.decode()),
                }
            )
            body = json.dumps(
                {
                    "project_id": "prj_stdio",
                    "revision": 1,
                    "owner_id": "pilot-lab",
                    "title": "Two-factor panel screen",
                    "decision": "Which factor moves panel strength?",
                    "created_at": "2026-12-08T08:15:00+00:00",
                    "updated_at": "2026-12-08T08:15:00+00:00",
                    "expires_at": None,
                }
            ).encode()
            self.send_response(201)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread_error: list[BaseException] = []

    def serve() -> None:
        try:
            server.serve_forever()
        except BaseException as exc:  # pragma: no cover
            thread_error.append(exc)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    params = server_parameters(
        command=sys.executable,
        args=["-m", "sator_os_engine.mcp"],
        env={
            "SATOR_BASE_URL": f"http://127.0.0.1:{port}",
            "SATOR_API_KEY": SENTINEL,
        },
    )
    with tempfile.NamedTemporaryFile("w+", encoding="utf-8", delete=False) as err:
        try:
            async with client_cls(stdio_client(params, errlog=err)) as client:
                listed = await client.list_tools()
                names = [tool.name for tool in listed.tools]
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
                required = {tool.name: _schema(tool).get("required", []) for tool in listed.tools}
                assert required["create_project"] == ["title", "decision", "request_id"]
                assert required["list_projects"] == []
                assert required["open_project"] == ["project_id"]
                assert required["plan_initial_experiments"] == [
                    "project_id",
                    "expected_revision",
                    "request_id",
                    "design",
                ]
                assert required["list_pending_runs"] == ["project_id"]
                assert required["list_observations"] == ["project_id"]
                assert required["record_observation"] == [
                    "project_id",
                    "plan_id",
                    "run_id",
                    "expected_revision",
                    "request_id",
                    "actual_settings",
                    "measured_name",
                    "measured_value",
                    "units",
                    "measured_at",
                    "source",
                ]
                created = await client.call_tool(
                    "create_project",
                    {
                        "title": "Two-factor panel screen",
                        "decision": "Which factor moves panel strength?",
                        "request_id": "req-create-1",
                    },
                )
        finally:
            server.shutdown()
            thread.join(timeout=5)
            server.server_close()
            err.flush()
            err.seek(0)
            stderr_text = err.read()
            err_path = Path(err.name)
    err_path.unlink(missing_ok=True)

    assert thread_error == []
    assert not created.is_error
    body = _payload(created)
    assert body["ok"] is True
    assert body["result"]["project_id"] == "prj_stdio"
    assert body["result"]["revision"] == 1
    assert body["result"]["expires_at"] is None
    assert seen == [
        {
            "path": "/v1/projects",
            "idempotency_key": "req-create-1",
            "has_api_key": True,
            "json": {
                "title": "Two-factor panel screen",
                "decision": "Which factor moves panel strength?",
            },
        }
    ]
    assert SENTINEL not in stderr_text


def test_tools_forward_ids_keys_units_and_distinct_project_paths() -> None:
    plan_a = {
        "project_id": "prj_a",
        "plan_id": "pln_a",
        "revision": 2,
        "status": "ready",
        "run_ids": ["R01"],
        "pending_run_ids": ["R01"],
        "plan": {"status": "ready", "run_sheet": [{"run_id": "R01"}], "manager": {"summary": "One run is committed."}},
    }
    plan_b = {
        "project_id": "prj_b",
        "plan_id": "pln_b",
        "revision": 2,
        "status": "ready",
        "run_ids": ["R01"],
        "pending_run_ids": ["R01"],
        "plan": {"status": "ready", "run_sheet": [{"run_id": "R01"}], "manager": {"summary": "One run is committed."}},
    }
    opened = {
        "project_id": "prj_a",
        "revision": 2,
        "title": "Two-factor panel screen",
        "decision": "Which factor moves panel strength?",
        "expires_at": None,
        "pending_summary": {"pending_runs": 1, "plans_with_pending": 1},
        "plans": [
            {
                "plan_id": "pln_a",
                "status": "ready",
                "design": DESIGN,
                "plan": plan_a["plan"],
            }
        ],
    }
    pending = {
        "project_id": "prj_a",
        "revision": 2,
        "runs": [
            {
                "plan_id": "pln_a",
                "run_id": "R01",
                "physical_run_id": "pln_a:R01",
                "status": "pending",
                "settings": {"gap_mm": 0.0, "temp_c": 20.0},
                "units": {"gap_mm": "mm", "temp_c": "°C"},
                "measure": "panel strength",
                "outcome_unit": "MPa",
            }
        ],
    }
    recorded = {
        "observation_id": "obs_a",
        "project_id": "prj_a",
        "plan_id": "pln_a",
        "run_id": "R01",
        "revision": 3,
        "measured_name": "panel strength",
        "measured_value": 12.5,
        "units": "MPa",
        "measured_at": "2026-12-08T08:30:00+00:00",
        "source": "bench notebook p.4",
        "actual_settings": {"gap_mm": 0.2, "temp_c": 31.0},
        "planned_settings": {"gap_mm": 0.0, "temp_c": 20.0},
    }
    projects, transport = _http_projects(
        {
            ("POST", "/v1/projects"): (
                201,
                {
                    "project_id": "prj_a",
                    "revision": 1,
                    "owner_id": "pilot-lab",
                    "title": "Two-factor panel screen",
                    "decision": "Which factor moves panel strength?",
                    "created_at": "2026-12-08T08:15:00+00:00",
                    "updated_at": "2026-12-08T08:15:00+00:00",
                    "expires_at": None,
                },
            ),
            ("GET", "/v1/projects"): (200, {"projects": [{"project_id": "prj_a", "revision": 1}]}),
            ("GET", "/v1/projects/prj_a"): (200, opened),
            ("GET", "/v1/projects/prj_b"): (
                200,
                {
                    "project_id": "prj_b",
                    "revision": 1,
                    "pending_summary": {"pending_runs": 0, "plans_with_pending": 0},
                    "plans": [],
                },
            ),
            ("POST", "/v1/projects/prj_a/plans"): (201, plan_a),
            ("POST", "/v1/projects/prj_b/plans"): (201, plan_b),
            ("GET", "/v1/projects/prj_a/runs"): (200, pending),
            ("POST", "/v1/projects/prj_a/observations"): (201, recorded),
        }
    )

    async def check(client: Any) -> None:
        created = _payload(
            await client.call_tool(
                "create_project",
                {
                    "title": "Two-factor panel screen",
                    "decision": "Which factor moves panel strength?",
                    "request_id": "req-create-1",
                },
            )
        )
        assert created["result"]["project_id"] == "prj_a"
        assert created["result"]["revision"] == 1
        listed = _payload(await client.call_tool("list_projects", {}))
        assert listed["result"]["projects"][0]["project_id"] == "prj_a"
        opened_body = _payload(await client.call_tool("open_project", {"project_id": "prj_a"}))
        assert opened_body["result"]["pending_summary"]["pending_runs"] == 1
        assert opened_body["result"]["plans"][0]["design"] == DESIGN
        assert opened_body["result"]["plans"][0]["plan"]["run_sheet"][0]["run_id"] == "R01"
        other = _payload(await client.call_tool("open_project", {"project_id": "prj_b"}))
        assert other["result"]["project_id"] == "prj_b"
        first = _payload(
            await client.call_tool(
                "plan_initial_experiments",
                {
                    "project_id": "prj_a",
                    "expected_revision": 1,
                    "request_id": "req-plan-shared",
                    "design": DESIGN,
                },
            )
        )
        assert first["ok"] is True
        assert first["result"]["plan_id"] == "pln_a"
        assert first["result"]["run_ids"] == ["R01"]
        conflict = await client.call_tool(
            "plan_initial_experiments",
            {
                "project_id": "prj_b",
                "expected_revision": 1,
                "request_id": "req-plan-shared",
                "design": DESIGN,
            },
        )
        assert conflict.is_error is True
        conflict_body = _payload(conflict)
        assert conflict_body["code"] == "idempotency_conflict"
        assert "/v1/projects/prj_b/plans" not in transport.committed
        fresh = _payload(
            await client.call_tool(
                "plan_initial_experiments",
                {
                    "project_id": "prj_b",
                    "expected_revision": 1,
                    "request_id": "req-plan-b",
                    "design": DESIGN,
                },
            )
        )
        assert fresh["result"]["plan_id"] == "pln_b"
        assert "/v1/projects/prj_b/plans" in transport.committed
        pending_body = _payload(await client.call_tool("list_pending_runs", {"project_id": "prj_a"}))
        row = pending_body["result"]["runs"][0]
        assert row["physical_run_id"] == "pln_a:R01"
        assert row["units"]["temp_c"] == "°C"
        assert row["settings"]["gap_mm"] == 0.0
        saved = _payload(await client.call_tool("record_observation", OBSERVATION_ARGS))
        assert saved["result"]["observation_id"] == "obs_a"
        assert saved["result"]["revision"] == 3
        assert saved["result"]["units"] == "MPa"
        assert saved["result"]["actual_settings"]["temp_c"] == 31.0
        assert saved["result"]["planned_settings"]["temp_c"] == 20.0
        assert "replayed" not in saved["result"]

    _run(projects, check)
    plan_calls = [item for item in transport.seen if item["path"].endswith("/plans")]
    assert [item["path"] for item in plan_calls] == [
        "/v1/projects/prj_a/plans",
        "/v1/projects/prj_b/plans",
        "/v1/projects/prj_b/plans",
    ]
    assert plan_calls[0]["idempotency_key"] == "req-plan-shared"
    assert plan_calls[1]["idempotency_key"] == "req-plan-shared"
    assert plan_calls[2]["idempotency_key"] == "req-plan-b"
    assert plan_calls[0]["json"] == {"expected_revision": 1, "design": DESIGN}
    assert plan_calls[1]["json"] == plan_calls[0]["json"]
    assert plan_calls[2]["json"] == plan_calls[0]["json"]
    assert transport.committed.count("/v1/projects/prj_b/plans") == 1
    assert all(item["api_key"] == SENTINEL for item in transport.seen)
    observation = transport.seen[-1]
    assert observation["path"] == "/v1/projects/prj_a/observations"
    assert observation["idempotency_key"] == "req-obs-1"
    assert observation["json"]["units"] == "MPa"
    assert observation["json"]["source"] == "bench notebook p.4"
    pending_call = next(item for item in transport.seen if item["path"].endswith("/runs"))
    assert pending_call["query"] == {"status": "pending"}
    assert pending_call["idempotency_key"] is None


def test_same_run_label_on_two_plans_stays_distinct() -> None:
    class Book:
        def __init__(self) -> None:
            self.saved: list[str] = []

        def pending_runs(self, project_id: str) -> dict[str, Any]:
            runs = []
            for plan_id in ("pln_a", "pln_b"):
                if plan_id in self.saved:
                    continue
                runs.append(
                    {
                        "plan_id": plan_id,
                        "run_id": "R01",
                        "physical_run_id": f"{plan_id}:R01",
                        "status": "pending",
                    }
                )
            return {"project_id": project_id, "revision": 4, "runs": runs}

        def record_observation(
            self, project_id: str, observation: dict[str, Any], *, idempotency_key: str
        ) -> dict[str, Any]:
            self.saved.append(observation["plan_id"])
            return {
                "observation_id": "obs_a",
                "project_id": project_id,
                "plan_id": observation["plan_id"],
                "run_id": observation["run_id"],
                "revision": 5,
                "measured_name": observation["measured_name"],
                "measured_value": observation["measured_value"],
                "units": observation["units"],
                "measured_at": observation["measured_at"],
                "source": observation["source"],
                "actual_settings": observation["actual_settings"],
                "planned_settings": {"gap_mm": 0.0},
            }

    book = Book()

    async def check(client: Any) -> None:
        before = _payload(await client.call_tool("list_pending_runs", {"project_id": "prj_a"}))
        assert [(row["plan_id"], row["run_id"]) for row in before["result"]["runs"]] == [
            ("pln_a", "R01"),
            ("pln_b", "R01"),
        ]
        args = dict(OBSERVATION_ARGS)
        args["expected_revision"] = 4
        saved = _payload(await client.call_tool("record_observation", args))
        assert saved["result"]["plan_id"] == "pln_a"
        after = _payload(await client.call_tool("list_pending_runs", {"project_id": "prj_a"}))
        assert [(row["plan_id"], row["run_id"]) for row in after["result"]["runs"]] == [("pln_b", "R01")]

    _run(book, check)
    assert book.saved == ["pln_a"]


def test_needs_blocking_sheet_is_shown_with_zero_bookable_runs() -> None:
    class Book:
        def save_plan(
            self, project_id: str, design: dict[str, Any], *, expected_revision: int, idempotency_key: str
        ) -> dict[str, Any]:
            del design, idempotency_key
            return {
                "project_id": project_id,
                "plan_id": "pln_block",
                "revision": expected_revision + 1,
                "status": "needs_blocking",
                "run_ids": ["R01", "R02", "R03", "R04", "R05", "R06", "R07"],
                "pending_run_ids": [],
                "plan": {
                    "status": "needs_blocking",
                    "run_sheet": [{"run_id": "R01", "settings": {"temp_c": 20.0}}],
                    "reserved_slots": [{"slot": 8, "purpose": "follow-up", "run_id": None}],
                    "manager": {
                        "summary": "temp_c is hard to change. The shared cycle is the experimental unit.",
                        "effects_estimable": False,
                    },
                },
            }

    async def check(client: Any) -> None:
        saved = _payload(
            await client.call_tool(
                "plan_initial_experiments",
                {
                    "project_id": "prj_block",
                    "expected_revision": 1,
                    "request_id": "req-plan-block",
                    "design": DESIGN,
                },
            )
        )
        assert saved["result"]["run_ids"] == ["R01", "R02", "R03", "R04", "R05", "R06", "R07"]
        assert saved["result"]["pending_run_ids"] == []
        assert saved["result"]["plan"]["run_sheet"][0]["run_id"] == "R01"
        assert "hard to change" in saved["summary"]
        assert saved["bookable_run_ids"] == []
        assert "not bookable" in saved["notice"]

    _run(Book(), check)


def test_timeout_replay_uses_the_original_key_and_acknowledgement() -> None:
    class Book:
        def __init__(self) -> None:
            self.bound: dict[tuple[str, str], dict[str, Any]] = {}
            self.drop = True

        def record_observation(
            self, project_id: str, observation: dict[str, Any], *, idempotency_key: str
        ) -> dict[str, Any]:
            token = (f"/v1/projects/{project_id}/observations", idempotency_key)
            fingerprint = json.dumps(observation, sort_keys=True)
            stored = self.bound.get(token)
            if stored is not None:
                if stored["fingerprint"] != fingerprint:
                    raise _status_error(
                        409, {"reason": "idempotency conflict", "idempotency_key": idempotency_key}, token[0]
                    )
                return stored["ack"]
            ack = {
                "observation_id": "obs_once",
                "project_id": project_id,
                "plan_id": observation["plan_id"],
                "run_id": observation["run_id"],
                "revision": 3,
                "measured_name": observation["measured_name"],
                "measured_value": observation["measured_value"],
                "units": observation["units"],
                "measured_at": observation["measured_at"],
                "source": observation["source"],
                "actual_settings": observation["actual_settings"],
                "planned_settings": {"gap_mm": 0.2, "temp_c": 30.0},
            }
            self.bound[token] = {"fingerprint": fingerprint, "ack": ack}
            if self.drop:
                self.drop = False
                raise httpx.TimeoutException("timed out")
            return ack

    book = Book()

    async def check(client: Any) -> None:
        lost = _payload(await client.call_tool("record_observation", OBSERVATION_ARGS))
        assert lost["ok"] is False
        assert lost["code"] == "service_unavailable"
        assert "same request_id" in lost["corrective_action"]
        replayed = _payload(await client.call_tool("record_observation", OBSERVATION_ARGS))
        assert replayed["ok"] is True
        assert replayed["result"]["observation_id"] == "obs_once"
        assert replayed["result"]["revision"] == 3
        assert "replayed" not in replayed["result"]

    _run(book, check)
    assert len(book.bound) == 1


def test_conflicts_and_validation_errors_name_a_corrective_action() -> None:
    class Book:
        def __init__(self) -> None:
            self.writes = 0

        def record_observation(
            self, project_id: str, observation: dict[str, Any], *, idempotency_key: str
        ) -> dict[str, Any]:
            path = f"/v1/projects/{project_id}/observations"
            if observation["expected_revision"] != 3:
                raise _status_error(
                    409,
                    {
                        "reason": "revision conflict",
                        "current_revision": 3,
                        "expected_revision": observation["expected_revision"],
                    },
                    path,
                )
            if idempotency_key == "req-obs-1" and self.writes:
                raise _status_error(409, {"reason": "idempotency conflict", "idempotency_key": idempotency_key}, path)
            if observation["units"] != "MPa":
                raise _status_error(422, "units must match the plan outcome unit", path)
            self.writes += 1
            return {
                "observation_id": "obs_new",
                "project_id": project_id,
                "plan_id": observation["plan_id"],
                "run_id": observation["run_id"],
                "revision": 4,
                "measured_name": observation["measured_name"],
                "measured_value": observation["measured_value"],
                "units": observation["units"],
                "measured_at": observation["measured_at"],
                "source": observation["source"],
                "actual_settings": observation["actual_settings"],
                "planned_settings": {"gap_mm": 0.2, "temp_c": 30.0},
            }

        def open_project(self, project_id: str) -> dict[str, Any]:
            raise _status_error(404, "project not found", f"/v1/projects/{project_id}")

    book = Book()

    async def check(client: Any) -> None:
        stale = await client.call_tool("record_observation", OBSERVATION_ARGS)
        assert stale.is_error is True
        stale_body = _payload(stale)
        assert stale_body["code"] == "revision_conflict"
        assert stale_body["detail"]["current_revision"] == 3
        assert "expected_revision" in stale_body["corrective_action"]
        corrected = dict(OBSERVATION_ARGS)
        corrected["expected_revision"] = 3
        saved = _payload(await client.call_tool("record_observation", corrected))
        assert saved["result"]["observation_id"] == "obs_new"
        assert saved["result"]["revision"] == 4
        changed = dict(corrected)
        changed["measured_value"] = 13.0
        clash = await client.call_tool("record_observation", changed)
        assert clash.is_error is True
        clash_body = _payload(clash)
        assert clash_body["code"] == "idempotency_conflict"
        assert "original arguments" in clash_body["corrective_action"]
        bad_units = dict(corrected)
        bad_units["request_id"] = "req-obs-2"
        bad_units["units"] = "psi"
        invalid = _payload(await client.call_tool("record_observation", bad_units))
        assert invalid["code"] == "invalid_input"
        assert invalid["detail"] == "units must match the plan outcome unit"
        missing = _payload(await client.call_tool("open_project", {"project_id": "prj_missing"}))
        assert missing["code"] == "project_not_found"
        assert missing["detail"] == "project not found"

    _run(book, check)
    assert book.writes == 1


def test_integer_measurement_reaches_the_client_as_an_integer() -> None:
    """An integer result must not be widened to a float before the service sees it."""
    captured: list[dict[str, Any]] = []

    class Projects:
        def record_observation(self, project_id: str, observation: dict[str, Any], *, idempotency_key: str) -> dict:
            del project_id, idempotency_key
            captured.append(observation)
            return {"observation_id": "obs_int", "revision": 3, "measured_value": observation["measured_value"]}

    args = dict(OBSERVATION_ARGS)
    args["measured_value"] = 42
    args["actual_settings"] = {"gap_mm": 0.2, "temp_c": 31.5}

    async def check(client: Any) -> None:
        saved = _payload(await client.call_tool("record_observation", args))
        assert saved["ok"] is True

    _run(Projects(), check)
    assert type(captured[0]["measured_value"]) is int
    assert captured[0]["measured_value"] == 42
    assert type(captured[0]["actual_settings"]["temp_c"]) is float


def test_integer_settings_reach_the_client_as_integers() -> None:
    """Integer factor settings must not be widened to floats before the service sees them."""
    captured: list[dict[str, Any]] = []

    class Projects:
        def record_observation(self, project_id: str, observation: dict[str, Any], *, idempotency_key: str) -> dict:
            del project_id, idempotency_key
            captured.append(observation)
            return {"observation_id": "obs_set", "revision": 3}

    args = dict(OBSERVATION_ARGS)
    args["measured_value"] = 42.5
    args["actual_settings"] = {"gap_mm": 8, "temp_c": 40}

    async def check(client: Any) -> None:
        saved = _payload(await client.call_tool("record_observation", args))
        assert saved["ok"] is True

    _run(Projects(), check)
    assert type(captured[0]["actual_settings"]["gap_mm"]) is int
    assert type(captured[0]["actual_settings"]["temp_c"]) is int
    assert type(captured[0]["measured_value"]) is float


def test_decimal_measurement_and_settings_stay_decimals() -> None:
    captured: list[dict[str, Any]] = []

    class Projects:
        def record_observation(self, project_id: str, observation: dict[str, Any], *, idempotency_key: str) -> dict:
            del project_id, idempotency_key
            captured.append(observation)
            return {"observation_id": "obs_dec", "revision": 3}

    args = dict(OBSERVATION_ARGS)
    args["measured_value"] = 42.5
    args["actual_settings"] = {"gap_mm": 8.5, "temp_c": 40.5}

    async def check(client: Any) -> None:
        saved = _payload(await client.call_tool("record_observation", args))
        assert saved["ok"] is True

    _run(Projects(), check)
    assert type(captured[0]["measured_value"]) is float
    assert captured[0]["measured_value"] == 42.5
    assert type(captured[0]["actual_settings"]["gap_mm"]) is float


def test_boolean_measurement_is_rejected_before_the_service() -> None:
    """A boolean must not be coerced into a stored number."""
    captured: list[dict[str, Any]] = []

    class Projects:
        def record_observation(self, project_id: str, observation: dict[str, Any], *, idempotency_key: str) -> dict:
            del project_id, idempotency_key
            captured.append(observation)
            return {"observation_id": "obs_bool", "revision": 4}

    args = dict(OBSERVATION_ARGS)
    args["measured_value"] = True

    async def check(client: Any) -> None:
        listed = await client.list_tools()
        tool = next(item for item in listed.tools if item.name == "record_observation")
        schema = _schema(tool)
        assert schema["properties"]["measured_value"]["type"] == "number"
        assert "boolean" in schema["properties"]["measured_value"]["description"]
        assert schema["properties"]["actual_settings"]["additionalProperties"]["type"] == "number"
        assert "integer" in schema["properties"]["actual_settings"]["description"]
        rejected = _payload(await client.call_tool("record_observation", args))
        assert rejected["ok"] is False
        assert rejected["code"] == "invalid_input"
        setting = dict(args)
        setting["measured_value"] = 42
        setting["actual_settings"] = {"gap_mm": True, "temp_c": 40}
        rejected_setting = _payload(await client.call_tool("record_observation", setting))
        assert rejected_setting["code"] == "invalid_input"

    _run(Projects(), check)
    assert captured == []


def test_missing_credentials_do_not_open_a_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SATOR_BASE_URL", raising=False)
    monkeypatch.delenv("SATOR_API_KEY", raising=False)

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("HTTP client constructed without credentials")

    monkeypatch.setattr(httpx, "Client", refuse)

    async def check(client: Any) -> None:
        listed = await client.list_tools()
        assert len(listed.tools) == 13
        assert "book_candidate" in {tool.name for tool in listed.tools}
        failed = _payload(
            await client.call_tool(
                "create_project",
                {"title": "Two-factor panel screen", "decision": "Choose a level.", "request_id": "req-create-1"},
            )
        )
        assert failed["ok"] is False
        assert failed["code"] == "missing_credentials"
        assert "SATOR_BASE_URL" in failed["detail"]
        assert "SATOR_API_KEY" in failed["detail"]
        assert SENTINEL not in json.dumps(failed)

    _run(None, check)
