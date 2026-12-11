"""The follow-up tool submits a proposal request and returns the stored batch."""

from __future__ import annotations

import asyncio
import json

import httpx

from sator_os_engine.mcp.follow_up import ProposalInputError, proposal_body
from sator_os_engine.mcp.projects import ProjectHttpClient, ProposalRoute
from sator_os_engine.mcp.server import build_server
from sator_os_engine.study_guide import get_sator_guide

STORED = {
    "proposal_id": "prp_example",
    "project_id": "prj_example",
    "plan_id": "pln_example",
    "revision": 6,
    "status": "proposed",
    "started": False,
    "pending": False,
    "becomes_pending": (
        "A proposed run is not pending and has not started. "
        "It enters the pending queue only when a later booking inserts a bookable run."
    ),
    "candidates": [
        {
            "candidate_id": "cnd_example",
            "run_id": "S01",
            "settings": {"gap_mm": 0.4, "temp_c": 35.0},
            "predicted_objectives": {"panel strength": 1.0},
            "started": False,
            "pending": False,
        }
    ],
    "pending_run_ids": ["R04"],
    "measured_count": 3,
}


def test_the_request_matches_the_published_body() -> None:
    body = proposal_body(
        expected_revision=5,
        objectives={"panel strength": {"goal": "maximize"}},
    )
    assert body == {
        "expected_revision": 5,
        "objectives": {"panel strength": {"goal": "maximize"}},
    }
    assert "plan_id" not in body
    assert "optimization_config" not in body


def test_a_missing_objective_is_named_before_any_service_call() -> None:
    try:
        proposal_body(expected_revision=5, objectives={})
    except ProposalInputError as exc:
        assert "objective" in str(exc)
    else:
        raise AssertionError("empty objectives were accepted")


def test_the_http_client_posts_the_proposal_route() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["method"] = request.method
        seen["key"] = request.headers["Idempotency-Key"]
        seen["body"] = json.loads(request.content.decode())
        return httpx.Response(201, json=STORED)

    client = ProjectHttpClient(
        "http://sator.test",
        "proposal-test-key",
        http=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://sator.test"),
    )
    saved = client.propose_follow_up(
        "prj_example",
        {"expected_revision": 5, "objectives": {"panel strength": {"goal": "maximize"}}},
        idempotency_key="proposal-batch",
    )
    assert seen["path"] == "/v1/projects/prj_example/proposals"
    assert seen["method"] == "POST"
    assert seen["key"] == "proposal-batch"
    assert saved["proposal_id"] == "prp_example"
    assert saved["pending"] is False
    assert saved["started"] is False
    assert saved["candidates"][0]["run_id"] == "S01"


def test_an_older_client_uses_the_same_route() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        if request.method == "GET":
            return httpx.Response(200, json={"project_id": "prj_example", "revision": 6, "proposals": [STORED]})
        return httpx.Response(201, json=STORED)

    class OlderClient:
        def open_project(self, project_id: str) -> dict[str, str]:
            return {"project_id": project_id}

    route = ProposalRoute(
        OlderClient(),
        "http://sator.test",
        "proposal-test-key",
        http=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://sator.test"),
    )
    saved = route.propose_follow_up(
        "prj_example",
        {"expected_revision": 5, "objectives": {"panel strength": {"goal": "maximize"}}},
        idempotency_key="proposal-batch",
    )
    listed = route.list_proposals("prj_example")
    assert seen["path"] == "/v1/projects/prj_example/proposals"
    assert saved["status"] == "proposed"
    assert listed["proposals"][0]["candidates"][0]["candidate_id"] == "cnd_example"
    assert route.open_project("prj_example")["project_id"] == "prj_example"


class _Service:
    def __init__(self) -> None:
        self.pending_calls = 0

    def propose_follow_up(self, project_id: str, proposal: dict, *, idempotency_key: str) -> dict:
        assert project_id == "prj_example"
        assert idempotency_key == "proposal-batch"
        assert proposal["expected_revision"] == 5
        return STORED

    def list_pending_runs(self, project_id: str) -> dict:
        self.pending_calls += 1
        return {"project_id": project_id, "runs": []}


def test_the_tool_copies_the_stored_batch_and_does_not_book() -> None:
    service = _Service()
    server = build_server(service)
    result = asyncio.run(
        server.call_tool(
            "propose_follow_up",
            {
                "project_id": "prj_example",
                "expected_revision": 5,
                "request_id": "proposal-batch",
                "objectives": {"panel strength": {"goal": "maximize"}},
            },
        )
    )
    shown = result.structured_content
    assert shown["ok"] is True
    assert shown["result"]["pending"] is False
    assert shown["result"]["started"] is False
    assert shown["result"]["proposal_id"] == "prp_example"
    assert shown["result"]["candidates"][0]["pending"] is False
    assert service.pending_calls == 0


def test_the_guide_describes_the_registered_follow_up_workflow() -> None:
    guide = get_sator_guide()
    assert "propose_follow_up" in guide
    assert "list_proposals" in guide
    assert "pending is false" in guide
    assert "does not book" in guide
    assert (
        guide.index("request a follow-up")
        < guide.index("Then read that stored proposal")
        < guide.index("Then book one candidate")
    )
    server = build_server()
    names = [tool.name for tool in asyncio.run(server.list_tools())]
    assert names[-4:] == ["propose_follow_up", "list_proposals", "book_candidate", "get_sator_guide"]
    assert len(names) == 13


def test_the_tool_list_matches_the_guide_inputs() -> None:
    phrases = (
        "2026-12-10T21:50:00+02:00",
        "laboratory clock",
        "receipt time",
        "unspecified",
        '{"strength": {"goal": "maximize"}}',
        "ask before",
        "reconcile the study, plan, run identity and actual settings",
        "ask which run was actually executed",
        "Do not assign a reading to the first pending run",
        "Do not create another study to make the sheet match the readings",
        "The planned settings stay the plan",
        "no separate historical-intake operation",
    )
    guide = get_sator_guide()
    for phrase in phrases:
        assert phrase in guide
    listed = {tool.name: tool for tool in asyncio.run(build_server().list_tools())}
    record = listed["record_observation"]
    proposal = listed["propose_follow_up"]
    record_text = "\n".join(
        [
            record.description or "",
            json.dumps(_schema(record)),
        ]
    )
    proposal_text = "\n".join(
        [
            proposal.description or "",
            json.dumps(_schema(proposal)),
        ]
    )
    for phrase in (
        "2026-12-10T21:50:00+02:00",
        "laboratory clock",
        "receipt time",
        "unspecified",
        "reconcile the study, plan, run identity and actual settings",
        "ask which run was actually executed",
        "first pending run",
        "Do not create another study to make the sheet match the readings",
        "The planned settings stay the plan",
        "no separate historical-intake operation",
    ):
        assert phrase in record_text
    for phrase in ('{"strength": {"goal": "maximize"}}', "minimize", "ask before"):
        assert phrase in proposal_text
    assert proposal_text.count("null goal") >= 1


def _schema(tool: object) -> dict:
    raw = tool.input_schema
    if isinstance(raw, dict):
        return raw
    return raw.model_dump(mode="json", by_alias=True, exclude_none=True)
