"""A constrained first batch keeps its declarations, and a short legal set books nothing."""

from __future__ import annotations

import asyncio

import httpx

from sator_os_engine.mcp.design import design_payload, saved_plan_schema
from sator_os_engine.mcp.server import _from_status, build_server
from sator_os_engine.study_guide import get_sator_guide

FACTORS = [
    {"name": "binder_fraction", "type": "float", "min": 0.2, "max": 0.8, "resolution": 0.1, "unit": "fraction"},
    {"name": "water_fraction", "type": "float", "min": 0.2, "max": 0.8, "resolution": 0.1, "unit": "fraction"},
]


def _design(step: float) -> dict:
    factors = []
    for factor in FACTORS:
        copied = dict(factor)
        copied["resolution"] = step
        factors.append(copied)
    return {
        "intent": "space_filling",
        "n": 4,
        "seed": 11,
        "centre_replicates": 0,
        "reserve": 0,
        "measure": "blend strength",
        "outcome_unit": "score",
        "search_space": {"parameters": factors},
        "sum_constraints": [{"indices": [0, 1], "target_sum": 1.0}],
        "ratio_constraints": [{"i": 0, "j": 1, "min_ratio": 0.5, "max_ratio": 2.0}],
    }


def test_space_filling_keeps_bounds_grid_sum_and_ratio() -> None:
    payload = design_payload(_design(0.05))
    assert payload["intent"] == "space_filling"
    assert payload["search_space"]["parameters"][0]["resolution"] == 0.05
    assert payload["search_space"]["parameters"][0]["min"] == 0.2
    assert payload["sum_constraints"][0]["target_sum"] == 1.0
    assert payload["ratio_constraints"][0]["min_ratio"] == 0.5
    assert design_payload({"n": 4, "search_space": {"parameters": FACTORS}})["intent"] == "screening"


def test_the_plan_schema_advertises_the_constrained_path() -> None:
    schema = saved_plan_schema()
    assert schema["properties"]["intent"]["enum"] == ["screening", "split_plot", "space_filling"]
    assert "sum_constraints" in schema["properties"]
    assert "ratio_constraints" in schema["properties"]
    assert "resolution" in schema["properties"]["search_space"]["properties"]["parameters"]["items"]["properties"]
    guide = get_sator_guide()
    assert "space_filling" in guide
    assert "batch_unfilled" in guide
    assert "sum_constraints" in guide


def test_a_short_legal_set_names_the_shortfall_and_books_nothing() -> None:
    shown = _from_status(
        httpx.Response(
            422,
            json={
                "detail": {
                    "available": 3,
                    "exhaustive": True,
                    "reason": "cannot provide 4 distinct legal runs",
                    "requested": 4,
                }
            },
        )
    )
    assert shown["code"] == "batch_unfilled"
    assert shown["detail"]["available"] == 3
    assert shown["detail"]["exhaustive"] is True
    assert "Nothing was booked" in shown["corrective_action"]
    search = _from_status(
        httpx.Response(422, json={"detail": {"reason": "optimizer could not search the saved region"}})
    )
    assert search["code"] == "search_failed"
    assert "Nothing was stored" in search["corrective_action"]
    inconclusive = _from_status(
        httpx.Response(
            422,
            json={
                "detail": {
                    "reason": "search did not find 4 distinct legal runs",
                    "requested": 4,
                    "found": 0,
                    "exhaustive": False,
                }
            },
        )
    )
    assert inconclusive["code"] == "search_inconclusive"
    assert "not a proven shortage" in inconclusive["corrective_action"]
    assert inconclusive["detail"]["exhaustive"] is False
    unresolved = _from_status(
        httpx.Response(
            422,
            json={
                "detail": {
                    "reason": "optimizer returned no candidate",
                    "physical_occupancy": {"status": "unresolved", "grid_enumerated": False},
                }
            },
        )
    )
    assert unresolved["code"] == "search_inconclusive"
    exhausted = _from_status(
        httpx.Response(
            422,
            json={
                "detail": {
                    "available": 0,
                    "exhaustive": True,
                    "feasible": 7,
                    "occupied": 7,
                    "reason": "saved region is exhausted",
                }
            },
        )
    )
    assert exhausted["code"] == "region_exhausted"
    assert "Nothing was stored" in exhausted["corrective_action"]
    solver = _from_status(
        httpx.Response(
            422,
            json={"detail": {"failure": "solver", "reason": "optimizer could not search the saved region"}},
        )
    )
    assert solver["code"] == "search_failed"
    assert solver["detail"]["failure"] == "solver"
    finished = _from_status(httpx.Response(422, json={"detail": {"reason": "optimizer returned no candidate"}}))
    assert finished["code"] == "no_candidate"
    stale = _from_status(httpx.Response(409, json={"detail": {"reason": "revision conflict", "current_revision": 6}}))
    assert stale["code"] == "revision_conflict"
    assert {shown["code"], inconclusive["code"], stale["code"]} == {
        "batch_unfilled",
        "search_inconclusive",
        "revision_conflict",
    }
    guide = get_sator_guide()
    assert "search_inconclusive" in guide
    assert "revision_conflict" in guide
    assert "region_exhausted" in guide
    assert "no_candidate" in guide
    assert "not available zero" in guide
    assert "already measured" in guide


def test_confirmed_exhaustion_is_not_an_inconclusive_search() -> None:
    exhausted = _from_status(
        httpx.Response(
            422,
            json={
                "detail": {
                    "available": 0,
                    "exhaustive": True,
                    "reason": "saved region is exhausted",
                }
            },
        )
    )
    inconclusive = _from_status(
        httpx.Response(
            422,
            json={
                "detail": {
                    "reason": "search did not find a legal run",
                    "exhaustive": False,
                    "found": 0,
                }
            },
        )
    )
    assert exhausted["code"] == "region_exhausted"
    assert exhausted["detail"]["available"] == 0
    assert "Nothing was stored" in exhausted["corrective_action"]
    assert inconclusive["code"] == "search_inconclusive"
    assert inconclusive["detail"]["found"] == 0
    assert exhausted["code"] != inconclusive["code"]


def test_a_bounds_contradiction_is_not_an_inconclusive_search() -> None:
    shown = _from_status(
        httpx.Response(
            422,
            json={
                "detail": {
                    "reason": "sum target is outside the attainable range",
                    "target": 1.0,
                    "minimum": 0.0,
                    "maximum": 0.2,
                    "bound": 0.2,
                    "side": "maximum",
                    "indices": [0, 1],
                    "factors": ["a", "b"],
                }
            },
        )
    )
    assert shown["code"] == "bounds_contradiction"
    assert shown["code"] != "search_inconclusive"
    assert "not an inconclusive search" in shown["corrective_action"]
    assert "bounds_contradiction" in get_sator_guide()


class _Books:
    def book_candidate(self, project_id: str, proposal_id: str, booking: dict, *, idempotency_key: str) -> dict:
        assert booking == {"expected_revision": 5, "candidate_id": "cnd_example"}
        assert idempotency_key == "book-1"
        return {
            "project_id": project_id,
            "proposal_id": proposal_id,
            "candidate_id": booking["candidate_id"],
            "run_id": "R03",
            "revision": 6,
            "pending": True,
            "settings": {"dose": 1.0},
            "units": {"dose": "step"},
            "predicted_objectives": [11.0],
        }


def test_book_candidate_returns_the_saved_run_without_sending_settings() -> None:
    server = build_server(_Books())
    result = asyncio.run(
        server.call_tool(
            "book_candidate",
            {
                "project_id": "prj_example",
                "proposal_id": "prp_example",
                "expected_revision": 5,
                "candidate_id": "cnd_example",
                "request_id": "book-1",
            },
        )
    )
    shown = result.structured_content
    assert shown["ok"] is True
    assert shown["result"]["run_id"] == "R03"
    assert shown["result"]["units"] == {"dose": "step"}
    assert shown["result"]["predicted_objectives"] == [11.0]
    assert "book_candidate" in get_sator_guide()


def test_an_incomplete_prediction_is_not_a_stored_draft() -> None:
    shown = _from_status(
        httpx.Response(
            422,
            json={
                "detail": {
                    "expected": 1,
                    "finite": False,
                    "found": None,
                    "reason": "optimizer returned an incomplete prediction",
                    "settings": {"dose": 1.0},
                }
            },
        )
    )
    assert shown["code"] == "incomplete_prediction"
    assert shown["detail"]["settings"] == {"dose": 1.0}
    assert "Nothing was stored" in shown["corrective_action"]
    guide = get_sator_guide()
    assert "incomplete_prediction" in guide
    assert "empty prediction list" in guide


class _Silent:
    def save_plan(self, project_id: str, design: dict, *, expected_revision: int, idempotency_key: str) -> dict:
        raise httpx.TimeoutException("timed out")


def test_a_timeout_is_unknown_and_not_a_search_result() -> None:
    server = build_server(_Silent())
    result = asyncio.run(
        server.call_tool(
            "plan_initial_experiments",
            {
                "project_id": "prj_example",
                "expected_revision": 1,
                "request_id": "plan-timeout",
                "design": _design(0.1),
            },
        )
    )
    shown = result.structured_content
    assert shown["ok"] is False
    assert shown["code"] == "service_unavailable"
    assert shown["code"] != "search_inconclusive"
    assert "unknown" in shown["corrective_action"]
    assert "same request_id" in shown["corrective_action"]
    assert "Reopen the project" in shown["corrective_action"]
    assert "unknown" in get_sator_guide()


class _Plans:
    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self.payload = None

    def save_plan(self, project_id: str, design: dict, *, expected_revision: int, idempotency_key: str) -> dict:
        self.payload = design
        request = httpx.Request("POST", "http://sator.test/plans")
        raise httpx.HTTPStatusError("unfilled", request=request, response=self.response)


def test_the_plan_tool_returns_the_service_shortfall() -> None:
    response = httpx.Response(
        422,
        json={"detail": {"reason": "cannot provide 4 distinct legal runs", "requested": 4, "available": 3}},
    )
    plans = _Plans(response)
    server = build_server(plans)
    result = asyncio.run(
        server.call_tool(
            "plan_initial_experiments",
            {
                "project_id": "prj_example",
                "expected_revision": 1,
                "request_id": "plan-short",
                "design": _design(0.1),
            },
        )
    )
    shown = result.structured_content
    assert shown["ok"] is False
    assert shown["code"] == "batch_unfilled"
    assert plans.payload["intent"] == "space_filling"
    assert plans.payload["sum_constraints"][0]["target_sum"] == 1.0
