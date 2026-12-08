"""First-batch factorial screening on the existing design route."""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sator_os_engine.core.optimizer.screening import (
    SCREENING_COMPARISON_METRIC,
    compare_screening_designs,
    contrast_report,
    curvature_follow_up,
    observations_from_sheet,
    screening_design,
)
from sator_os_engine.core.optimizer.space import snap_numeric
from sator_os_engine.settings import Settings, get_settings


def _coating_space() -> dict:
    return {
        "parameters": [
            {
                "name": "wet_film_thickness_um",
                "type": "float",
                "min": 40,
                "max": 120,
                "resolution": 1,
                "unit": "µm",
            },
            {
                "name": "chamber_temperature_c",
                "type": "float",
                "min": 40,
                "max": 80,
                "resolution": 1,
                "unit": "°C",
            },
            {
                "name": "relative_humidity_pct",
                "type": "float",
                "min": 30,
                "max": 70,
                "resolution": 1,
                "unit": "%",
            },
        ]
    }


def _coating_request(**overrides) -> dict:
    payload = {
        "intent": "screening",
        "n": 12,
        "seed": 7,
        "centre_replicates": 3,
        "reserve": 1,
        "measure": "drying time to the touch-dry endpoint",
        "outcome_unit": "min",
        "search_space": _coating_space(),
    }
    payload.update(overrides)
    return payload


def _plan(**overrides) -> dict:
    payload = _coating_request(**overrides)
    return screening_design(
        list(payload["search_space"]["parameters"]),
        int(payload["n"]),
        seed=payload.get("seed"),
        centre_replicates=int(payload["centre_replicates"]),
        reserve=int(payload["reserve"]),
        measure=payload.get("measure"),
        outcome_unit=payload.get("outcome_unit"),
        hold_fixed=payload.get("hold_fixed"),
        forbidden=payload.get("forbidden"),
        references=payload.get("references"),
        endpoint_source=payload.get("endpoint_source"),
        endpoint_scope=payload.get("endpoint_scope"),
        practical_margin=payload.get("practical_margin"),
        sum_constraints=payload.get("sum_constraints"),
        ratio_constraints=payload.get("ratio_constraints"),
        max_nonzero=payload.get("max_nonzero"),
        min_dose=payload.get("min_dose"),
    )


def test_twelve_slot_coating_plan_is_a_seeded_factorial():
    plan = _plan()
    again = _plan()
    assert plan == again
    assert plan["status"] == "ready"
    assert plan["manager"]["effects_estimable"] is True
    sheet = plan["run_sheet"]
    assert len(sheet) == 11
    assert plan["manager"]["committed"] == 11
    assert plan["manager"]["reserved"] == 1
    assert plan["manager"]["budget"] == 12
    assert plan["manager"]["committed"] + plan["manager"]["reserved"] == 12
    assert plan["manager"]["pure_error_df"] == 2
    assert plan["manager"]["model_rank"] == 9
    assert plan["manager"]["model_rank"] == plan["manager"]["model_columns"]

    corners = [row for row in sheet if row["role"] == "corner"]
    centres = [row for row in sheet if row["role"] == "centre"]
    assert len(corners) == 8
    assert len(centres) == 3
    assert [row["run_order"] for row in centres] == [3, 6, 9]
    assert [row["replicate_index"] for row in centres] == [1, 2, 3]
    assert len({row["replicate_group"] for row in centres}) == 1

    coded = {tuple(row["coded"][name] for name in _names()) for row in corners}
    assert coded == {tuple(signs) for signs in _signs()}
    for row in sheet:
        assert row["outcome"] is None
        assert row["measure"] == "drying time to the touch-dry endpoint"
        assert row["outcome_unit"] == "min"
        assert row["run_id"] == f"R{row['run_order']:02d}"
        for name, param in zip(_names(), _coating_space()["parameters"], strict=True):
            value = row["settings"][name]
            assert param["min"] <= value <= param["max"]
            assert row["units"][name] == param["unit"]
            assert value == pytest.approx(round(value))

    other = _plan(seed=8)
    assert [row["coded"] for row in other["run_sheet"]] != [row["coded"] for row in sheet]
    assert [row["run_order"] for row in other["run_sheet"] if row["role"] == "centre"] == [3, 6, 9]


def test_centre_repeats_share_settings_and_keep_their_identity():
    centres = [row for row in _plan()["run_sheet"] if row["role"] == "centre"]
    assert len(centres) == 3
    assert centres[0]["settings"] == centres[1]["settings"] == centres[2]["settings"]
    assert [row["replicate_index"] for row in centres] == [1, 2, 3]
    assert len({row["run_id"] for row in centres}) == 3


def test_collapsed_resolution_is_not_described_as_estimable():
    space = {
        "parameters": [
            {"name": "gap_mm", "type": "float", "min": 0.0, "max": 0.4, "resolution": 1.0, "unit": "mm"},
            {"name": "temp_c", "type": "float", "min": 20.0, "max": 40.0, "resolution": 1.0, "unit": "°C"},
        ]
    }
    plan = screening_design(space["parameters"], 8, seed=1, centre_replicates=3, reserve=0)
    assert plan["status"] == "levels_collapsed"
    assert plan["manager"]["effects_estimable"] is False
    assert plan["run_sheet"] == []
    assert plan["candidates"] == []
    assert "gap_mm" in plan["manager"]["summary"]


def test_snapped_levels_are_the_settings_that_are_tested():
    params = [
        {"name": "a", "type": "float", "min": 0.0, "max": 5.0, "resolution": 2.0, "unit": "mm"},
        {"name": "b", "type": "float", "min": 0.0, "max": 10.0, "resolution": 2.0, "unit": "mm"},
    ]
    plan = screening_design(params, 8, seed=2, centre_replicates=1, reserve=0)
    high = snap_numeric(np.array([5.0, 10.0]), params)
    assert plan["status"] == "ready"
    assert plan["coding"][0]["tested_high"] == pytest.approx(float(high[0]))
    assert plan["coding"][0]["tested_high"] != pytest.approx(5.0)
    for row in plan["run_sheet"]:
        assert row["settings"]["a"] in {0.0, plan["coding"][0]["tested_centre"], plan["coding"][0]["tested_high"]}


def test_insufficient_budget_names_the_shortfall_and_a_factor_to_hold():
    short = _plan(n=6, reserve=1)
    assert short["status"] == "insufficient_budget"
    assert short["run_sheet"] == []
    assert short["manager"]["effects_estimable"] is False
    assert short["manager"]["minimum_runs"] == 11
    assert short["manager"]["shortfall"] == 6
    questions = short["manager"]["narrower_questions"]
    assert any(item["hold_fixed"] == ["relative_humidity_pct"] for item in questions)

    chosen = _plan(n=9, reserve=1, hold_fixed=["relative_humidity_pct"])
    assert chosen["status"] == "ready"
    assert chosen["manager"]["effects_estimable"] is True
    assert {row["settings"]["relative_humidity_pct"] for row in chosen["run_sheet"]} == {50.0}
    assert chosen["manager"]["committed"] == 7
    assert chosen["manager"]["committed"] + chosen["manager"]["reserved"] == 9
    varied = {
        (row["settings"]["wet_film_thickness_um"], row["settings"]["chamber_temperature_c"])
        for row in chosen["run_sheet"]
        if row["role"] == "corner"
    }
    assert varied == {(40.0, 40.0), (40.0, 80.0), (120.0, 40.0), (120.0, 80.0)}


def test_sum_constraint_is_not_projected_into_a_factorial():
    plan = _plan(sum_constraints=[{"indices": [0, 1, 2], "target_sum": 1.0}])
    assert plan["status"] == "incompatible"
    assert plan["manager"]["effects_estimable"] is False
    assert plan["candidates"] == []
    assert "space_filling" in plan["manager"]["summary"]
    assert "project" in plan["manager"]["summary"].lower()


def test_forbidden_corner_is_not_moved_and_is_not_estimable():
    plan = _plan(forbidden=[{"wet_film_thickness_um": 120, "chamber_temperature_c": 80, "relative_humidity_pct": 70}])
    assert plan["status"] == "infeasible_corner"
    assert plan["manager"]["effects_estimable"] is False
    assert plan["candidates"] == []
    assert "120" in plan["manager"]["summary"]


def test_categorical_factor_points_at_the_existing_coverage_design():
    params = _coating_space()["parameters"][:2] + [
        {"name": "resin", "type": "categorical", "choices": ["a", "b"], "unit": ""}
    ]
    plan = screening_design(params, 12, seed=1, centre_replicates=3, reserve=1)
    assert plan["status"] == "incompatible"
    assert plan["candidates"] == []
    assert "space_filling" in plan["manager"]["summary"]


def test_hard_to_change_factor_flags_split_plot_and_does_not_claim_contrasts():
    params = [dict(item) for item in _coating_space()["parameters"]]
    params[2]["hard_to_change"] = True
    plan = screening_design(
        params,
        12,
        seed=7,
        centre_replicates=3,
        reserve=1,
        measure="drying time to the touch-dry endpoint",
    )
    assert plan["status"] == "needs_blocking"
    assert plan["manager"]["effects_estimable"] is False
    assert len(plan["run_sheet"]) == 11
    text = plan["manager"]["summary"].lower()
    assert "split-plot" in text or "blocking" in text


def test_rules_record_source_unit_and_scope():
    params = _attributed_space()
    params[2]["hard_to_change"] = True
    reference = {
        "name": "standard panel",
        "settings": {
            "wet_film_thickness_um": 80,
            "chamber_temperature_c": 60,
            "relative_humidity_pct": 50,
        },
        "source": "work instruction WI-4",
        "scope": _SCOPE,
    }
    forbidden = {
        "settings": {
            "wet_film_thickness_um": 120,
            "chamber_temperature_c": 80,
            "relative_humidity_pct": 70,
        },
        "source": "defect note DN-3",
        "scope": _SCOPE,
        "unit": "mixed",
    }
    plan = screening_design(
        params,
        12,
        seed=7,
        centre_replicates=3,
        reserve=1,
        measure="drying time to the touch-dry endpoint",
        outcome_unit="min",
        endpoint_source="lab method TM-14",
        endpoint_scope=_SCOPE,
        references=[reference],
        practical_margin=1.0,
    )
    assert plan["practical_margin"] == 1.0
    assert plan["unattributed"] == []
    thickness = next(rule for rule in plan["rules"] if rule["applies_to"] == "wet_film_thickness_um")
    assert thickness["kind"] == "range"
    assert thickness["unit"] == "µm"
    assert thickness["source"] == "pilot coater sheet PC-2"
    assert thickness["scope"] == _SCOPE
    endpoint = next(rule for rule in plan["rules"] if rule["kind"] == "endpoint")
    assert endpoint["unit"] == "min"
    assert endpoint["source"] == "lab method TM-14"
    assert endpoint["scope"] == _SCOPE
    hard = next(rule for rule in plan["rules"] if rule["kind"] == "hard_to_change")
    assert hard["applies_to"] == "relative_humidity_pct"
    assert hard["source"] and hard["scope"] and hard["unit"]
    reference_rule = next(rule for rule in plan["rules"] if rule["kind"] == "reference")
    assert reference_rule["matches_runs"]
    assert plan["status"] == "needs_blocking"
    blocked = screening_design(
        params,
        12,
        seed=7,
        centre_replicates=3,
        reserve=1,
        measure="drying time to the touch-dry endpoint",
        outcome_unit="min",
        endpoint_source="lab method TM-14",
        endpoint_scope=_SCOPE,
        forbidden=[forbidden],
    )
    forbidden_rule = next(rule for rule in blocked["rules"] if rule["kind"] == "forbidden")
    assert forbidden_rule["source"] == "defect note DN-3"
    assert blocked["status"] == "infeasible_corner"

    gap = screening_design(
        _coating_space()["parameters"],
        12,
        seed=7,
        centre_replicates=3,
        reserve=1,
        measure="drying time to the touch-dry endpoint",
        outcome_unit="min",
    )
    assert any(item["kind"] == "endpoint" and "source" in item["missing"] for item in gap["unattributed"])
    assert gap["status"] == "ready"


def test_practical_margin_is_required_before_a_contrast_is_actionable():
    outcomes = _exact_outcomes(_plan())
    reported = contrast_report(_plan(practical_margin=1.0), outcomes)
    assert reported["practical_margin"] == 1.0
    assert "wet_film_thickness_um" in reported["actionable"]
    assert "wet_film_thickness_um*relative_humidity_pct" in reported["actionable"]
    assert "chamber_temperature_c*relative_humidity_pct" not in reported["actionable"]
    assert reported["curvature_actionable"] is True
    stricter = contrast_report(_plan(practical_margin=4.0), outcomes)
    assert stricter["effects"]["relative_humidity_pct"] == pytest.approx(6.0)
    assert stricter["effects"]["wet_film_thickness_um*relative_humidity_pct"] == pytest.approx(3.0)
    assert "relative_humidity_pct" in stricter["actionable"]
    assert "wet_film_thickness_um*relative_humidity_pct" not in stricter["actionable"]
    undeclared = contrast_report(_plan(), outcomes)
    assert undeclared["supported"]
    assert undeclared["actionable"] == []
    assert undeclared["curvature_actionable"] is False


def test_completed_sheet_becomes_observations_and_names_curvature():
    plan = _plan()
    outcomes = _exact_outcomes(plan)
    for row, value in zip(plan["run_sheet"], outcomes, strict=True):
        row["outcome"] = value
    observed = observations_from_sheet(plan)
    assert len(observed["X"]) == 11
    assert len(observed["Y"]) == 11
    assert observed["Y"][0] == [outcomes[0]]
    report = contrast_report(plan, outcomes)
    assert report["pure_error_df"] == 2
    assert report["coefficients"]["wet_film_thickness_um"] == pytest.approx(4.0)
    assert report["coefficients"]["chamber_temperature_c"] == pytest.approx(-6.0)
    assert report["coefficients"]["relative_humidity_pct"] == pytest.approx(3.0)
    assert report["coefficients"]["wet_film_thickness_um*relative_humidity_pct"] == pytest.approx(1.5)
    assert report["curvature"] == pytest.approx(5.0)
    assert "wet_film_thickness_um" in report["supported"]
    assert "chamber_temperature_c*relative_humidity_pct" not in report["supported"]
    follow = curvature_follow_up(plan)
    assert len(follow["runs"]) == 3
    assert {row["varies"] for row in follow["runs"]} == set(_names())


def test_comparison_uses_the_predeclared_metric_and_the_same_budget():
    result = compare_screening_designs(
        _coating_space()["parameters"],
        budget=12,
        reserve=1,
        centre_replicates=3,
        seed=7,
        coefficients={
            "wet_film_thickness_um": 4.0,
            "chamber_temperature_c": -6.0,
            "relative_humidity_pct": 3.0,
            "wet_film_thickness_um*chamber_temperature_c": 0.0,
            "wet_film_thickness_um*relative_humidity_pct": 1.5,
            "chamber_temperature_c*relative_humidity_pct": 0.0,
            "wet_film_thickness_um*chamber_temperature_c*relative_humidity_pct": 0.0,
        },
        noise_sd=1.0,
        n_realizations=25,
        realization_seed=11,
    )
    assert result["metric"] == SCREENING_COMPARISON_METRIC == "factorial_contrast_rmse"
    assert result["origin"] == "synthetic"
    assert result["factorial"]["physical_runs"] == result["sobol"]["physical_runs"] == 11
    assert result["factorial"]["reserve"] == result["sobol"]["reserve"] == 1
    assert result["factorial"]["model_rank"] == 8
    assert result["factorial"]["pure_error_df"] == 2
    assert result["sobol"]["pure_error_df"] == 0
    assert result["factorial"]["mean_rmse"] < result["sobol"]["mean_rmse"]
    again = compare_screening_designs(
        _coating_space()["parameters"],
        budget=12,
        reserve=1,
        centre_replicates=3,
        seed=7,
        coefficients={
            "wet_film_thickness_um": 4.0,
            "chamber_temperature_c": -6.0,
            "relative_humidity_pct": 3.0,
            "wet_film_thickness_um*chamber_temperature_c": 0.0,
            "wet_film_thickness_um*relative_humidity_pct": 1.5,
            "chamber_temperature_c*relative_humidity_pct": 0.0,
            "wet_film_thickness_um*chamber_temperature_c*relative_humidity_pct": 0.0,
        },
        noise_sd=1.0,
        n_realizations=25,
        realization_seed=11,
    )
    assert again["factorial"]["mean_rmse"] == result["factorial"]["mean_rmse"]


def test_forbidden_centre_is_not_an_executable_run(monkeypatch):
    body = _post_design(
        monkeypatch,
        {
            "intent": "screening",
            "n": 12,
            "seed": 7,
            "centre_replicates": 3,
            "reserve": 1,
            "search_space": {"parameters": _box(("x", "y"))},
            "forbidden": [{"x": 1, "y": 1}],
        },
    )
    assert body["manager"]["effects_estimable"] is False
    assert _forbidden_hits(body["run_sheet"], {"x": 1, "y": 1}) == []
    blocked = [item for item in body["blocked_runs"] if item["role"] == "centre"]
    assert blocked
    assert blocked[0]["settings"]["x"] == pytest.approx(1)
    assert blocked[0]["settings"]["y"] == pytest.approx(1)
    assert "centre" in body["manager"]["summary"].lower()


def test_forbidden_check_uses_the_held_factor_on_the_final_row(monkeypatch):
    blocked = _post_design(
        monkeypatch,
        {
            "intent": "screening",
            "n": 12,
            "seed": 7,
            "centre_replicates": 3,
            "reserve": 1,
            "hold_fixed": ["z"],
            "search_space": {"parameters": _box(("x", "y", "z"))},
            "forbidden": [{"x": 2, "y": 2, "z": 1}],
        },
    )
    assert blocked["manager"]["effects_estimable"] is False
    assert _forbidden_hits(blocked["run_sheet"], {"x": 2, "y": 2, "z": 1}) == []
    corner = next(item for item in blocked["blocked_runs"] if item["role"] == "corner")
    assert corner["settings"]["z"] == pytest.approx(1)
    assert "z=1" in blocked["manager"]["summary"] or "z = 1" in blocked["manager"]["summary"]

    allowed = _post_design(
        monkeypatch,
        {
            "intent": "screening",
            "n": 12,
            "seed": 7,
            "centre_replicates": 3,
            "reserve": 1,
            "hold_fixed": ["z"],
            "search_space": {"parameters": _box(("x", "y", "z"))},
            "forbidden": [{"z": 0}],
        },
    )
    assert allowed["status"] == "ready"
    assert allowed["manager"]["effects_estimable"] is True
    assert allowed["blocked_runs"] == []
    assert {row["settings"]["z"] for row in allowed["run_sheet"]} == {1.0}


def test_curvature_follow_up_respects_a_forbidden_midpoint():
    plan = screening_design(
        _box(("x", "y"), high=4),
        8,
        seed=7,
        centre_replicates=3,
        reserve=1,
        forbidden=[{"x": 3, "y": 2}],
    )
    assert plan["status"] == "ready"
    follow = curvature_follow_up(plan)
    assert _forbidden_hits(follow["runs"], {"x": 3, "y": 2}) == []
    assert follow["reserve"] == plan["manager"]["reserved"] == 1
    assert follow["additional_slots"] == 1
    assert any("forbidden" in row["purpose"].lower() for row in follow["runs"])
    for row in follow["runs"]:
        assert row["settings"]["x"] != pytest.approx(2) or row["settings"]["y"] != pytest.approx(2)


def test_linear_response_has_no_curvature_when_the_centre_snaps_off_the_midpoint():
    plan = screening_design(
        [
            {"name": "x", "type": "float", "min": 0, "max": 6, "resolution": 2, "unit": "mm"},
            {"name": "y", "type": "float", "min": 0, "max": 4, "resolution": 1, "unit": "mm"},
        ],
        8,
        seed=7,
        centre_replicates=3,
        reserve=0,
    )
    assert plan["status"] == "ready"
    x_level = next(level for level in plan["coding"] if level["name"] == "x")
    assert x_level["tested_low"] == pytest.approx(0)
    assert x_level["tested_centre"] == pytest.approx(4)
    assert x_level["tested_high"] == pytest.approx(6)
    outcomes = [float(row["settings"]["x"]) for row in plan["run_sheet"]]
    report = contrast_report(plan, outcomes)
    assert report["curvature"] == pytest.approx(0, abs=1e-8)
    assert report["curvature_actionable"] is False


def test_hard_to_change_treatment_list_cannot_support_a_contrast_claim():
    params = [dict(item) for item in _coating_space()["parameters"]]
    params[1]["hard_to_change"] = True
    plan = screening_design(params, 12, seed=7, centre_replicates=3, reserve=1, practical_margin=1.0)
    assert plan["status"] == "needs_blocking"
    assert plan["manager"]["effects_estimable"] is False
    report = contrast_report(plan, [float(index) for index in range(len(plan["run_sheet"]))])
    assert report["estimable"] is False
    assert report["actionable"] == []
    assert report["supported"] == []
    assert "cycle" in report["reason"].lower()


def test_curvature_standard_error_uses_the_physical_centre_weights():
    plan = screening_design(
        [
            {"name": "x", "type": "float", "min": 0, "max": 6, "resolution": 2, "unit": "mm"},
            {"name": "y", "type": "float", "min": 0, "max": 4, "resolution": 1, "unit": "mm"},
        ],
        8,
        seed=7,
        centre_replicates=3,
        reserve=0,
        practical_margin=1.0,
    )
    centre_values = [-1.0, 0.0, 1.0]
    cursor = 0
    outcomes = []
    for row in plan["run_sheet"]:
        if row["role"] == "centre":
            outcomes.append(centre_values[cursor])
            cursor += 1
        else:
            outcomes.append(0.0)
    report = contrast_report(plan, outcomes)
    assert report["curvature_standard_error"] == pytest.approx(0.781736, abs=1e-6)
    assert report["curvature_standard_error"] != pytest.approx(0.763763, abs=1e-5)


def test_design_route_screens_and_still_space_fills(monkeypatch):
    monkeypatch.setenv("SATOR_API_KEY", "test-key")
    get_settings.cache_clear()
    app = create_app()
    with TestClient(app) as client:
        screened = client.post("/v1/design", json=_coating_request(), headers={"x-api-key": "test-key"})
        legacy = client.post(
            "/v1/design",
            json={
                "n": 5,
                "seed": 3,
                "search_space": {
                    "parameters": [
                        {"name": "a", "type": "float", "min": 0.0, "max": 1.0},
                        {"name": "b", "type": "float", "min": 0.0, "max": 1.0},
                        {"name": "c", "type": "float", "min": 0.0, "max": 1.0},
                    ]
                },
                "sum_constraints": [{"indices": [0, 1, 2], "target_sum": 1.0}],
                "max_nonzero": 2,
            },
            headers={"x-api-key": "test-key"},
        )
        short = client.post(
            "/v1/design",
            json=_coating_request(n=6, reserve=1),
            headers={"x-api-key": "test-key"},
        )
    assert screened.status_code == 200, screened.text
    body = screened.json()
    assert body["status"] == "ready"
    assert len(body["run_sheet"]) == 11
    assert legacy.status_code == 200, legacy.text
    legacy_body = legacy.json()
    assert set(legacy_body) == {"candidates", "X", "diagnostics"}
    assert len(legacy_body["candidates"]) == 5
    for row in legacy_body["candidates"]:
        assert abs(row["a"] + row["b"] + row["c"] - 1.0) < 1e-5
    assert short.status_code == 200
    assert short.json()["status"] == "insufficient_budget"


def test_client_posts_the_screening_payload_to_the_design_route():
    import httpx

    from sator_os_engine.client import SatorClient

    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content.decode())
        return httpx.Response(200, json={"status": "ready"})

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://sator.test")
    with SatorClient("http://sator.test", "lab-key", http=http) as client:
        client.design(_coating_request())
    assert seen["path"] == "/v1/design"
    assert seen["body"]["intent"] == "screening"
    assert seen["body"]["n"] == 12


_SCOPE = "acrylic clearcoat on pilot coater PC-2"


def _attributed_space() -> list[dict]:
    params = _coating_space()["parameters"]
    for param in params:
        param["source"] = "pilot coater sheet PC-2"
        param["scope"] = _SCOPE
    return params


def _box(names: tuple[str, ...], *, low: float = 0, high: float = 2) -> list[dict]:
    return [{"name": name, "type": "float", "min": low, "max": high, "unit": "mm"} for name in names]


def _post_design(monkeypatch, payload: dict) -> dict:
    monkeypatch.setenv("SATOR_API_KEY", "test-key")
    get_settings.cache_clear()
    with TestClient(create_app()) as client:
        response = client.post("/v1/design", json=payload, headers={"x-api-key": "test-key"})
    assert response.status_code == 200, response.text
    return response.json()


def _forbidden_hits(rows: list[dict], forbidden: dict[str, float]) -> list[dict]:
    hits = []
    for row in rows:
        settings = row.get("settings") or row
        if all(settings.get(name) == pytest.approx(value) for name, value in forbidden.items()):
            hits.append(row)
    return hits


def _names() -> list[str]:
    return [item["name"] for item in _coating_space()["parameters"]]


def _signs() -> list[tuple[int, int, int]]:
    signs = []
    for index in range(8):
        signs.append(tuple(1 if (index >> bit) & 1 else -1 for bit in range(3)))
    return signs


def _exact_outcomes(plan: dict) -> list[float]:
    weights = {
        "wet_film_thickness_um": 4.0,
        "chamber_temperature_c": -6.0,
        "relative_humidity_pct": 3.0,
        "wet_film_thickness_um*relative_humidity_pct": 1.5,
    }
    outcomes = []
    for row in plan["run_sheet"]:
        coded = row["coded"]
        value = 25.0
        for name, weight in weights.items():
            parts = name.split("*")
            term = 1.0
            for part in parts:
                term *= coded[part]
            value += weight * term
        if row["role"] == "centre":
            value += 5.0
        outcomes.append(value)
    return outcomes


def create_app():
    from sator_os_engine.api.app import create_app as _create_app

    return _create_app(Settings())
