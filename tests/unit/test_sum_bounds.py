"""Impossible sums are refused before the sampler on the public design route."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from torch.quasirandom import SobolEngine

from sator_os_engine.core.optimizer.design import SumBoundError, SumConstraintError, initial_design
from sator_os_engine.core.optimizer.project import is_feasible
from sator_os_engine.settings import Settings, get_settings


def _box(low: float, high: float) -> list[dict[str, float | str]]:
    """Two continuous factors on one generated interval."""
    return [
        {"name": "a", "type": "float", "min": low, "max": high},
        {"name": "b", "type": "float", "min": low, "max": high},
    ]


def _forbid_sampler(monkeypatch: pytest.MonkeyPatch) -> None:
    def _called(*_args, **_kwargs):
        raise AssertionError("sampler was called")

    monkeypatch.setattr("sator_os_engine.core.optimizer.design.SobolEngine", _called)


def test_target_above_the_box_reports_the_maximum_and_does_not_sample(monkeypatch):
    _forbid_sampler(monkeypatch)
    with pytest.raises(SumBoundError) as caught:
        initial_design(_box(0.0, 0.1), 4, seed=1, sum_constraints=[{"indices": [0, 1], "target_sum": 1.0}])
    detail = caught.value.detail()
    assert detail == {
        "reason": "sum target is outside the attainable range",
        "target": 1.0,
        "minimum": 0.0,
        "maximum": 0.2,
        "bound": 0.2,
        "side": "maximum",
        "indices": [0, 1],
        "factors": ["a", "b"],
    }


def test_target_below_the_box_reports_the_minimum_and_does_not_sample(monkeypatch):
    _forbid_sampler(monkeypatch)
    with pytest.raises(SumBoundError) as caught:
        initial_design(_box(0.4, 0.6), 1, seed=1, sum_constraints=[{"indices": [0, 1], "target": 0.5}])
    detail = caught.value.detail()
    assert detail["bound"] == 0.8
    assert detail["side"] == "minimum"
    assert detail["minimum"] == 0.8
    assert detail["maximum"] == 1.2


def test_malformed_group_is_not_an_attainable_range(monkeypatch):
    _forbid_sampler(monkeypatch)
    mixed = [
        {"name": "a", "type": "float", "min": 0.0, "max": 1.0, "unit": "g"},
        {"name": "b", "type": "float", "min": 0.0, "max": 1.0, "unit": "mL"},
    ]
    with pytest.raises(SumConstraintError) as caught:
        initial_design(mixed, 1, seed=1, sum_constraints=[{"indices": [0, 1], "target_sum": 1.0}])
    detail = caught.value.detail()
    assert detail["reason"] == "sum group mixes units"
    assert "bound" not in detail
    assert "minimum" not in detail


def test_reachable_sum_still_draws_and_the_boundary_stays_searchable():
    witness = [0.05, 0.05]
    assert is_feasible(witness, [(0.0, 0.1), (0.0, 0.1)], [{"indices": [0, 1], "target": 0.1}])
    interior = initial_design(_box(0.0, 0.1), 1, seed=1, sum_constraints=[{"indices": [0, 1], "target_sum": 0.1}])
    row = interior["X"][0]
    assert abs(row[0] + row[1] - 0.1) <= 1e-6
    corner = initial_design(_box(0.0, 0.1), 1, seed=1, sum_constraints=[{"indices": [0, 1], "target_sum": 0.2}])
    assert corner["candidates"] == [{"a": 0.1, "b": 0.1}]


def test_tolerance_edge_is_not_the_range_refusal(monkeypatch):
    _forbid_sampler(monkeypatch)
    with pytest.raises(SumBoundError) as outside:
        initial_design(_box(0.0, 0.1), 1, seed=1, sum_constraints=[{"indices": [0, 1], "target_sum": 0.2 + 2e-6}])
    assert outside.value.detail()["bound"] == 0.2
    monkeypatch.setattr("sator_os_engine.core.optimizer.design.SobolEngine", SobolEngine)
    try:
        initial_design(_box(0.0, 0.1), 1, seed=1, sum_constraints=[{"indices": [0, 1], "target_sum": 0.2 + 1e-6}])
    except SumBoundError as exc:
        raise AssertionError("a target inside the tolerance is not a bound contradiction") from exc
    except ValueError as exc:
        assert "attainable" not in str(exc)


def test_design_route_returns_the_conflicting_bound(monkeypatch):
    monkeypatch.setenv("SATOR_API_KEY", "test-key")
    get_settings.cache_clear()
    payload = {
        "search_space": {"parameters": _box(0.0, 0.1)},
        "n": 4,
        "seed": 1,
        "sum_constraints": [{"indices": [0, 1], "target_sum": 1.0}],
    }
    from sator_os_engine.api.app import create_app

    with TestClient(create_app(Settings())) as client:
        response = client.post("/v1/design", json=payload, headers={"x-api-key": "test-key"})
    assert response.status_code == 422
    body = response.json()["detail"]
    assert body["bound"] == 0.2
    assert body["target"] == 1.0
    assert body["maximum"] == 0.2
    assert "found" not in body


@pytest.mark.parametrize(
    ("constraint", "reason"),
    [
        ({"indices": None, "target_sum": 1}, "sum group indices must be a list of integers"),
        ({"indices": 5, "target_sum": 1}, "sum group indices must be a list of integers"),
        ({"indices": [0.5, 1], "target_sum": 1}, "sum group index is not an integer"),
        ({"indices": [0, 1], "target_sum": "many"}, "sum target is not a finite number"),
    ],
)
def test_raw_group_shape_is_rejected_before_conversion(constraint, reason, monkeypatch):
    _forbid_sampler(monkeypatch)
    with pytest.raises(SumConstraintError) as caught:
        initial_design(_box(0.0, 0.1), 1, seed=1, sum_constraints=[constraint])
    detail = caught.value.detail()
    assert detail["reason"] == reason
    assert "bound" not in detail


def test_design_route_rejects_a_fractional_index_without_a_false_range(monkeypatch):
    monkeypatch.setenv("SATOR_API_KEY", "test-key")
    get_settings.cache_clear()
    payload = {
        "search_space": {"parameters": _box(0.0, 0.1)},
        "n": 1,
        "seed": 1,
        "sum_constraints": [{"indices": [0.5, 1], "target_sum": 1.0}],
    }
    from sator_os_engine.api.app import create_app

    with TestClient(create_app(Settings())) as client:
        response = client.post("/v1/design", json=payload, headers={"x-api-key": "test-key"})
    assert response.status_code == 422
    body = response.json()["detail"]
    assert body["reason"] == "sum group index is not an integer"
    assert body["indices"] == [0.5, 1]
    assert "bound" not in body


def test_an_overflow_target_is_a_json_validation_response(monkeypatch):
    monkeypatch.setenv("SATOR_API_KEY", "test-key")
    get_settings.cache_clear()
    axes = _box(0.0, 1.0)
    finite = json.dumps(
        {
            "search_space": {"parameters": axes},
            "n": 1,
            "seed": 1,
            "sum_constraints": [{"indices": [0, 1], "target_sum": 1e300}],
        }
    )
    headers = {"x-api-key": "test-key", "content-type": "application/json"}
    from sator_os_engine.api.app import create_app

    with TestClient(create_app(Settings())) as client:
        finite_response = client.post("/v1/design", content=finite, headers=headers)
        overflow_response = client.post("/v1/design", content=finite.replace("1e+300", "1e309"), headers=headers)
        huge = "1" + ("0" * 309)
        integer_response = client.post("/v1/design", content=finite.replace("1e+300", huge), headers=headers)
    assert finite_response.status_code == 422
    assert finite_response.json()["detail"]["reason"] == "sum target is outside the attainable range"
    assert finite_response.json()["detail"]["bound"] == 2.0
    assert overflow_response.status_code == 422
    assert overflow_response.json()["detail"]["reason"] == "sum target is not a finite number"
    assert overflow_response.json()["detail"]["target"] == "inf"
    assert integer_response.status_code == 422
    assert integer_response.json()["detail"]["target"] == int(huge)
