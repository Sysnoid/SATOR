"""Returned recipes and the listed grid share one physical rule."""

from __future__ import annotations

import os
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sator_os_engine.core.optimizer.cardinality import apply_cardinality
from sator_os_engine.core.optimizer.occupancy import feasible_grid, select_physical_batch
from sator_os_engine.core.optimizer.project import physical_violations
from sator_os_engine.settings import Settings, get_settings

_AXES = [
    {"name": "a", "type": "float", "min": 0.0, "max": 1.0, "resolution": 0.5},
    {"name": "b", "type": "float", "min": 0.0, "max": 1.0, "resolution": 0.5},
]
_SUM = [{"indices": [0, 1], "target_sum": 1.0}]
_HTTP = {
    "dataset": {"X": [[1, 0], [0, 1]], "Y": [[1], [0]], "fresh_setting": True},
    "search_space": {"parameters": _AXES},
    "objectives": {"f": {"goal": "max"}},
    "optimization_config": {
        "batch_size": 1,
        "acquisition": "sobol",
        "seed": 2,
        "sum_constraints": [{"indices": [0, 1], "target_sum": 1}],
        "ingredient_rules": {"max_nonzero": 1},
        "advanced": {"num_restarts": 1, "raw_samples": 4, "acq_maxiter": 2},
    },
}


def _oracle() -> set[tuple[float, float]]:
    """Independent listing: ticks in {0, 0.5, 1}, sum 1, at most one positive."""
    legal: set[tuple[float, float]] = set()
    for a in (0.0, 0.5, 1.0):
        for b in (0.0, 0.5, 1.0):
            if abs(a + b - 1.0) > 1e-9:
                continue
            if sum(value > 1e-9 for value in (a, b)) > 1:
                continue
            legal.add((a, b))
    return legal


def test_grid_keeps_a_free_process_setting_without_a_sum_group():
    params = [
        {"name": "dose", "type": "float", "min": 0.0, "max": 1.0, "resolution": 1.0},
        {"name": "temperature", "type": "int", "min": 50, "max": 51},
    ]
    grid, _ = feasible_grid(params, [(0, 1), (50, 51)], [], None, max_nonzero=1)
    assert {tuple(row) for row in grid} == {(0, 50), (0, 51), (1, 50), (1, 51)}


def test_wide_ingredient_group_stops_at_the_support_budget(monkeypatch):
    from itertools import combinations as original

    from sator_os_engine.core.optimizer import cardinality

    seen = 0

    def bounded_combinations(values, size):
        nonlocal seen
        for choice in original(values, size):
            seen += 1
            assert seen <= cardinality._SUPPORT_LIMIT + 1
            yield choice

    monkeypatch.setattr(cardinality, "combinations", bounded_combinations)
    target = np.full(12, 0.1)
    supports = cardinality._active_sets(target, [(0, 1)] * len(target), [], max_nonzero=None, min_dose=0.2)
    assert supports == [[]]


def test_listed_grid_matches_the_one_ingredient_oracle():
    grid, source = feasible_grid(_AXES, [(0.0, 1.0), (0.0, 1.0)], _SUM, None, max_nonzero=1)
    assert source == "cartesian"
    found = {(float(row[0]), float(row[1])) for row in grid or []}
    assert found == _oracle()
    assert (0.5, 0.5) not in found
    assert physical_violations(
        np.array([0.5, 0.5]),
        [(0.0, 1.0), (0.0, 1.0)],
        _SUM,
        params=_AXES,
        max_nonzero=1,
        supports=_SUM,
    )


def test_both_endpoints_measured_is_exhaustion():
    _fresh, _planned, report = select_physical_batch(
        [np.array([0.5, 0.5])],
        [[1.0, 0.0], [0.0, 1.0]],
        None,
        None,
        _AXES,
        [(0.0, 1.0), (0.0, 1.0)],
        _SUM,
        None,
        1,
        fresh_setting=True,
        max_nonzero=1,
    )
    assert _fresh == []
    assert report["status"] == "exhausted"
    assert report["feasible_grid"] == 2
    assert report["free_feasible"] == 0


def test_one_free_endpoint_is_the_legal_recipe():
    fresh, _planned, report = select_physical_batch(
        [np.array([0.5, 0.5])],
        [[1.0, 0.0]],
        None,
        None,
        _AXES,
        [(0.0, 1.0), (0.0, 1.0)],
        _SUM,
        None,
        1,
        fresh_setting=True,
        max_nonzero=1,
    )
    assert report["status"] == "alternative"
    assert len(fresh) == 1
    assert fresh[0].tolist() == [0.0, 1.0]


def test_positive_dose_repairs_to_the_legal_support():
    bounds = [(0.0, 1.0), (0.0, 1.0)]
    ratios = [{"i": 1, "j": 0, "max_ratio": 0.1}]
    point, ok = apply_cardinality(
        np.array([0.8, 0.2]),
        bounds,
        _SUM,
        ratios,
        min_dose=0.2,
    )
    assert ok is True
    assert point.tolist() == pytest.approx([1.0, 0.0])


def test_wrong_support_repairs_to_the_other_ingredient():
    bounds = [(0.0, 0.7), (0.0, 1.0)]
    point, ok = apply_cardinality(
        np.array([0.6, 0.4]),
        bounds,
        _SUM,
        None,
        max_nonzero=1,
    )
    assert ok is True
    assert point.tolist() == pytest.approx([0.0, 1.0])


def test_zero_is_legal_when_every_bound_allows_it_and_a_positive_sum_excludes_it():
    axes = [
        {"name": "a", "type": "float", "min": 0.0, "max": 1.0, "resolution": 1.0},
        {"name": "b", "type": "float", "min": 0.0, "max": 1.0, "resolution": 1.0},
    ]
    bounds = [(0.0, 1.0), (0.0, 1.0)]
    open_grid, _source = feasible_grid(axes, bounds, None, None, max_nonzero=1, min_dose=0.2)
    found = {tuple(row.tolist()) for row in open_grid or []}
    assert (0.0, 0.0) in found
    assert (1.0, 1.0) not in found
    closed, _source = feasible_grid(axes, bounds, _SUM, None, max_nonzero=1, min_dose=0.2)
    assert (0.0, 0.0) not in {tuple(row.tolist()) for row in closed or []}


def test_off_tick_is_rejected_and_a_continuous_miss_stays_unresolved():
    shifted = [
        {"name": "a", "type": "float", "min": 0.22, "max": 0.82, "resolution": 0.05},
        {"name": "b", "type": "float", "min": 0.22, "max": 0.82, "resolution": 0.05},
    ]
    assert physical_violations(
        np.array([0.25, 0.79]),
        [(0.22, 0.82), (0.22, 0.82)],
        params=shifted,
    )
    continuous = [
        {"name": "a", "type": "float", "min": 0.2, "max": 0.4},
        {"name": "b", "type": "float", "min": 0.2, "max": 0.4},
    ]
    fresh, _planned, report = select_physical_batch(
        [np.array([0.4, 0.4])],
        [[0.3, 0.3]],
        None,
        None,
        continuous,
        [(0.2, 0.4), (0.2, 0.4)],
        _SUM,
        None,
        1,
        fresh_setting=True,
        max_nonzero=1,
    )
    assert fresh == []
    assert report["status"] == "unresolved"
    assert report["grid_enumerated"] is False
    assert report["free_feasible"] is None


def test_a_legal_process_setting_outside_the_group_is_unchanged():
    groups = [{"indices": [0, 1], "target_sum": 1.0}]
    bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 100.0)]
    point, ok = apply_cardinality(np.array([1.0, 0.0, 75.0]), bounds, groups, None, max_nonzero=1)
    assert ok is True
    assert point.tolist() == [1.0, 0.0, 75.0]


def test_two_groups_keep_their_own_supports_and_the_free_factor():
    groups = [
        {"indices": [0, 1], "target_sum": 1.0},
        {"indices": [2, 3], "target_sum": 1.0},
    ]
    bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 100.0)]
    legal, legal_ok = apply_cardinality(np.array([1.0, 0.0, 0.0, 1.0, 75.0]), bounds, groups, None, max_nonzero=1)
    assert legal_ok is True
    assert legal.tolist() == [1.0, 0.0, 0.0, 1.0, 75.0]
    repaired, ok = apply_cardinality(np.array([0.6, 0.4, 0.2, 0.8, 40.0]), bounds, groups, None, max_nonzero=1)
    assert ok is True
    assert repaired.tolist() == pytest.approx([1.0, 0.0, 0.0, 1.0, 40.0])


def test_explain_reports_the_midpoint_violation_and_keeps_the_endpoint():
    os.environ["SATOR_API_KEY"] = "test-key"
    get_settings.cache_clear()
    body = {
        "dataset": {"X": [[1.0, 0.0], [0.0, 1.0]], "Y": [[1.0], [0.0]]},
        "search_space": {"parameters": _AXES},
        "objectives": {"response": {"goal": "max"}},
        "optimization_config": {
            "seed": 7,
            "batch_size": 1,
            "sum_constraints": _SUM,
            "ingredient_rules": {"max_nonzero": 1},
        },
        "candidates": [{"a": 0.5, "b": 0.5}, {"a": 1.0, "b": 0.0}],
    }
    from sator_os_engine.api.app import create_app

    with TestClient(create_app(Settings()), headers={"x-api-key": "test-key"}) as client:
        submitted = client.post("/v1/explain", json=body)
        assert submitted.status_code == 202
        job_id = submitted.json()["job_id"]
        result = None
        for _ in range(120):
            response = client.get(f"/v1/jobs/{job_id}/result")
            if response.status_code == 200 and "predictions" in response.json():
                result = response.json()
                break
            time.sleep(0.2)
        else:
            raise AssertionError("explain result not ready in time")
    assert result is not None
    rows = result["predictions"]
    assert [row["candidate"] for row in rows] == [{"a": 0.5, "b": 0.5}, {"a": 1.0, "b": 0.0}]
    assert [row["supplied_feasible"] for row in rows] == [False, True]
    assert rows[0]["violations"]
    assert not rows[1]["violations"]


def test_optimize_route_reports_exhaustion_instead_of_the_midpoint():
    os.environ["SATOR_API_KEY"] = "test-key"
    get_settings.cache_clear()
    with TestClient(__import__("sator_os_engine.api.app", fromlist=["create_app"]).create_app(Settings())) as client:
        submitted = client.post("/v1/optimize", json=_HTTP, headers={"x-api-key": "test-key"})
        assert submitted.status_code == 202
        job_id = submitted.json()["job_id"]
        result = None
        started = time.perf_counter()
        last: dict = {}
        # This job completed in 21.1 s beside a 57.8 s occupied-dose job. The
        # previous 24 s poll could still observe it RUNNING when the machine was busy.
        for _ in range(600):
            response = client.get(f"/v1/jobs/{job_id}/result", headers={"x-api-key": "test-key"})
            payload = response.json()
            if response.status_code == 200 and "predictions" in payload:
                result = response.json()
                break
            last = payload if isinstance(payload, dict) else {"body": payload}
            if last.get("status") in {"FAILED", "CANCELLED"}:
                break
            time.sleep(0.2)
        else:
            elapsed = time.perf_counter() - started
            raise AssertionError(
                f"optimize job {job_id} not complete after {elapsed:.1f}s; "
                f"status={last.get('status')} error={last.get('error')}"
            )
        if result is None:
            elapsed = time.perf_counter() - started
            raise AssertionError(
                f"optimize job {job_id} ended after {elapsed:.1f}s; "
                f"status={last.get('status')} error={last.get('error')}"
            )
    assert result is not None
    assert result["predictions"] == []
    occupancy = result["diagnostics"]["physical_occupancy"]
    assert occupancy["status"] == "exhausted"
    assert occupancy["feasible_grid"] == 2
    assert occupancy["free_feasible"] == 0
