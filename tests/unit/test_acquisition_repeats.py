"""Throughput auto follows collapsed measurements, not pending copies."""

from __future__ import annotations

import time
from unittest.mock import patch

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from sator_os_engine.api.app import create_app
from sator_os_engine.core.models.optimize import OptimizationConfig, OptimizeRequest
from sator_os_engine.core.optimizer import acquisition
from sator_os_engine.core.optimizer.mobo_engine import run_optimization
from sator_os_engine.core.optimizer.observations import prepare_observations
from sator_os_engine.settings import Settings, get_settings

_ADVANCED = {"num_restarts": 2, "raw_samples": 8, "acq_maxiter": 8}


def _request(
    x: list[list[float]],
    y: list[list[float]],
    objectives: dict,
    *,
    acquisition_name: str = "auto",
    mode: str = "throughput",
    yvar: list[list[float]] | None = None,
    pending: list[list[float]] | None = None,
    planned: list[list[float]] | None = None,
    fresh: bool = False,
    search: dict | None = None,
) -> OptimizeRequest:
    dataset: dict = {"X": x, "Y": y}
    if yvar is not None:
        dataset["Yvar"] = yvar
    if pending is not None:
        dataset["pending_X"] = pending
    if planned is not None:
        dataset["planned_X"] = planned
    if fresh:
        dataset["fresh_setting"] = True
    return OptimizeRequest(
        dataset=dataset,
        search_space=search or {"parameters": [{"name": "x", "type": "float", "min": 0.0, "max": 1.0}]},
        objectives=objectives,
        optimization_config=OptimizationConfig(
            batch_size=1,
            seed=7,
            acquisition=acquisition_name,
            mode=mode,
            advanced=_ADVANCED,
        ),
    )


def test_preparation_keeps_the_existing_repeat_variance():
    x = np.array([[0.0], [0.0], [1.0]], dtype=float)
    y = np.array([[1.0], [3.0], [4.0]], dtype=float)
    plain = prepare_observations(x, y, None)
    assert plain["collapsed"] == 1
    assert plain["Y"][0, 0] == pytest.approx(2.0)
    assert plain["Yvar"][0, 0] == pytest.approx(2.0)
    known = prepare_observations(x, y, np.array([[1.0], [9.0], [1.0]], dtype=float))
    assert known["collapsed"] == 1
    assert known["Y"][0, 0] == pytest.approx(2.0)
    assert known["Yvar"][0, 0] == pytest.approx(5.0)


def test_distinct_throughput_rows_stay_on_log_ei():
    req = _request([[0.0], [0.5], [1.0]], [[1.0], [2.0], [4.0]], {"a": {"goal": "max"}})
    with (
        patch.object(acquisition, "qLogExpectedImprovement", wraps=acquisition.qLogExpectedImprovement) as quiet,
        patch.object(
            acquisition, "qLogNoisyExpectedImprovement", wraps=acquisition.qLogNoisyExpectedImprovement
        ) as noisy,
    ):
        result = run_optimization(req, device="cpu")
    assert result["diagnostics"]["rows_collapsed"] == 0
    assert result["diagnostics"]["fixed_noise"] is False
    assert result["diagnostics"]["acquisition"] == "qlogei"
    assert quiet.call_count == 1
    assert noisy.call_count == 0


def test_repeated_measurements_select_the_noisy_constructor():
    req = _request([[0.0], [0.0], [1.0]], [[1.0], [3.0], [4.0]], {"a": {"goal": "max"}})
    with (
        patch.object(acquisition, "qLogExpectedImprovement", wraps=acquisition.qLogExpectedImprovement) as quiet,
        patch.object(
            acquisition, "qLogNoisyExpectedImprovement", wraps=acquisition.qLogNoisyExpectedImprovement
        ) as noisy,
    ):
        result = run_optimization(req, device="cpu")
    assert result["diagnostics"]["rows_collapsed"] == 1
    assert result["diagnostics"]["fixed_noise"] is True
    assert result["diagnostics"]["acquisition"] == "qlognei"
    assert noisy.call_count == 1
    assert quiet.call_count == 0


def test_supplied_variance_selects_noisy_ei_without_a_collapse():
    req = _request(
        [[0.0], [0.5], [1.0]],
        [[1.0], [2.0], [4.0]],
        {"a": {"goal": "max"}},
        yvar=[[1.0], [9.0], [1.0]],
    )
    with (
        patch.object(
            acquisition, "qLogNoisyExpectedImprovement", wraps=acquisition.qLogNoisyExpectedImprovement
        ) as noisy,
    ):
        result = run_optimization(req, device="cpu")
    assert result["diagnostics"]["rows_collapsed"] == 0
    assert result["diagnostics"]["fixed_noise"] is True
    assert result["diagnostics"]["acquisition"] == "qlognei"
    assert noisy.call_count == 1


def test_pending_and_planned_copies_are_not_measured_repeats():
    req = _request(
        [[0.0], [1.0]],
        [[1.0], [4.0]],
        {"a": {"goal": "max"}},
        pending=[[0.2], [0.2]],
        planned=[[0.3], [0.3]],
    )
    with (
        patch.object(acquisition, "qLogExpectedImprovement", wraps=acquisition.qLogExpectedImprovement) as quiet,
        patch.object(
            acquisition, "qLogNoisyExpectedImprovement", wraps=acquisition.qLogNoisyExpectedImprovement
        ) as noisy,
    ):
        result = run_optimization(req, device="cpu")
    assert result["diagnostics"]["rows_collapsed"] == 0
    assert result["diagnostics"]["acquisition"] == "qlogei"
    assert quiet.call_count == 1
    assert noisy.call_count == 0


def test_an_explicit_acquisition_ignores_repeated_rows():
    req = _request(
        [[0.0], [0.0], [1.0]],
        [[1.0], [3.0], [4.0]],
        {"a": {"goal": "max"}},
        acquisition_name="qlogei",
    )
    with (
        patch.object(acquisition, "qLogExpectedImprovement", wraps=acquisition.qLogExpectedImprovement) as quiet,
        patch.object(
            acquisition, "qLogNoisyExpectedImprovement", wraps=acquisition.qLogNoisyExpectedImprovement
        ) as noisy,
    ):
        result = run_optimization(req, device="cpu")
    assert result["diagnostics"]["rows_collapsed"] == 1
    assert result["diagnostics"]["acquisition"] == "qlogei"
    assert quiet.call_count == 1
    assert noisy.call_count == 0


def test_distinct_multiobjective_throughput_stays_noiseless():
    req = _request(
        [[0.0], [0.5], [1.0]],
        [[1.0, 0.2], [2.0, 0.5], [4.0, 0.1]],
        {"a": {"goal": "max"}, "b": {"goal": "max"}},
    )
    with (
        patch.object(
            acquisition,
            "qLogExpectedHypervolumeImprovement",
            wraps=acquisition.qLogExpectedHypervolumeImprovement,
        ) as quiet,
        patch.object(
            acquisition,
            "qLogNoisyExpectedHypervolumeImprovement",
            wraps=acquisition.qLogNoisyExpectedHypervolumeImprovement,
        ) as noisy,
    ):
        result = run_optimization(req, device="cpu")
    assert result["diagnostics"]["rows_collapsed"] == 0
    assert result["diagnostics"]["acquisition"] == "qnehvi"
    assert quiet.call_count == 1
    assert noisy.call_count == 0


def test_repeated_multiobjective_rows_select_noisy_hypervolume():
    req = _request(
        [[0.0], [0.0], [1.0]],
        [[1.0, 0.2], [3.0, 0.4], [4.0, 0.1]],
        {"a": {"goal": "max"}, "b": {"goal": "max"}},
    )
    with (
        patch.object(
            acquisition,
            "qLogExpectedHypervolumeImprovement",
            wraps=acquisition.qLogExpectedHypervolumeImprovement,
        ) as quiet,
        patch.object(
            acquisition,
            "qLogNoisyExpectedHypervolumeImprovement",
            wraps=acquisition.qLogNoisyExpectedHypervolumeImprovement,
        ) as noisy,
    ):
        result = run_optimization(req, device="cpu")
    assert result["diagnostics"]["rows_collapsed"] == 1
    assert result["diagnostics"]["acquisition"] == "qlognehvi"
    assert noisy.call_count == 1
    assert quiet.call_count == 0


def test_finite_grid_report_names_the_same_acquisition():
    req = _request(
        [[0.0], [0.0], [2.0]],
        [[1.0], [3.0], [4.0]],
        {"a": {"goal": "max"}},
        fresh=True,
        search={"parameters": [{"name": "x", "type": "float", "min": 0.0, "max": 2.0, "resolution": 1.0}]},
    )
    result = run_optimization(req, device="cpu")
    report = result["diagnostics"]["physical_occupancy"]
    assert result["diagnostics"]["acquisition"] == "qlognei"
    assert report["acquisition"] == result["diagnostics"]["acquisition"]


def test_optimize_route_reports_noisy_ei_for_repeated_rows(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SATOR_API_KEY", "test-key")
    get_settings.cache_clear()
    payload = _request([[0.0], [0.0], [1.0]], [[1.0], [3.0], [4.0]], {"a": {"goal": "max"}}).model_dump(mode="json")
    try:
        with TestClient(create_app(Settings())) as client:
            submitted = client.post("/v1/optimize", json=payload, headers={"x-api-key": "test-key"})
            assert submitted.status_code == 202, submitted.text
            job_id = submitted.json()["job_id"]
            started = time.perf_counter()
            last: dict = {}
            body: dict = {}
            for _ in range(600):
                ready = client.get(f"/v1/jobs/{job_id}/result", headers={"x-api-key": "test-key"})
                payload = ready.json()
                if ready.status_code == 200 and "predictions" in payload:
                    body = payload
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
            if "predictions" not in body:
                elapsed = time.perf_counter() - started
                raise AssertionError(
                    f"optimize job {job_id} ended after {elapsed:.1f}s; "
                    f"status={last.get('status')} error={last.get('error')}"
                )
    finally:
        get_settings.cache_clear()
    assert body["diagnostics"]["rows_collapsed"] == 1
    assert body["diagnostics"]["fixed_noise"] is True
    assert body["diagnostics"]["acquisition"] == "qlognei"


def test_listed_grid_constructs_the_resolved_acquisition(monkeypatch: pytest.MonkeyPatch):
    names: list[str] = []

    def propose_measured(**kwargs):
        return torch.zeros(int(kwargs["n"]), 1, dtype=kwargs["tdtype"], device=kwargs["tdevice"])

    def record_score(model, rows, **kwargs):
        names.append(str(kwargs["name"]))
        return np.zeros(np.atleast_2d(rows).shape[0])

    monkeypatch.setattr(
        "sator_os_engine.core.optimizer.acquisition.select_candidates_single_objective",
        propose_measured,
    )
    monkeypatch.setattr("sator_os_engine.core.optimizer.acquisition.score_q1_rows", record_score)
    search = {"parameters": [{"name": "x", "type": "float", "min": 0.0, "max": 3.0, "resolution": 1.0}]}
    cases = (
        ("repeat", [[0.0], [0.0], [3.0]], [[1.0], [3.0], [4.0]], "auto", None, "qlognei"),
        ("variance", [[0.0], [3.0]], [[1.0], [4.0]], "auto", [[1.0], [1.0]], "qlognei"),
        ("distinct", [[0.0], [3.0]], [[1.0], [4.0]], "auto", None, "qlogei"),
        ("explicit-ei", [[0.0], [0.0], [3.0]], [[1.0], [3.0], [4.0]], "qlogei", None, "qlogei"),
        ("explicit-nei", [[0.0], [3.0]], [[1.0], [4.0]], "qlognei", None, "qlognei"),
    )
    for label, x, y, acquisition_name, yvar, expected in cases:
        names.clear()
        req = _request(
            x,
            y,
            {"a": {"goal": "max"}},
            acquisition_name=acquisition_name,
            yvar=yvar,
            fresh=True,
            search=search,
        )
        result = run_optimization(req, device="cpu")
        report = result["diagnostics"]["physical_occupancy"]
        assert result["diagnostics"]["acquisition"] == expected, label
        assert report["acquisition"] == expected, label
        assert report["replacement_rank"] == expected, label
        assert names, label
        assert set(names) == {expected}, label

    names.clear()
    fallback = _request(
        [[0.0], [3.0]],
        [[1.0], [4.0]],
        {"a": {"goal": "max"}},
        acquisition_name="sobol",
        fresh=True,
        search=search,
    )
    result = run_optimization(fallback, device="cpu")
    report = result["diagnostics"]["physical_occupancy"]
    assert result["diagnostics"]["acquisition"] == "sobol"
    assert report["acquisition"] == "sobol"
    assert report["replacement_rank"] == "posterior_mean"
    assert names == []
