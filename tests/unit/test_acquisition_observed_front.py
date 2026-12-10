"""The partitioned hypervolume front keeps only feasible observed outcomes."""

from __future__ import annotations

import time
from unittest.mock import patch

import pytest
import torch
from fastapi.testclient import TestClient

from sator_os_engine.api.app import create_app
from sator_os_engine.core.models.optimize import OptimizationConfig, OptimizeRequest
from sator_os_engine.core.optimizer import acquisition
from sator_os_engine.core.optimizer.mobo_engine import run_optimization
from sator_os_engine.settings import Settings, get_settings


def _request(y, objectives, acquisition="qlogehvi", ref=None):
    advanced = {"num_restarts": 2, "raw_samples": 16, "acq_maxiter": 8}
    if ref is not None:
        advanced["ref_point"] = ref
    return OptimizeRequest(
        dataset={"X": [[i / max(len(y) - 1, 1)] for i in range(len(y))], "Y": y},
        search_space={"parameters": [{"name": "x", "type": "float", "min": 0.0, "max": 1.0}]},
        objectives=objectives,
        optimization_config=OptimizationConfig(
            batch_size=1,
            seed=7,
            acquisition=acquisition,
            mode="throughput",
            advanced=advanced,
        ),
    )


def _capture_qlogehvi():
    seen: list[dict] = []
    real = acquisition.qLogExpectedHypervolumeImprovement

    def _wrapped(*args, **kwargs):
        part = kwargs["partitioning"]
        seen.append(
            {
                "front": part.pareto_Y.detach().cpu().tolist(),
                "ref": list(kwargs["ref_point"]),
                "constraints": kwargs.get("constraints"),
            }
        )
        return real(*args, **kwargs)

    return seen, _wrapped


def _increment(front: list[list[float]], point: list[float], ref: list[float]) -> float:
    from botorch.utils.multi_objective.hypervolume import Hypervolume

    hv = Hypervolume(ref_point=torch.tensor(ref, dtype=torch.double))
    base = torch.tensor(front, dtype=torch.double)
    current = 0.0 if base.shape[0] == 0 else float(hv.compute(base))
    both = torch.tensor([*front, point], dtype=torch.double)
    return float(hv.compute(both)) - current


def _run_qlogehvi(req):
    seen, wrapped = _capture_qlogehvi()
    with patch.object(acquisition, "qLogExpectedHypervolumeImprovement", wrapped):
        result = run_optimization(req)
    assert seen, "qLogEHVI was not constructed"
    return seen, result


def test_constrained_qlogehvi_uses_the_feasible_front():
    objectives = {"a": {"goal": "max", "outcome_constraint": {"upper": 2.0}}, "b": {"goal": "max"}}
    req = _request([[0.5, 0.5], [1.0, 1.0], [3.0, 3.0]], objectives, ref=[0.0, 0.0])
    seen, result = _run_qlogehvi(req)
    front = seen[0]["front"]
    assert front == [[1.0, 1.0]]
    assert seen[0]["ref"] == pytest.approx([0.0, 0.0])
    assert len(seen[0]["constraints"]) == 1
    assert _increment(front, [2.0, 2.0], [0.0, 0.0]) == pytest.approx(3.0)
    assert result["predictions"]
    assert result["diagnostics"]["acquisition"] == "qlogehvi"
    assert result["diagnostics"]["botorch_version"]


def test_threshold_equality_stays_on_the_front():
    objectives = {"a": {"goal": "max", "outcome_constraint": {"upper": 2.0}}, "b": {"goal": "max"}}
    req = _request([[2.0, 1.0], [3.0, 3.0]], objectives, ref=[0.0, 0.0])
    seen, result = _run_qlogehvi(req)
    assert seen[0]["front"] == [[2.0, 1.0]]
    assert result["predictions"]


def test_mixed_directions_filter_in_signed_units():
    objectives = {"a": {"goal": "max", "outcome_constraint": {"upper": 2.0}}, "b": {"goal": "min"}}
    req = _request([[1.0, 5.0], [3.0, 0.0]], objectives, ref=[0.0, 10.0])
    seen, result = _run_qlogehvi(req)
    assert seen[0]["front"] == [[1.0, -5.0]]
    assert seen[0]["ref"] == pytest.approx([0.0, -10.0])
    assert result["predictions"]


def test_empty_feasible_front_has_no_observed_points():
    objectives = {"a": {"goal": "max", "outcome_constraint": {"upper": 2.0}}, "b": {"goal": "max"}}
    req = _request([[3.0, 3.0], [4.0, 1.0]], objectives, ref=[0.0, 0.0])
    seen, result = _run_qlogehvi(req)
    assert seen[0]["front"] == []
    assert seen[0]["ref"] == pytest.approx([0.0, 0.0])
    assert result["predictions"]


def test_incomplete_observation_is_outside_the_front():
    objectives = {"a": {"goal": "max", "outcome_constraint": {"upper": 2.0}}, "b": {"goal": "max"}}
    req = _request([[1.0, float("nan")], [1.0, 1.0], [3.0, 3.0]], objectives, ref=[0.0, 0.0])
    seen, result = _run_qlogehvi(req)
    assert seen[0]["front"] == [[1.0, 1.0]]
    assert result["diagnostics"]["dropped_rows"] == 1
    assert result["predictions"]


def test_noisy_hypervolume_does_not_build_a_partition():
    objectives = {"a": {"goal": "max", "outcome_constraint": {"upper": 2.0}}, "b": {"goal": "max"}}
    req = _request([[0.5, 0.5], [1.0, 1.0], [3.0, 3.0]], objectives, acquisition="qlognehvi", ref=[0.0, 0.0])
    with (
        patch.object(
            acquisition,
            "NondominatedPartitioning",
            wraps=acquisition.NondominatedPartitioning,
        ) as part,
        patch.object(acquisition, "_feasible_observed", wraps=acquisition._feasible_observed) as filtered,
        patch.object(
            acquisition,
            "qLogNoisyExpectedHypervolumeImprovement",
            wraps=acquisition.qLogNoisyExpectedHypervolumeImprovement,
        ) as noisy,
    ):
        result = run_optimization(req)
    assert part.call_count == 0
    assert filtered.call_count == 0
    assert noisy.call_count >= 1
    assert noisy.call_args.kwargs["constraints"]
    assert noisy.call_args.kwargs["ref_point"] == pytest.approx([0.0, 0.0])
    assert result["diagnostics"]["acquisition"] == "qlognehvi"
    assert result["predictions"]


def test_scalarized_acquisition_does_not_build_a_partition():
    req = _request(
        [[0.5, 0.5], [1.0, 1.0], [3.0, 3.0]], {"a": {"goal": "max"}, "b": {"goal": "max"}}, acquisition="parego"
    )
    with (
        patch.object(
            acquisition,
            "NondominatedPartitioning",
            wraps=acquisition.NondominatedPartitioning,
        ) as part,
        patch.object(acquisition, "_feasible_observed", wraps=acquisition._feasible_observed) as filtered,
    ):
        result = run_optimization(req)
    assert part.call_count == 0
    assert filtered.call_count == 0
    assert result["diagnostics"]["acquisition"] == "parego"
    assert result["predictions"]


def test_optimize_job_reports_a_candidate_from_the_feasible_front(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SATOR_API_KEY", "test-key")
    get_settings.cache_clear()
    try:
        app = create_app(Settings())
        payload = _request(
            [[0.5, 0.5], [1.0, 1.0], [3.0, 3.0]],
            {"a": {"goal": "max", "outcome_constraint": {"upper": 2.0}}, "b": {"goal": "max"}},
            ref=[0.0, 0.0],
        ).model_dump(mode="json")
        with TestClient(app) as client:
            submitted = client.post("/v1/optimize", json=payload, headers={"x-api-key": "test-key"})
            assert submitted.status_code == 202, submitted.text
            job_id = submitted.json()["job_id"]
            for _ in range(120):
                ready = client.get(f"/v1/jobs/{job_id}/result", headers={"x-api-key": "test-key"})
                if ready.status_code == 200 and "predictions" in ready.json():
                    body = ready.json()
                    break
                time.sleep(0.2)
            else:
                raise AssertionError(ready.text)
    finally:
        get_settings.cache_clear()
    prediction = body["predictions"][0]
    assert prediction["objectives"]
    assert all(isinstance(value, (int, float)) for value in prediction["objectives"])
    assert body["diagnostics"]["acquisition"] == "qlogehvi"
    assert body["diagnostics"]["botorch_version"]
