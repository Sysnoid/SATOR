"""Pending recipes stay out of the snapped batch unless the study names a replicate."""

from __future__ import annotations

import math

import pytest
import torch

from sator_os_engine.core.models.optimize import OptimizationConfig, OptimizeRequest
from sator_os_engine.core.optimizer.mobo_engine import run_optimization

_ADVANCED = {"num_restarts": 1, "raw_samples": 4, "acq_maxiter": 2}


def _grid_request(
    *, pending: list[list[float]] | None, planned: list[list[float]] | None, seed: int
) -> OptimizeRequest:
    dataset: dict = {"X": [[0.0], [0.0]], "Y": [[1.0], [0.8]]}
    if pending is not None:
        dataset["pending_X"] = pending
    if planned is not None:
        dataset["planned_X"] = planned
    return OptimizeRequest(
        dataset=dataset,
        search_space={"parameters": [{"name": "x", "type": "float", "min": 0.0, "max": 2.0, "resolution": 1.0}]},
        objectives={"f": {"goal": "min"}},
        optimization_config=OptimizationConfig(
            batch_size=1,
            acquisition="sobol",
            seed=seed,
            n_replicates=1,
            advanced=_ADVANCED,
        ),
    )


def test_snapped_recommendation_avoids_the_pending_point():
    result = run_optimization(_grid_request(pending=[[2.0]], planned=None, seed=2), device="cpu")
    fresh = [row for row in result["predictions"] if not row.get("planned_replicate")]
    assert fresh[0]["candidate"] == {"x": 1.0}
    assert fresh[0]["candidate_feasible"] is True
    assert result["diagnostics"]["physical_occupancy"]["status"] == "alternative"


def test_exhausted_grid_returns_no_new_recipe():
    result = run_optimization(_grid_request(pending=[[1.0], [2.0]], planned=None, seed=0), device="cpu")
    fresh = [row for row in result["predictions"] if not row.get("planned_replicate")]
    assert fresh == []
    assert result["diagnostics"]["physical_occupancy"]["status"] == "exhausted"
    assert result["pareto"]["indices"] == []


def test_planned_replicate_is_separate_from_the_new_setting():
    result = run_optimization(_grid_request(pending=[[2.0]], planned=[[0.0]], seed=2), device="cpu")
    fresh = [row for row in result["predictions"] if not row.get("planned_replicate")]
    planned = [row for row in result["predictions"] if row.get("planned_replicate")]
    assert [row["candidate"] for row in fresh] == [{"x": 1.0}]
    assert [row["candidate"] for row in planned] == [{"x": 0.0}]
    assert planned[0]["replicate"] == 1
    assert all(
        result["predictions"][index].get("planned_replicate") is not True for index in result["pareto"]["indices"]
    )


def test_one_shot_caller_without_pending_is_unchanged():
    result = run_optimization(_grid_request(pending=None, planned=None, seed=2), device="cpu")
    assert result["predictions"][0]["candidate"] == {"x": 2.0}
    assert result["diagnostics"]["physical_occupancy"]["status"] == "unchanged"


def _dose_request(
    *,
    rows: list[list[float]],
    pending: list[list[float]] | None,
    planned: list[list[float]] | None,
    fresh: bool = False,
):
    dataset: dict = {"X": rows, "Y": [[float(index + 1)] for index in range(len(rows))]}
    if pending is not None:
        dataset["pending_X"] = pending
    if planned is not None:
        dataset["planned_X"] = planned
    if fresh:
        dataset["fresh_setting"] = True
    return OptimizeRequest(
        dataset=dataset,
        search_space={"parameters": [{"name": "dose", "type": "float", "min": 0.0, "max": 2.0, "resolution": 1.0}]},
        objectives={"strength": {"goal": "max"}},
        optimization_config=OptimizationConfig(
            batch_size=1,
            acquisition="sobol",
            seed=2,
            advanced=_ADVANCED,
        ),
    )


def _assert_dose_one(result: dict) -> None:
    fresh = [row for row in result["predictions"] if not row.get("planned_replicate")]
    assert len(fresh) == 1
    assert fresh[0]["candidate"] == {"dose": 1.0}
    assert fresh[0]["candidate_feasible"] is True
    assert len(fresh[0]["objectives"]) == 1
    assert math.isfinite(fresh[0]["objectives"][0])


def _assert_exhausted(result: dict) -> None:
    fresh = [row for row in result["predictions"] if not row.get("planned_replicate")]
    assert fresh == []
    report = result["diagnostics"]["physical_occupancy"]
    assert report["status"] == "exhausted"
    assert report["grid_enumerated"] is True
    assert report["free_feasible"] == 0
    assert report["feasible_grid"] == 3
    assert report["occupied"] == 3


def test_fresh_setting_with_two_measured_doses_returns_the_free_dose():
    result = run_optimization(
        _dose_request(rows=[[0.0], [2.0]], pending=None, planned=None, fresh=True),
        device="cpu",
    )
    _assert_dose_one(result)
    assert result["diagnostics"]["physical_occupancy"]["status"] == "alternative"


def test_fresh_setting_with_an_empty_pending_list_matches_the_omitted_key():
    result = run_optimization(
        _dose_request(rows=[[0.0], [2.0]], pending=[], planned=None, fresh=True),
        device="cpu",
    )
    _assert_dose_one(result)


def test_fresh_setting_with_three_measured_doses_is_exhausted():
    omitted = run_optimization(
        _dose_request(rows=[[0.0], [1.0], [2.0]], pending=None, planned=None, fresh=True),
        device="cpu",
    )
    empty = run_optimization(
        _dose_request(rows=[[0.0], [1.0], [2.0]], pending=[], planned=None, fresh=True),
        device="cpu",
    )
    _assert_exhausted(omitted)
    _assert_exhausted(empty)


@pytest.mark.parametrize(("pending", "rows"), [([], [[0.0], [2.0]]), (None, [[2.0], [2.0]])], ids=["empty", "omitted"])
def test_without_fresh_setting_the_proposal_may_repeat_a_measured_dose(monkeypatch, pending, rows):
    def propose_measured(**kwargs):
        return torch.tensor([[2.0]], dtype=kwargs["tdtype"], device=kwargs["tdevice"])

    monkeypatch.setattr(
        "sator_os_engine.core.optimizer.acquisition.select_candidates_single_objective", propose_measured
    )
    result = run_optimization(_dose_request(rows=rows, pending=pending, planned=None), device="cpu")
    assert result["predictions"][0]["candidate"] == {"dose": 2.0}
    assert result["diagnostics"]["physical_occupancy"]["status"] == "unchanged"


def test_empty_pending_keeps_an_explicit_planned_replicate():
    result = run_optimization(
        _dose_request(rows=[[0.0], [2.0]], pending=[], planned=[[0.0]]),
        device="cpu",
    )
    fresh = [row for row in result["predictions"] if not row.get("planned_replicate")]
    planned = [row for row in result["predictions"] if row.get("planned_replicate")]
    assert [row["candidate"] for row in fresh] == [{"dose": 1.0}]
    assert [row["candidate"] for row in planned] == [{"dose": 0.0}]
    assert fresh[0]["candidate_feasible"] is True
    assert planned[0]["candidate_feasible"] is True


def test_empty_pending_on_an_unenumerated_domain_stays_unresolved():
    import numpy as np

    from sator_os_engine.core.optimizer.occupancy import select_physical_batch

    fresh, planned, report = select_physical_batch(
        [np.asarray([5.0])],
        [[5.0]],
        [],
        None,
        [{"name": "x", "type": "int", "min": 0, "max": 1_000_000}],
        [(0.0, 1_000_000.0)],
        None,
        None,
        1,
        fresh_setting=True,
    )
    assert fresh == []
    assert planned == []
    assert report["status"] == "unresolved"
    assert report["grid_enumerated"] is False


def test_mixture_sum_and_ratio_keep_a_feasible_alternative():
    request = OptimizeRequest(
        dataset={
            "X": [[0.0, 1.0], [0.0, 1.0]],
            "Y": [[1.0], [0.9]],
            "pending_X": [[1.0, 0.0]],
            "planned_X": [[0.0, 1.0]],
        },
        search_space={
            "parameters": [
                {"name": "a", "type": "float", "min": 0.0, "max": 1.0, "resolution": 0.5},
                {"name": "b", "type": "float", "min": 0.0, "max": 1.0, "resolution": 0.5},
            ]
        },
        objectives={"f": {"goal": "min"}},
        optimization_config=OptimizationConfig(
            batch_size=1,
            acquisition="sobol",
            seed=0,
            sum_constraints=[{"indices": [0, 1], "target_sum": 1.0}],
            ratio_constraints=[{"i": 0, "j": 1, "min_ratio": 0.5, "max_ratio": 2.0}],
            advanced=_ADVANCED,
        ),
    )
    result = run_optimization(request, device="cpu")
    fresh = [row for row in result["predictions"] if not row.get("planned_replicate")]
    planned = [row for row in result["predictions"] if row.get("planned_replicate")]
    assert fresh[0]["candidate"] == {"a": 0.5, "b": 0.5}
    assert fresh[0]["candidate_feasible"] is True
    assert abs(fresh[0]["candidate"]["a"] + fresh[0]["candidate"]["b"] - 1.0) < 1e-8
    assert planned == []
    assert result["diagnostics"]["physical_occupancy"]["planned_rejected"] == 1


def test_jointly_legal_planned_replicate_is_kept():
    request = OptimizeRequest(
        dataset={
            "X": [[0.0, 1.0], [0.0, 1.0]],
            "Y": [[1.0], [0.9]],
            "pending_X": [[1.0, 0.0]],
            "planned_X": [[0.5, 0.5], [1.0, 1.0]],
        },
        search_space={
            "parameters": [
                {"name": "a", "type": "float", "min": 0.0, "max": 1.0, "resolution": 0.5},
                {"name": "b", "type": "float", "min": 0.0, "max": 1.0, "resolution": 0.5},
            ]
        },
        objectives={"f": {"goal": "min"}},
        optimization_config=OptimizationConfig(
            batch_size=1,
            acquisition="sobol",
            seed=0,
            sum_constraints=[{"indices": [0, 1], "target_sum": 1.0}],
            ratio_constraints=[{"i": 0, "j": 1, "min_ratio": 0.5, "max_ratio": 2.0}],
            advanced=_ADVANCED,
        ),
    )
    result = run_optimization(request, device="cpu")
    planned = [row for row in result["predictions"] if row.get("planned_replicate")]
    assert [row["candidate"] for row in planned] == [{"a": 0.5, "b": 0.5}]
    assert planned[0]["candidate_feasible"] is True
    assert result["diagnostics"]["physical_occupancy"]["planned_rejected"] == 1


def test_fine_resolution_keeps_one_step_apart():
    request = OptimizeRequest(
        dataset={
            "X": [[0.0], [0.0]],
            "Y": [[1.0], [0.5]],
            "pending_X": [[1e-9]],
        },
        search_space={"parameters": [{"name": "x", "type": "float", "min": 0.0, "max": 3e-9, "resolution": 1e-9}]},
        objectives={"f": {"goal": "min"}},
        optimization_config=OptimizationConfig(
            batch_size=1,
            acquisition="sobol",
            seed=0,
            advanced=_ADVANCED,
        ),
    )
    result = run_optimization(request, device="cpu")
    fresh = [row for row in result["predictions"] if not row.get("planned_replicate")]
    assert len(fresh) == 1
    assert round(fresh[0]["candidate"]["x"], 12) in (2e-9, 3e-9)
    assert fresh[0]["candidate_feasible"] is True


def test_huge_range_is_not_materialized(monkeypatch):
    import sator_os_engine.core.optimizer.occupancy as occupancy

    def boom(param):
        raise AssertionError(f"levels were built for {param.get('name')}")

    monkeypatch.setattr(occupancy, "_levels", boom)
    request = OptimizeRequest(
        dataset={"X": [[1], [1]], "Y": [[1.0], [0.5]], "pending_X": [[0]]},
        search_space={"parameters": [{"name": "x", "type": "int", "min": 0, "max": 1_000_000}]},
        objectives={"f": {"goal": "min"}},
        optimization_config=OptimizationConfig(
            batch_size=1,
            acquisition="sobol",
            seed=0,
            advanced=_ADVANCED,
        ),
    )
    result = run_optimization(request, device="cpu")
    report = result["diagnostics"]["physical_occupancy"]
    assert report["grid_enumerated"] is False
    assert result["predictions"]
