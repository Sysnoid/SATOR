"""A replaced recipe is scored at the free point, in physical outcome units."""

from __future__ import annotations

import math

import numpy as np

from sator_os_engine.core.models.optimize import OptimizationConfig, OptimizeRequest
from sator_os_engine.core.optimizer.mobo_engine import run_optimization

_ADVANCED = {"num_restarts": 1, "raw_samples": 4, "acq_maxiter": 2}
_MEAN_ABS = 1e-4
_VARIANCE_ABS = 1e-4
_PAIRS = (
    (0.37, 0.67),
    (0.42, 0.62),
    (0.47, 0.57),
    (0.52, 0.52),
    (0.57, 0.47),
    (0.62, 0.42),
    (0.67, 0.37),
)


def _close(left: float, right: float, absolute: float) -> None:
    assert math.isclose(left, right, rel_tol=0.0, abs_tol=absolute)


def _dose_request(goal: str) -> OptimizeRequest:
    return OptimizeRequest(
        dataset={"X": [[1.0], [2.0]], "Y": [[0.0], [100.0]], "fresh_setting": True},
        search_space={"parameters": [{"name": "dose", "type": "float", "min": 0.0, "max": 2.0, "resolution": 1.0}]},
        objectives={"strength": {"goal": goal}},
        optimization_config=OptimizationConfig(
            batch_size=1,
            acquisition="sobol",
            seed=2,
            advanced=_ADVANCED,
        ),
    )


def _score(request: OptimizeRequest, rows: list[list[float]]) -> dict:
    result = run_optimization(request, device="cpu", explain_rows=np.asarray(rows, dtype=float))
    return result["predictions"][0]


def _assert_scored_at_the_free_point(request: OptimizeRequest, occupied: list[float]) -> dict:
    result = run_optimization(request, device="cpu")
    fresh = [row for row in result["predictions"] if not row.get("planned_replicate")]
    assert len(fresh) == 1
    report = result["diagnostics"]["physical_occupancy"]
    assert report["status"] == "alternative"
    assert report["collisions_removed"] >= 1
    candidate = fresh[0]["candidate"]
    free_row = [float(candidate[str(param["name"])]) for param in request.search_space["parameters"]]
    free = _score(request, [free_row])
    blocked = _score(request, [occupied])
    _close(fresh[0]["objectives"][0], free["objectives"][0], _MEAN_ABS)
    _close(fresh[0]["variances"][0], free["variances"][0], _VARIANCE_ABS)
    assert abs(fresh[0]["objectives"][0] - blocked["objectives"][0]) > 10.0
    assert abs(fresh[0]["variances"][0] - blocked["variances"][0]) > 100.0
    return fresh[0]


def test_asymmetric_replacement_matches_the_free_dose():
    fresh = _assert_scored_at_the_free_point(_dose_request("max"), [2.0])
    assert fresh["candidate"] == {"dose": 0.0}


def test_minimization_scores_the_free_dose_in_physical_units():
    request = _dose_request("min")
    fresh = _assert_scored_at_the_free_point(request, [2.0])
    assert fresh["candidate"] == {"dose": 0.0}
    measured = _score(request, [[2.0]])
    assert abs(measured["objectives"][0] - 100.0) < 1.0
    assert abs(measured["objectives"][0] - (-100.0)) > 10.0
    assert abs(fresh["objectives"][0] - (-fresh["objectives"][0])) > 10.0


def test_shifted_replacement_matches_the_free_pair():
    free = (0.52, 0.52)
    measured = [pair for pair in _PAIRS if pair != free]
    request = OptimizeRequest(
        dataset={
            "X": [list(pair) for pair in measured],
            "Y": [[0.0], [0.0], [0.0], [100.0], [0.0], [0.0]],
            "fresh_setting": True,
        },
        search_space={
            "parameters": [
                {"name": "binder_fraction", "type": "float", "min": 0.22, "max": 0.82, "resolution": 0.05},
                {"name": "water_fraction", "type": "float", "min": 0.22, "max": 0.82, "resolution": 0.05},
            ]
        },
        objectives={"strength": {"goal": "max"}},
        optimization_config=OptimizationConfig(
            batch_size=1,
            acquisition="sobol",
            seed=2,
            sum_constraints=[{"indices": [0, 1], "target_sum": 1.04}],
            ratio_constraints=[{"i": 0, "j": 1, "min_ratio": 0.5, "max_ratio": 2.0}],
            advanced=_ADVANCED,
        ),
    )
    fresh = _assert_scored_at_the_free_point(request, [0.57, 0.47])
    assert fresh["candidate"] == {"binder_fraction": free[0], "water_fraction": free[1]}
