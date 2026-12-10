"""Follow-up search on a sum and a ratio together.

The feasible set is the segment of the sum line inside the ratio band. It is
not empty. Measured and pending rows occupy two of its grid points.
"""

from __future__ import annotations

import pytest

from sator_os_engine.core.models.optimize import OptimizationConfig, OptimizeRequest
from sator_os_engine.core.optimizer.mobo_engine import run_optimization

_ADVANCED = {"num_restarts": 2, "raw_samples": 8, "acq_maxiter": 8}
_PAIRS = (
    (0.35, 0.65),
    (0.40, 0.60),
    (0.45, 0.55),
    (0.50, 0.50),
    (0.55, 0.45),
    (0.60, 0.40),
    (0.65, 0.35),
)


def _request(
    *,
    sums: list[dict] | None,
    ratios: list[dict] | None,
    pending: list[list[float]] | None,
    rows: list[list[float]],
    resolution: float | None,
    bounds: tuple[float, float] = (0.0, 1.0),
) -> OptimizeRequest:
    lo, hi = bounds
    resin: dict = {"name": "resin", "type": "float", "min": lo, "max": hi}
    filler: dict = {"name": "filler", "type": "float", "min": lo, "max": hi}
    if resolution is not None:
        resin["resolution"] = resolution
        filler["resolution"] = resolution
    dataset: dict = {"X": rows, "Y": [[float(row[0])] for row in rows]}
    if pending is not None:
        dataset["pending_X"] = pending
    return OptimizeRequest(
        dataset=dataset,
        search_space={"parameters": [resin, filler]},
        objectives={"strength": {"goal": "max"}},
        optimization_config=OptimizationConfig(
            batch_size=1,
            acquisition="qei",
            seed=11,
            sum_constraints=sums,
            ratio_constraints=ratios,
            advanced=_ADVANCED,
        ),
    )


def _pair(result: dict) -> tuple[float, float]:
    candidate = result["predictions"][0]["candidate"]
    return (round(candidate["resin"], 2), round(candidate["filler"], 2))


def test_combined_sum_and_ratio_returns_a_free_grid_point():
    result = run_optimization(
        _request(
            sums=[{"indices": [0, 1], "target_sum": 1.0}],
            ratios=[{"i": 0, "j": 1, "min_ratio": 0.5, "max_ratio": 2.0}],
            pending=[[0.40, 0.60]],
            rows=[[0.50, 0.50], [0.0, 1.0]],
            resolution=0.05,
        ),
        device="cpu",
    )
    fresh = [row for row in result["predictions"] if not row.get("planned_replicate")]
    assert len(fresh) == 1
    assert fresh[0]["candidate_feasible"] is True
    pair = _pair({"predictions": fresh})
    assert pair in _PAIRS
    assert pair not in {(0.50, 0.50), (0.40, 0.60)}
    assert abs(pair[0] + pair[1] - 1.0) < 1e-8
    assert 0.5 - 1e-8 <= pair[0] / pair[1] <= 2.0 + 1e-8


def test_sum_alone_and_ratio_alone_still_return_a_recipe():
    summed = run_optimization(
        _request(
            sums=[{"indices": [0, 1], "target_sum": 1.0}],
            ratios=[],
            pending=[[0.40, 0.60]],
            rows=[[0.50, 0.50], [0.20, 0.80]],
            resolution=None,
        ),
        device="cpu",
    )
    values = summed["predictions"][0]["candidate"]
    assert summed["predictions"][0]["candidate_feasible"] is True
    assert abs(values["resin"] + values["filler"] - 1.0) < 1e-5

    rated = run_optimization(
        _request(
            sums=[],
            ratios=[{"i": 0, "j": 1, "min_ratio": 0.5, "max_ratio": 2.0}],
            pending=None,
            rows=[[0.50, 0.50], [0.40, 0.60]],
            resolution=None,
        ),
        device="cpu",
    )
    point = rated["predictions"][0]["candidate"]
    assert rated["predictions"][0]["candidate_feasible"] is True
    assert point["filler"] > 1e-4
    assert 0.5 - 1e-5 <= point["resin"] / point["filler"] <= 2.0 + 1e-5


def test_empty_sum_and_ratio_region_is_not_replaced():
    with pytest.raises(RuntimeError, match="Optimization failed") as caught:
        run_optimization(
            _request(
                sums=[{"indices": [0, 1], "target_sum": 1.0}],
                ratios=[{"i": 0, "j": 1, "min_ratio": 0.5, "max_ratio": 2.0}],
                pending=[[0.10, 0.10]],
                rows=[[0.05, 0.05], [0.10, 0.05]],
                resolution=0.05,
                bounds=(0.0, 0.2),
            ),
            device="cpu",
        )
    assert "empty" in str(caught.value.__cause__).lower()


def test_exhausted_feasible_grid_adds_no_recipe():
    occupied = [list(pair) for pair in _PAIRS]
    result = run_optimization(
        _request(
            sums=[{"indices": [0, 1], "target_sum": 1.0}],
            ratios=[{"i": 0, "j": 1, "min_ratio": 0.5, "max_ratio": 2.0}],
            pending=occupied[:2],
            rows=occupied[2:],
            resolution=0.05,
        ),
        device="cpu",
    )
    fresh = [row for row in result["predictions"] if not row.get("planned_replicate")]
    for row in fresh:
        pair = (round(row["candidate"]["resin"], 2), round(row["candidate"]["filler"], 2))
        assert pair in _PAIRS
    report = result["diagnostics"].get("physical_occupancy")
    if report is None:
        return
    assert fresh == []
    assert report["grid_enumerated"] is True
    assert report["grid_source"] == "sum_line"
    assert report["feasible_grid"] == 7
    assert report["status"] == "exhausted"
