"""A snapped collision on a short sum line returns a free legal setting.

The saved study uses binder and water on [0.2, 0.8] at step 0.05, sum 1,
ratio 0.5–2, seed 11, and the study default acquisition. Four runs are booked.
Strengths 11, 12 and 13 are recorded. The fourth run stays pending. The raw
13 by 13 grid is above 64, and three legal pairs remain.
"""

from __future__ import annotations

import numpy as np

from sator_os_engine.core.models.optimize import OptimizationConfig, OptimizeRequest
from sator_os_engine.core.optimizer.mobo_engine import run_optimization
from sator_os_engine.core.optimizer.occupancy import feasible_grid, select_physical_batch
from sator_os_engine.core.optimizer.space import snap_numeric

_FREE = ((0.35, 0.65), (0.45, 0.55), (0.65, 0.35))
_LEGAL = (
    (0.35, 0.65),
    (0.40, 0.60),
    (0.45, 0.55),
    (0.50, 0.50),
    (0.55, 0.45),
    (0.60, 0.40),
    (0.65, 0.35),
)
_PARAMS = [
    {"name": "binder_fraction", "type": "float", "min": 0.2, "max": 0.8, "resolution": 0.05},
    {"name": "water_fraction", "type": "float", "min": 0.2, "max": 0.8, "resolution": 0.05},
]
_SUMS = [{"indices": [0, 1], "target_sum": 1.0}]
_RATIOS = [{"i": 0, "j": 1, "min_ratio": 0.5, "max_ratio": 2.0}]


def _saved_study(*, pending: list[list[float]], rows: list[list[float]], strengths: list[float]) -> OptimizeRequest:
    return OptimizeRequest(
        dataset={
            "X": rows,
            "Y": [[value] for value in strengths],
            "pending_X": pending,
        },
        search_space={"parameters": _PARAMS},
        objectives={"blend strength": {"goal": "max"}},
        optimization_config=OptimizationConfig(
            batch_size=1,
            seed=11,
            acquisition="qei",
            algorithm="qei",
            model="gp",
            route="direct",
            mode="throughput",
            sum_constraints=_SUMS,
            ratio_constraints=_RATIOS,
            advanced={"num_restarts": 2, "raw_samples": 8, "acq_maxiter": 8},
        ),
    )


def _pair(candidate: dict) -> tuple[float, float]:
    return (round(candidate["binder_fraction"], 2), round(candidate["water_fraction"], 2))


def test_saved_study_follow_up_uses_a_remaining_legal_pair():
    result = run_optimization(
        _saved_study(
            pending=[[0.60, 0.40]],
            rows=[[0.50, 0.50], [0.40, 0.60], [0.55, 0.45]],
            strengths=[11.0, 12.0, 13.0],
        ),
        device="cpu",
    )
    fresh = [row for row in result["predictions"] if not row.get("planned_replicate")]
    assert len(fresh) == 1
    assert fresh[0]["candidate_feasible"] is True
    assert _pair(fresh[0]["candidate"]) in _FREE
    report = result["diagnostics"]["physical_occupancy"]
    assert report["status"] == "alternative"
    assert report["grid_enumerated"] is True
    assert report["feasible_grid"] == 7
    assert report["free_feasible"] == 3
    assert report["collisions_removed"] >= 1
    assert report["grid_source"] == "sum_line"


def test_occupied_sum_line_is_exhausted():
    result = run_optimization(
        _saved_study(
            pending=[list(pair) for pair in _LEGAL[:3]],
            rows=[list(pair) for pair in _LEGAL[3:]],
            strengths=[11.0, 12.0, 13.0, 14.0],
        ),
        device="cpu",
    )
    fresh = [row for row in result["predictions"] if not row.get("planned_replicate")]
    assert fresh == []
    report = result["diagnostics"]["physical_occupancy"]
    assert report["status"] == "exhausted"
    assert report["grid_enumerated"] is True
    assert report["free_feasible"] == 0


def test_long_sum_line_stays_unresolved_without_building_levels(monkeypatch):
    import sator_os_engine.core.optimizer.occupancy as occupancy

    def boom(param):
        raise AssertionError(f"levels were built for {param.get('name')}")

    monkeypatch.setattr(occupancy, "_levels", boom)
    params = [
        {"name": "a", "type": "int", "min": 0, "max": 80},
        {"name": "b", "type": "int", "min": 0, "max": 80},
    ]
    fresh, _planned, report = select_physical_batch(
        [np.asarray([0.0, 80.0])],
        [[0.0, 80.0]],
        [[0.0, 80.0]],
        None,
        params,
        [(0.0, 80.0), (0.0, 80.0)],
        _SUMS,
        None,
        1,
    )
    assert fresh == []
    assert report["status"] == "unresolved"
    assert report["grid_enumerated"] is False


def test_sum_line_only_iterates_the_shorter_factor(monkeypatch):
    import sator_os_engine.core.optimizer.occupancy as occupancy

    def bounded_range(size):
        assert size <= 64
        return range(size)

    monkeypatch.setattr(occupancy, "range", bounded_range, raising=False)
    params = [
        {"name": name, "type": "float", "min": 0.0, "max": 1.0, "resolution": step}
        for name, step in (("a", 0.5), ("b", 0.000001))
    ]
    rows, source = feasible_grid(params, [(0.0, 1.0)] * 2, _SUMS, None)
    assert source == "sum_line"
    assert [row.tolist() for row in rows] == [[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]]


def _hundredths(lo: int, hi: int, step: int, total: int) -> list[tuple[int, int]]:
    """Legal pairs in integer hundredths. The step is measured from the minimum."""
    pairs = []
    left = lo
    while left <= hi:
        right = total - left
        on_grid = lo <= right <= hi and (right - lo) % step == 0
        if on_grid and right != 0 and 0.5 <= left / right <= 2.0:
            pairs.append((left, right))
        left += step
    return pairs


def test_shifted_grid_matches_the_hundredth_oracle():
    oracle = _hundredths(22, 82, 5, 104)
    assert oracle[0] == (37, 67)
    assert oracle[-1] == (67, 37)
    assert len(oracle) == 7
    params = [
        {"name": "binder_fraction", "type": "float", "min": 0.22, "max": 0.82, "resolution": 0.05},
        {"name": "water_fraction", "type": "float", "min": 0.22, "max": 0.82, "resolution": 0.05},
    ]
    grid, source = feasible_grid(
        params, [(0.22, 0.82), (0.22, 0.82)], [{"indices": [0, 1], "target_sum": 1.04}], _RATIOS
    )
    assert source == "sum_line"
    found = sorted((round(row[0] * 100), round(row[1] * 100)) for row in grid)
    assert found == oracle
    snapped = snap_numeric(np.asarray([0.35, 0.69]), params)
    assert (round(float(snapped[0]) * 100), round(float(snapped[1]) * 100)) == (37, 67)


def test_upper_bound_between_ticks_drops_the_next_level():
    oracle = _hundredths(22, 64, 5, 104)
    assert (37, 67) not in oracle
    assert (42, 62) in oracle
    params = [
        {"name": "binder_fraction", "type": "float", "min": 0.22, "max": 0.64, "resolution": 0.05},
        {"name": "water_fraction", "type": "float", "min": 0.22, "max": 0.64, "resolution": 0.05},
    ]
    grid, source = feasible_grid(
        params, [(0.22, 0.64), (0.22, 0.64)], [{"indices": [0, 1], "target_sum": 1.04}], _RATIOS
    )
    assert source == "sum_line"
    found = sorted((round(row[0] * 100), round(row[1] * 100)) for row in grid)
    assert found == oracle
    snapped = snap_numeric(np.asarray([0.64, 0.40]), params)
    assert round(float(snapped[0]) * 100) == 62


def test_shifted_follow_up_and_full_booking():
    params = [
        {"name": "binder_fraction", "type": "float", "min": 0.22, "max": 0.82, "resolution": 0.05},
        {"name": "water_fraction", "type": "float", "min": 0.22, "max": 0.82, "resolution": 0.05},
    ]
    oracle = [(left / 100, right / 100) for left, right in _hundredths(22, 82, 5, 104)]
    request = OptimizeRequest(
        dataset={
            "X": [[0.52, 0.52], [0.42, 0.62], [0.57, 0.47]],
            "Y": [[11.0], [12.0], [13.0]],
            "pending_X": [[0.62, 0.42]],
        },
        search_space={"parameters": params},
        objectives={"blend strength": {"goal": "max"}},
        optimization_config=OptimizationConfig(
            batch_size=1,
            seed=11,
            acquisition="qei",
            algorithm="qei",
            model="gp",
            route="direct",
            mode="throughput",
            sum_constraints=[{"indices": [0, 1], "target_sum": 1.04}],
            ratio_constraints=_RATIOS,
            advanced={"num_restarts": 2, "raw_samples": 8, "acq_maxiter": 8},
        ),
    )
    result = run_optimization(request, device="cpu")
    fresh = [row for row in result["predictions"] if not row.get("planned_replicate")]
    assert len(fresh) == 1
    pair = (
        round(fresh[0]["candidate"]["binder_fraction"], 2),
        round(fresh[0]["candidate"]["water_fraction"], 2),
    )
    assert pair in oracle
    assert pair not in {(0.52, 0.52), (0.42, 0.62), (0.57, 0.47), (0.62, 0.42)}
    assert fresh[0]["candidate_feasible"] is True
    report = result["diagnostics"]["physical_occupancy"]
    assert report["grid_source"] == "sum_line"
    assert report["feasible_grid"] == 7

    booked = OptimizeRequest(
        dataset={
            "X": [list(pair) for pair in oracle[:4]],
            "Y": [[float(index)] for index in range(4)],
            "pending_X": [list(pair) for pair in oracle[4:]],
        },
        search_space={"parameters": params},
        objectives={"blend strength": {"goal": "max"}},
        optimization_config=request.optimization_config,
    )
    full = run_optimization(booked, device="cpu")
    assert [row for row in full["predictions"] if not row.get("planned_replicate")] == []
    assert full["diagnostics"]["physical_occupancy"]["status"] == "exhausted"


def test_rank_picks_the_better_free_point_and_tick_order_is_the_fallback():
    proposed = [np.asarray([0.50, 0.50])]
    measured = [[0.50, 0.50], [0.40, 0.60], [0.55, 0.45]]
    pending = [[0.60, 0.40]]
    bounds = [(0.2, 0.8), (0.2, 0.8)]

    def rank(row: np.ndarray) -> float:
        return float(row[0])

    ranked, _, report = select_physical_batch(
        proposed, measured, pending, None, _PARAMS, bounds, _SUMS, _RATIOS, 1, rank=rank
    )
    assert report["grid_source"] == "sum_line"
    assert round(float(ranked[0][0]), 2) == 0.65

    ordered, _, fallback = select_physical_batch(proposed, measured, pending, None, _PARAMS, bounds, _SUMS, _RATIOS, 1)
    assert fallback["status"] == "alternative"
    assert round(float(ordered[0][0]), 2) == 0.35
