"""A listed grid can prefer a legal row the posterior mean does not."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from botorch.models import SingleTaskGP

from sator_os_engine.core.models.optimize import OptimizationConfig, OptimizeRequest
from sator_os_engine.core.optimizer.acquisition import (
    grid_replacement_acquisition,
    score_q1_rows,
)
from sator_os_engine.core.optimizer.gp import build_models
from sator_os_engine.core.optimizer.mobo_engine import run_optimization
from sator_os_engine.core.optimizer.occupancy import select_physical_batch
from sator_os_engine.core.optimizer.project import physical_violations

_DTYPE = torch.double


def _fixed_model() -> SingleTaskGP:
    model = SingleTaskGP(
        torch.tensor([[0.0]], dtype=_DTYPE),
        torch.tensor([[1.0]], dtype=_DTYPE),
        outcome_transform=None,
    )
    model.covar_module.lengthscale = 0.4
    model.likelihood.noise = 1e-6
    model.mean_module.constant = torch.tensor(0.0, dtype=_DTYPE)
    model.eval()
    return model


def _scores(model: SingleTaskGP, rows: np.ndarray, pending: torch.Tensor | None) -> np.ndarray:
    return score_q1_rows(
        model,
        rows,
        name="qlogei",
        best_f=1.0,
        baseline=None,
        pending=pending,
        seed=5,
        sample_count=256,
        dtype=_DTYPE,
        device=torch.device("cpu"),
    )


def test_q1_logei_prefers_the_uncertain_point_the_mean_does_not():
    model = _fixed_model()
    rows = np.array([[0.05], [3.0]])
    with torch.no_grad():
        mean = model.posterior(torch.tensor(rows, dtype=_DTYPE)).mean.view(-1).cpu().numpy()
    scores = _scores(model, rows, None)
    exhaustive = np.array([float(_scores(model, rows[index : index + 1], None)[0]) for index in range(2)])
    assert int(np.argmax(mean)) == 0
    assert int(np.argmax(scores)) == 1
    assert np.allclose(scores, exhaustive)


def test_sequential_second_point_uses_the_same_pending_row_and_seed():
    model = _fixed_model()
    rows = np.array([[0.05], [1.5], [3.0]])
    scores = _scores(model, rows, None)
    assert scores.shape == (3,)
    first = int(np.argmax(scores))
    chosen = torch.tensor(rows[first : first + 1], dtype=_DTYPE)
    rest = np.delete(rows, first, axis=0)
    with_pending = _scores(model, rest, chosen)
    without_pending = _scores(model, rest, None)
    assert with_pending.shape == (2,)
    assert not np.allclose(with_pending, without_pending)


def test_unsupported_policies_keep_posterior_mean_order():
    def request(acquisition: str, goals: dict) -> OptimizeRequest:
        return OptimizeRequest(
            dataset={"X": [[0.0]], "Y": [[1.0] * len(goals)]},
            search_space={"parameters": [{"name": "x", "type": "float", "min": 0.0, "max": 1.0}]},
            objectives=goals,
            optimization_config=OptimizationConfig(acquisition=acquisition, seed=1),
        )

    assert grid_replacement_acquisition(request("sobol", {"f": {"goal": "max"}}), 1) is None
    assert grid_replacement_acquisition(request("qucb", {"f": {"goal": "max"}}), 1) is None
    assert grid_replacement_acquisition(request("qpi", {"f": {"goal": "max"}}), 1) is None
    threshold = request("qlogei", {"f": {"goal": "maximize_above", "threshold_value": 0.0}})
    assert grid_replacement_acquisition(threshold, 1) is None
    assert grid_replacement_acquisition(request("qlogei", {"f": {"goal": "max"}, "g": {"goal": "min"}}), 2) is None
    assert grid_replacement_acquisition(request("qlogei", {"f": {"goal": "max"}}), 1) == "qlogei"
    assert grid_replacement_acquisition(request("qlognei", {"f": {"goal": "max"}}), 1) == "qlognei"


def test_listed_grid_takes_the_acquisition_order_one_row_at_a_time():
    params = [{"name": "x", "type": "float", "min": 0.0, "max": 3.0, "resolution": 1.0}]
    bounds = [(0.0, 3.0)]
    measured = [[0.0]]

    def mean_rank(row: np.ndarray) -> float:
        return -abs(float(row[0]) - 0.0)

    def acquisition_scores(pool: list[np.ndarray], chosen: list[np.ndarray]) -> list[float]:
        sign = -1.0 if chosen else 1.0
        return [sign * float(row[0]) for row in pool]

    by_mean, _, _ = select_physical_batch(
        [np.array([0.0])], measured, None, None, params, bounds, None, None, 1, rank=mean_rank, fresh_setting=True
    )
    by_acquisition, _, report = select_physical_batch(
        [np.array([0.0])],
        measured,
        None,
        None,
        params,
        bounds,
        None,
        None,
        2,
        fresh_setting=True,
        score_pool=acquisition_scores,
    )
    assert float(by_mean[0][0]) == 1.0
    assert [float(row[0]) for row in by_acquisition] == [3.0, 1.0]
    assert report["status"] == "alternative"


def test_equal_scores_keep_grid_order_on_both_calls():
    params = [{"name": "x", "type": "float", "min": 0.0, "max": 3.0, "resolution": 1.0}]
    bounds = [(0.0, 3.0)]

    def tied(pool: list[np.ndarray], chosen: list[np.ndarray]) -> list[float]:
        return [0.0 for _ in pool]

    def once() -> list[float]:
        rows, _, report = select_physical_batch(
            [np.array([0.0])],
            [[0.0]],
            None,
            None,
            params,
            bounds,
            None,
            None,
            2,
            fresh_setting=True,
            score_pool=tied,
        )
        assert report["status"] == "alternative"
        assert report["free_feasible"] == 3
        return [float(row[0]) for row in rows]

    assert once() == [1.0, 2.0]
    assert once() == [1.0, 2.0]


def _doses(rows: list[np.ndarray]) -> list[float]:
    return [float(row[0]) for row in rows]


def test_second_draw_tie_returns_to_enumerated_grid_order():
    """First pick follows the dose. A tied second pick follows the grid, not the previous sort."""
    params = [{"name": "x", "type": "float", "min": 0.0, "max": 3.0, "resolution": 1.0}]
    bounds = [(0.0, 3.0)]

    def mixed(pool: list[np.ndarray], chosen: list[np.ndarray]) -> list[float]:
        if not chosen:
            return [float(row[0]) for row in pool]
        return [0.0 for _ in pool]

    def run(
        proposed: list[np.ndarray],
        batch: int,
        upper: float = 3.0,
        scores=mixed,
    ) -> tuple[list[float], str]:
        local_params = [{"name": "x", "type": "float", "min": 0.0, "max": upper, "resolution": 1.0}]
        local_bounds = [(0.0, upper)]
        rows, _, report = select_physical_batch(
            proposed,
            [[0.0]],
            None,
            None,
            local_params,
            local_bounds,
            None,
            None,
            batch,
            fresh_setting=True,
            score_pool=scores,
        )
        for row in rows:
            assert not physical_violations(row, local_bounds, None, None, params=local_params)
        return _doses(rows), report["status"]

    first, status = run([np.array([0.0])], 2)
    assert first == [3.0, 1.0]
    assert status == "alternative"
    repeated, _ = run([np.array([0.0])], 2)
    assert repeated == first

    def prefixed(pool: list[np.ndarray], chosen: list[np.ndarray]) -> list[float]:
        picked = [row for row in chosen if float(row[0]) != 2.0]
        if not picked:
            return [float(row[0]) for row in pool]
        return [0.0 for _ in pool]

    # Dose 2 is already in the batch. The tied remainder stays in enumerated order, 1 then 3.
    prefixed_rows, _ = run([np.array([2.0])], 3, upper=4.0, scores=prefixed)
    assert prefixed_rows == [2.0, 4.0, 1.0]

    def distinct(pool: list[np.ndarray], chosen: list[np.ndarray]) -> list[float]:
        return [float(row[0]) for row in pool]

    ranked, _, distinct_report = select_physical_batch(
        [np.array([0.0])],
        [[0.0]],
        None,
        None,
        params,
        bounds,
        None,
        None,
        2,
        fresh_setting=True,
        score_pool=distinct,
    )
    assert _doses(ranked) == [3.0, 2.0]
    assert distinct_report["status"] == "alternative"


def test_optimize_replacement_calls_the_q1_score(monkeypatch):
    seen: list[dict] = []

    def fake_select(**kwargs):
        return torch.zeros(int(kwargs["n"]), 1, dtype=_DTYPE)

    def fake_score(model, rows, **kwargs):
        seen.append(
            {
                "seed": kwargs["seed"],
                "pending": None if kwargs["pending"] is None else int(kwargs["pending"].shape[0]),
            }
        )
        values = np.asarray(rows, dtype=float).reshape(-1)
        if kwargs["pending"] is None:
            return values.copy()
        return -values

    monkeypatch.setattr(
        "sator_os_engine.core.optimizer.acquisition.select_candidates_single_objective",
        fake_select,
    )
    monkeypatch.setattr("sator_os_engine.core.optimizer.acquisition.score_q1_rows", fake_score)
    request = OptimizeRequest(
        dataset={"X": [[0.0]], "Y": [[1.0]], "fresh_setting": True},
        search_space={"parameters": [{"name": "x", "type": "float", "min": 0.0, "max": 3.0, "resolution": 1.0}]},
        objectives={"f": {"goal": "max"}},
        optimization_config=OptimizationConfig(
            acquisition="qlogei",
            batch_size=2,
            seed=5,
            advanced={"num_restarts": 1, "raw_samples": 4, "acq_maxiter": 2},
        ),
    )
    result = run_optimization(request, device="cpu")
    fresh = [row["candidate"]["x"] for row in result["predictions"] if not row.get("planned_replicate")]
    assert fresh == [3.0, 1.0]
    assert result["diagnostics"]["physical_occupancy"]["replacement_rank"] == "qlogei"
    assert seen
    assert all(item["seed"] == 5 for item in seen)
    assert seen[0]["pending"] is None
    assert any(item["pending"] == 1 for item in seen)


def _exhaustive(model, rows: np.ndarray, *, analytic: bool, **kwargs) -> np.ndarray:
    """One draw over the set is the exhaustive score. The same seed repeats it."""
    together = score_q1_rows(model, rows, **kwargs)
    repeated = score_q1_rows(model, rows, **kwargs)
    assert np.allclose(together, repeated, rtol=1e-5, atol=1e-5)
    if analytic:
        alone = np.array(
            [float(score_q1_rows(model, rows[index : index + 1], **kwargs)[0]) for index in range(len(rows))]
        )
        assert np.allclose(together, alone, rtol=1e-5, atol=1e-5)
    return together


def test_supported_acquisition_matches_exhaustive_scoring():
    rows = np.array([[0.25], [1.5], [2.75]])
    train_x = torch.tensor([[0.0], [1.0], [2.0]], dtype=_DTYPE)
    train_y = torch.tensor([[1.0], [0.2], [0.0]], dtype=_DTYPE)
    score = dict(
        best_f=1.0,
        seed=5,
        sample_count=32,
        dtype=_DTYPE,
        device=torch.device("cpu"),
        pending=None,
    )
    for outcome in ("standardize", "none", "minmax"):
        for scaling in ("minmax", "none", "standardize"):
            model = build_models(
                train_x,
                train_y,
                SimpleNamespace(value_normalization=outcome, parameter_scaling=scaling),
            )
            _exhaustive(model, rows, analytic=True, name="qlogei", baseline=train_x, **score)

    repeated_x = torch.tensor([[0.0], [0.0], [1.0]], dtype=_DTYPE)
    repeated_y = torch.tensor([[1.0], [0.7], [0.0]], dtype=_DTYPE)
    repeated = build_models(
        repeated_x,
        repeated_y,
        SimpleNamespace(value_normalization="none", parameter_scaling="none"),
    )
    _exhaustive(repeated, rows, analytic=False, name="qlognei", baseline=repeated_x, **score)

    noisy = build_models(
        train_x,
        train_y,
        SimpleNamespace(value_normalization="none", parameter_scaling="none"),
        train_Yvar=torch.full_like(train_y, 0.04),
    )
    _exhaustive(noisy, rows, analytic=False, name="qlognei", baseline=train_x, **score)

    plain = build_models(train_x, train_y, SimpleNamespace(value_normalization="none", parameter_scaling="none"))
    idle = _exhaustive(plain, rows, analytic=True, name="qlogei", baseline=train_x, **score)
    pending = torch.tensor([[0.25]], dtype=_DTYPE)
    held = _exhaustive(plain, rows, analytic=True, name="qlogei", baseline=train_x, **{**score, "pending": pending})
    assert not np.allclose(idle, held)
    first = int(np.argmax(idle))
    rest = np.delete(rows, first, axis=0)
    prefix = torch.tensor(rows[first : first + 1], dtype=_DTYPE)
    conditioned = _exhaustive(
        plain, rest, analytic=True, name="qlogei", baseline=train_x, **{**score, "pending": prefix}
    )
    assert conditioned.shape == (2,)
