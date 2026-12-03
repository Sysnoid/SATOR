"""Cardinality, ILR coordinates, and mixed categorical models."""

from __future__ import annotations

import numpy as np
import torch

from sator_os_engine.core.models.optimize import OptimizationConfig, OptimizeRequest
from sator_os_engine.core.optimizer.gp import _mixed_input_transform
from sator_os_engine.core.optimizer.mixture import (
    face_candidates,
    ilr_forward,
    ilr_inverse,
    reserved_face_slots,
    restore_sum_scale,
)
from sator_os_engine.core.optimizer.mobo_engine import run_optimization
from sator_os_engine.core.optimizer.project import project_to_feasible


def test_ilr_roundtrip_on_the_simplex():
    rng = np.random.default_rng(0)
    raw = rng.dirichlet(np.ones(4), size=12)
    restored = ilr_inverse(ilr_forward(raw))
    assert np.allclose(restored, raw, atol=1e-8)
    assert np.allclose(restored.sum(axis=1), 1.0)


def test_optimizer_respects_cardinality():
    rng = np.random.default_rng(1)
    x = rng.dirichlet(np.ones(4), size=30)
    y = np.sum((x - 0.25) ** 2, axis=1, keepdims=True)
    params = [{"name": f"w{i}", "type": "float", "min": 0.0, "max": 1.0} for i in range(4)]
    req = OptimizeRequest(
        dataset={"X": x.tolist(), "Y": y.tolist()},
        search_space={"parameters": params},
        objectives={"cost": {"goal": "min"}},
        optimization_config=OptimizationConfig(
            acquisition="qei",
            batch_size=3,
            seed=1,
            sum_constraints=[{"indices": [0, 1, 2, 3], "target_sum": 1.0}],
            ingredient_rules={"max_nonzero": 2, "min_dose": 0.05},
            advanced={"num_restarts": 3, "raw_samples": 16, "acq_maxiter": 20},
        ),
    )
    res = run_optimization(req, device="cpu")
    for pred in res["predictions"]:
        vals = [pred["candidate"][f"w{i}"] for i in range(4)]
        assert abs(sum(vals) - 1.0) < 1e-5
        assert sum(v > 1e-6 for v in vals) <= 2
        assert all(v == 0.0 or v >= 0.05 - 1e-6 for v in vals)


def test_ilr_optimize_returns_a_feasible_mixture():
    rng = np.random.default_rng(2)
    x = rng.dirichlet(np.ones(3), size=24)
    target = np.array([0.2, 0.3, 0.5])
    y = np.sum((x - target) ** 2, axis=1, keepdims=True)
    params = [{"name": name, "type": "float", "min": 0.0, "max": 1.0} for name in ("a", "b", "c")]
    req = OptimizeRequest(
        dataset={"X": x.tolist(), "Y": y.tolist()},
        search_space={"parameters": params},
        objectives={"cost": {"goal": "min"}},
        optimization_config=OptimizationConfig(
            acquisition="qei",
            batch_size=2,
            seed=2,
            sum_constraints=[{"indices": [0, 1, 2], "target_sum": 1.0}],
            mixture_transform="ilr",
            advanced={"num_restarts": 3, "raw_samples": 16, "acq_maxiter": 20},
        ),
    )
    res = run_optimization(req, device="cpu")
    assert res["diagnostics"]["mixture_transform"] == "ilr"
    for pred in res["predictions"]:
        total = pred["candidate"]["a"] + pred["candidate"]["b"] + pred["candidate"]["c"]
        assert abs(total - 1.0) < 1e-5


def test_categorical_uses_a_mixed_model_and_a_valid_level():
    rng = np.random.default_rng(3)
    rows = []
    ys = []
    for _ in range(24):
        x = float(rng.uniform(0.0, 1.0))
        level = str(rng.choice(["A", "B", "C"]))
        penalty = {"A": 0.0, "B": 3.0, "C": 6.0}[level]
        rows.append([x, level])
        ys.append([x + penalty])
    req = OptimizeRequest(
        dataset={"X": rows, "Y": ys},
        search_space={
            "parameters": [
                {"name": "x", "type": "float", "min": 0.0, "max": 1.0},
                {"name": "cat", "type": "categorical", "choices": ["A", "B", "C"]},
            ]
        },
        objectives={"f": {"goal": "min"}},
        optimization_config=OptimizationConfig(
            acquisition="qei", batch_size=2, seed=3, advanced={"num_restarts": 2, "raw_samples": 8, "acq_maxiter": 15}
        ),
    )
    res = run_optimization(req, device="cpu")
    assert res["diagnostics"]["mixed_model"] is True
    for pred in res["predictions"]:
        assert pred["candidate"]["cat"] == "A"


def test_restore_sum_scale_keeps_a_sparse_blend_on_its_target():
    composition = np.array([40.0, 58.0, 1.0, 0.5, 0.5])
    groups = [{"indices": [0, 1, 2, 3, 4], "target": 100.0}]
    bounds = [(15.0, 100.0), *[(0.0, 100.0)] * 4]
    unit = ilr_inverse(ilr_forward(composition))
    smeared, smeared_ok = project_to_feasible(unit, bounds, groups, None)
    assert smeared_ok
    assert np.linalg.norm(smeared - composition) > 30.0
    kept, kept_ok = project_to_feasible(restore_sum_scale(unit, groups), bounds, groups, None)
    assert kept_ok
    assert np.allclose(kept, composition, atol=1e-4)
    unchanged = restore_sum_scale(unit, [{"indices": [0, 1, 2, 3, 4], "target": 1.0}])
    assert np.allclose(unchanged, unit, atol=1e-8)


def test_ilr_suggestions_are_projected_from_the_target_sum():
    rng = np.random.default_rng(4)
    raw = rng.dirichlet(np.ones(5), size=16)
    raw[:, 0] = np.maximum(raw[:, 0], 0.15)
    raw = raw / raw.sum(axis=1, keepdims=True) * 100.0
    center = np.array([50.0, 20.0, 10.0, 10.0, 10.0])
    y = np.sum((raw - center) ** 2, axis=1, keepdims=True)
    names = ["p3ht", "d1", "d2", "d6", "d8"]
    params = [{"name": names[0], "type": "float", "min": 15.0, "max": 100.0}]
    params += [{"name": name, "type": "float", "min": 0.0, "max": 100.0} for name in names[1:]]
    bounds = [(15.0, 100.0), *[(0.0, 100.0)] * 4]
    groups = [{"indices": [0, 1, 2, 3, 4], "target": 100.0}]
    req = OptimizeRequest(
        dataset={"X": raw.tolist(), "Y": y.tolist()},
        search_space={"parameters": params},
        objectives={"response": {"goal": "min"}},
        optimization_config=OptimizationConfig(
            acquisition="qei",
            batch_size=2,
            seed=4,
            sum_constraints=[{"indices": [0, 1, 2, 3, 4], "target_sum": 100.0}],
            mixture_transform="ilr",
            advanced={"num_restarts": 2, "raw_samples": 16, "acq_maxiter": 20},
        ),
    )
    res = run_optimization(req, device="cpu")
    assert res["diagnostics"]["mixture_transform"] == "ilr"
    for pred in res["predictions"]:
        scaled = restore_sum_scale(ilr_inverse(np.asarray(pred["encoded"], dtype=float)), groups)
        expected, ok = project_to_feasible(scaled, bounds, groups, None)
        evaluated = np.array([pred["candidate"][name] for name in names], dtype=float)
        assert ok
        assert pred["candidate_feasible"] is True
        assert np.allclose(evaluated, expected, atol=1e-4)
        assert abs(float(evaluated.sum()) - 100.0) < 1e-4


def test_face_pool_can_drop_only_ingredients_whose_lower_bound_is_zero():
    bounds = [(15.0, 100.0), *[(0.0, 100.0)] * 4]
    groups = [{"indices": [0, 1, 2, 3, 4], "target": 100.0}]
    pool = face_candidates(bounds, groups)
    assert pool.shape[0] > 0
    assert pool.shape[1] == 5
    assert np.all(pool[:, 0] >= 15.0 - 1e-6)
    assert np.all(np.abs(pool.sum(axis=1) - 100.0) < 1e-4)
    assert np.all(np.any(pool[:, 1:] <= 1e-4, axis=1))
    optimum = np.array([40.0, 60.0, 0.0, 0.0, 0.0])
    assert np.min(np.max(np.abs(pool - optimum), axis=1)) > 5.0
    assert reserved_face_slots(0.5, 2) == 1
    assert reserved_face_slots(0.0, 2) == 0
    calls = [reserved_face_slots(0.25, 2, n_rows) for n_rows in range(12, 30, 2)]
    assert calls == [0, 1, 0, 1, 0, 1, 0, 1, 0]
    assert sum(calls) < 9


def test_hybrid_batch_keeps_one_face_recipe_feasible():
    rng = np.random.default_rng(5)
    raw = rng.dirichlet(np.ones(5), size=16)
    raw[:, 0] = np.maximum(raw[:, 0], 0.15)
    raw = raw / raw.sum(axis=1, keepdims=True) * 100.0
    y = np.sum((raw - np.array([50.0, 20.0, 10.0, 10.0, 10.0])) ** 2, axis=1, keepdims=True)
    names = ["p3ht", "d1", "d2", "d6", "d8"]
    params = [{"name": names[0], "type": "float", "min": 15.0, "max": 100.0}]
    params += [{"name": name, "type": "float", "min": 0.0, "max": 100.0} for name in names[1:]]
    req = OptimizeRequest(
        dataset={"X": raw.tolist(), "Y": y.tolist()},
        search_space={"parameters": params},
        objectives={"response": {"goal": "min"}},
        optimization_config=OptimizationConfig(
            acquisition="qei",
            batch_size=2,
            seed=5,
            sum_constraints=[{"indices": [0, 1, 2, 3, 4], "target_sum": 100.0}],
            mixture_transform="ilr",
            advanced={"face_fraction": 0.5, "num_restarts": 2, "raw_samples": 16, "acq_maxiter": 20},
        ),
    )
    res = run_optimization(req, device="cpu")
    assert res["diagnostics"]["reserved_faces"] == 1
    recipes = [np.array([pred["candidate"][name] for name in names], dtype=float) for pred in res["predictions"]]
    assert all(pred["candidate_feasible"] for pred in res["predictions"])
    assert any(np.min(recipe[1:]) <= 1e-3 for recipe in recipes)


def test_mixed_transform_scales_continuous_columns_and_keeps_category_indices():
    minutes = torch.tensor([[1.0, 0.0], [30.0, 2.0], [10.0, 1.0]])
    seconds = minutes.clone()
    seconds[:, 0] *= 60.0
    bounds_minutes = torch.tensor([[1.0, 0.0], [30.0, 2.0]])
    bounds_seconds = torch.tensor([[60.0, 0.0], [1800.0, 2.0]])
    as_minutes = _mixed_input_transform(minutes, bounds_minutes, None, [1])
    as_seconds = _mixed_input_transform(seconds, bounds_seconds, None, [1])
    out_minutes = as_minutes(minutes)
    out_seconds = as_seconds(seconds)
    assert torch.allclose(out_minutes[:, 0], out_seconds[:, 0], atol=1e-5)
    assert torch.equal(out_minutes[:, 1], minutes[:, 1])
    assert torch.equal(out_seconds[:, 1], seconds[:, 1])
    relabeled = minutes.clone()
    relabeled[:, 1] = torch.tensor([2.0, 1.0, 0.0])[minutes[:, 1].long()]
    out_relabeled = as_minutes(relabeled)
    assert torch.allclose(out_relabeled[:, 0], out_minutes[:, 0], atol=1e-5)
    assert torch.equal(out_relabeled[:, 1], relabeled[:, 1])
    standardized = _mixed_input_transform(seconds, bounds_seconds, "standardize", [1])
    z = standardized(seconds)
    assert abs(float(z[:, 0].mean())) < 1e-5
    assert torch.equal(z[:, 1], seconds[:, 1])
    assert _mixed_input_transform(seconds, bounds_seconds, "none", [1]) is None
    assert _mixed_input_transform(seconds[:, 1:], None, None, [0]) is None


def test_mixed_search_still_finds_the_category_when_one_column_is_very_wide():
    rng = np.random.default_rng(1)
    span = 10000.0
    rows = []
    ys = []
    for _ in range(18):
        level = str(rng.choice(["A", "B", "C"]))
        time = float(rng.uniform(0.0, 1.0))
        temperature = float(rng.uniform(0.0, span))
        value = -20.0 * (time - 0.25) ** 2 - {"A": 1.5, "B": 0.0, "C": 1.5}[level]
        rows.append([temperature, time, level])
        ys.append([value])
    req = OptimizeRequest(
        dataset={"X": rows, "Y": ys},
        search_space={
            "parameters": [
                {"name": "temperature", "type": "float", "min": 0.0, "max": span},
                {"name": "time", "type": "float", "min": 0.0, "max": 1.0},
                {"name": "cat", "type": "categorical", "choices": ["A", "B", "C"]},
            ]
        },
        objectives={"f": {"goal": "max"}},
        optimization_config=OptimizationConfig(
            mode="lab",
            acquisition="qlogei",
            route="direct",
            batch_size=2,
            seed=1,
            advanced={"num_restarts": 3, "raw_samples": 24, "acq_maxiter": 25},
        ),
    )
    res = run_optimization(req, device="cpu")
    assert res["diagnostics"]["mixed_model"] is True
    for pred in res["predictions"]:
        assert pred["candidate"]["cat"] == "B"
        assert abs(pred["candidate"]["time"] - 0.25) < 0.1
