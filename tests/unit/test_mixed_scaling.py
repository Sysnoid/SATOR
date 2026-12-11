"""Model-space units in mixed objective and feasibility GPs."""

import numpy as np
import pytest
import torch
from botorch.models.gp_regression_mixed import MixedSingleTaskGP

from sator_os_engine.core.models.optimize import OptimizationConfig, OptimizeRequest
from sator_os_engine.core.optimizer import gp
from sator_os_engine.core.optimizer.mobo_engine import run_optimization


@pytest.mark.parametrize(
    ("mode", "declared"),
    [(None, True), ("minmax", False), ("standardize", True), ("none", True)],
)
def test_mixed_models_apply_scaling_to_numeric_columns_only(monkeypatch, mode, declared):
    # Real mixed models, with fixed initial hyperparameters to isolate the coordinates.
    monkeypatch.setattr(gp, "fit_gpytorch_mll", lambda mll: mll.eval())
    i = torch.arange(8, dtype=torch.double)
    training = torch.stack([i % 3, i + 2, i % 2, torch.full_like(i, 4)], dim=1)
    query = torch.tensor([[2, 12, 1, 5]], dtype=torch.double)
    limits = torch.tensor([[0, 0, 0, 0], [2, 20, 1, 8]], dtype=torch.double)
    cols = [0, 2]
    for unit in (1, 60):
        scale = torch.tensor([1, unit, 1, unit], dtype=torch.double)
        models = gp.build_models(
            training * scale,
            i.square().unsqueeze(-1),
            OptimizationConfig(parameter_scaling=mode),
            bounds=limits * scale if declared else None,
            cat_dims=cols,
            feasibility=i % 2,
        )
        assert len(models.models) == 2
        for model in models.models:
            assert isinstance(model, MixedSingleTaskGP)
            train = model.train_inputs[0]
            with torch.no_grad():
                held_out = model.transform_inputs(query * scale)
            assert torch.equal(train[:, cols], training[:, cols])
            assert torch.equal(held_out[:, cols], query[:, cols])
            assert torch.isfinite(train).all() and torch.isfinite(held_out).all()
            if mode == "none":
                assert torch.equal(train, training * scale)
                assert torch.equal(held_out, query * scale)
                continue
            if mode == "standardize":
                center, width = training[:, 1].mean(), training[:, 1].std(unbiased=False)
                torch.testing.assert_close(held_out[:, 3], (query[:, 3] - 4) / 8)
            elif declared:
                # Observed [2,9] padded by 10% of [0,20] and clipped to the limits.
                center, width = 0, 11
                torch.testing.assert_close(held_out[:, 3], (query[:, 3] - 3.2) / 1.6)
            else:
                center, width = 2, 7
            torch.testing.assert_close(train[:, 1], (training[:, 1] - center) / width)
            torch.testing.assert_close(held_out[:, 1], (query[:, 1] - center) / width)


def _film_study(scale: float, mode: str, constant: bool):
    """Catalyst plus film thickness, in micrometres or the equivalent metres."""
    thicknesses = [0.30] * 8 if constant else [0.15, 0.15, 0.28, 0.28, 0.42, 0.42, 0.22, 0.36]
    labels = ["Pd", "Ni", "Pd", "Ni", "Pd", "Ni", "Pd", "Ni"]
    request = OptimizeRequest(
        dataset={
            "X": [[label, value * scale] for label, value in zip(labels, thicknesses, strict=True)],
            "Y": [[value] for value in (0.2, 0.8, 0.3, 0.9, 0.4, 1.0, 0.25, 0.7)],
            "failed": [False, False, False, True, False, True, False, False],
        },
        search_space={
            "parameters": [
                {"name": "catalyst", "type": "categorical", "choices": ["Pd", "Ni"]},
                {"name": "thickness", "type": "float", "min": 0.1 * scale, "max": 0.5 * scale},
            ]
        },
        objectives={"response": {"goal": "max"}},
        optimization_config=OptimizationConfig(parameter_scaling=mode, seed=17, batch_size=1),
    )
    query = np.array([[1.0, 0.33 * scale]])
    captured: list = []
    real = gp.build_models

    def record(*args, **kwargs):
        models = real(*args, **kwargs)
        captured.append(models)
        return models

    gp.build_models = record
    try:
        result = run_optimization(request, device="cpu", explain_rows=query)
    finally:
        gp.build_models = real
    objective, feasibility = captured[0].models
    query_t = torch.tensor(query, dtype=objective.train_inputs[0].dtype)
    with torch.no_grad():
        return {
            "objective_train": objective.train_inputs[0].detach(),
            "objective_query": objective.transform_inputs(query_t).detach(),
            "feasibility_train": feasibility.train_inputs[0].detach(),
            "feasibility_query": feasibility.transform_inputs(query_t).detach(),
            "category": result["predictions"][0]["candidate"]["catalyst"],
            "thickness": float(result["predictions"][0]["candidate"]["thickness"]),
            "feasible": result["predictions"][0]["candidate_feasible"],
        }


@pytest.mark.parametrize("mode", ["minmax", "standardize"])
@pytest.mark.parametrize("constant", [False, True])
def test_equivalent_film_thickness_reaches_the_same_mixed_inputs(monkeypatch, mode, constant):
    # 0.1–0.5 micrometres and 1e-7–5e-7 metres are one physical range.
    monkeypatch.setattr(gp, "fit_gpytorch_mll", lambda mll: mll.eval())
    micrometres = _film_study(1.0, mode, constant)
    metres = _film_study(1e-6, mode, constant)
    for key in ("objective_train", "objective_query", "feasibility_train", "feasibility_query"):
        assert torch.equal(micrometres[key][:, :1], metres[key][:, :1])
        torch.testing.assert_close(micrometres[key][:, 1:], metres[key][:, 1:], atol=1e-8, rtol=0)
    assert micrometres["category"] == metres["category"] == "Ni"
    assert micrometres["feasible"] and metres["feasible"]
    assert 0.1 <= micrometres["thickness"] <= 0.5
    assert 1e-7 <= metres["thickness"] <= 5e-7


def test_scaling_off_leaves_the_metre_thickness_unscaled(monkeypatch):
    monkeypatch.setattr(gp, "fit_gpytorch_mll", lambda mll: mll.eval())
    metres = _film_study(1e-6, "none", False)
    assert metres["category"] == "Ni"
    assert torch.equal(metres["objective_query"][:, :1], torch.tensor([[1.0]], dtype=torch.double))
    torch.testing.assert_close(metres["objective_query"][:, 1:], torch.tensor([[3.3e-7]], dtype=torch.double))
    torch.testing.assert_close(metres["feasibility_query"][:, 1:], torch.tensor([[3.3e-7]], dtype=torch.double))


@pytest.mark.parametrize("mode", ["minmax", "standardize"])
def test_continuous_small_span_matches_across_units(monkeypatch, mode):
    # The shared scale rule also covers a model with no categorical column.
    monkeypatch.setattr(gp, "fit_gpytorch_mll", lambda mll: mll.eval())
    values = torch.tensor([[0.15], [0.28], [0.42]], dtype=torch.double)
    outcomes = torch.tensor([[0.2], [0.4], [0.6]], dtype=torch.double)
    bounds = torch.tensor([[0.1], [0.5]], dtype=torch.double)
    query = torch.tensor([[0.33]], dtype=torch.double)

    def scaled(scale: float) -> torch.Tensor:
        models = gp.build_models(
            values * scale,
            outcomes,
            OptimizationConfig(parameter_scaling=mode),
            bounds=bounds * scale,
        )
        with torch.no_grad():
            return models.models[0].transform_inputs(query * scale).detach()

    torch.testing.assert_close(scaled(1.0), scaled(1e-6), atol=1e-8, rtol=0)


def test_constant_continuous_column_keeps_standardization_fallback():
    # The sample mean of three identical decimals can differ from the input by one ULP.
    data = torch.full((3, 1), 0.1, dtype=torch.double)
    bounds = torch.tensor([[0.0], [1.0]], dtype=data.dtype)
    transform = gp._input_transform(data, bounds, "standardize")
    torch.testing.assert_close(transform.std, torch.tensor([1e-6], dtype=data.dtype), rtol=0, atol=0)
    torch.testing.assert_close(transform.transform(data), torch.zeros_like(data), rtol=0, atol=0)


def test_degenerate_search_span_keeps_the_absolute_width():
    data = torch.tensor([[5.0, 0.2], [5.0, 0.25]], dtype=torch.double)
    box = torch.tensor([[5.0, 0.0], [5.0, 1.0]], dtype=torch.double)
    env = gp._data_envelope(data, box)
    torch.testing.assert_close(env[:, 0], torch.tensor([5.0, 5.0 + 1e-6], dtype=torch.double))
    assert float(env[0, 1]) >= 0.0
    assert float(env[1, 1]) <= 1.0
    assert float(env[1, 1] - env[0, 1]) > 0.05


def test_categorical_only_models_keep_the_level_codes(monkeypatch):
    monkeypatch.setattr(gp, "fit_gpytorch_mll", lambda mll: mll.eval())
    i = torch.arange(6, dtype=torch.double)
    levels = torch.stack([i % 3, i % 2], dim=1)
    models = gp.build_models(levels, i.unsqueeze(-1), OptimizationConfig(), cat_dims=[0, 1], feasibility=i % 2)
    for model in models.models:
        assert getattr(model, "input_transform", None) is None
        assert torch.equal(model.train_inputs[0], levels)
