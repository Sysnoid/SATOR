"""Model-space units in mixed objective and feasibility GPs."""

import pytest
import torch
from botorch.models.gp_regression_mixed import MixedSingleTaskGP

from sator_os_engine.core.models.optimize import OptimizationConfig
from sator_os_engine.core.optimizer import gp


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


def test_categorical_only_models_keep_the_level_codes(monkeypatch):
    monkeypatch.setattr(gp, "fit_gpytorch_mll", lambda mll: mll.eval())
    i = torch.arange(6, dtype=torch.double)
    levels = torch.stack([i % 3, i % 2], dim=1)
    models = gp.build_models(levels, i.unsqueeze(-1), OptimizationConfig(), cat_dims=[0, 1], feasibility=i % 2)
    for model in models.models:
        assert getattr(model, "input_transform", None) is None
        assert torch.equal(model.train_inputs[0], levels)
