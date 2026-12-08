"""Cutoff checks for the cement forecast and the day-7 strength forecast."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def _load(folder: str):
    directory = str(REPO / "examples" / folder)
    sys.path.insert(0, directory)
    for name in ("curves", "predict", "records"):
        sys.modules.pop(name, None)
    try:
        predict = importlib.import_module("predict")
        curves = importlib.import_module("curves") if (Path(directory) / "curves.py").exists() else None
        records = importlib.import_module("records") if (Path(directory) / "records.py").exists() else None
        return predict, curves, records
    finally:
        sys.path.pop(0)
        for name in ("curves", "predict", "records"):
            sys.modules.pop(name, None)


def test_hydration_cutoff_ignores_later_samples():
    predict, curves, _records = _load("materials_hydration")
    paste = curves.Paste

    def make(cement_id, scale, kind, bump, family="CEM I", blaine=340.0, water=0.45):
        if kind == "exact":
            times = np.array([0.5, 2, 3, 4, 5, 6, 7, 8, 8.2, 12, 24, 48, 96, 168, 200, 240], dtype=float)
        else:
            times = np.array(
                [0.5, 2, 3, 4, 5, 6, 7, 7.967442, 8.019014, 12, 24, 48, 96, 168, 200, 240],
                dtype=float,
            )
        heat = scale * (1.0 - np.exp(-times / 20.0))
        heat = np.array(heat, copy=True)
        heat[times > 8.0] += bump
        flow = np.exp(-0.5 * ((times - 12.0) / 4.0) ** 2) / 1000.0
        return paste(cement_id, f"{cement_id}.csv", cement_id, family, blaine, water, times, flow, heat)

    plain = make("probe", 100.0, "missing", 0.0)
    leaked = make("probe", 100.0, "missing", 1.0)
    weight = (8.0 - 7.967442) / (8.019014 - 7.967442)
    assert abs(weight - 0.63131) < 5e-6
    assert abs((leaked.at(8.0)[1] - plain.at(8.0)[1]) - weight) < 1e-6
    assert plain.through(8.0).heat_j_g[-1] == leaked.through(8.0).heat_j_g[-1]
    assert plain.through(8.0).time_h[-1] == 7.967442

    train = [
        make("1", 80.0, "missing", 0.0, blaine=300.0, water=0.40),
        make("2", 100.0, "missing", 0.0, blaine=320.0, water=0.42),
        make("3", 120.0, "missing", 0.0, blaine=340.0, water=0.44),
        make("4", 150.0, "missing", 0.0, blaine=360.0, water=0.48),
        make("5", 180.0, "missing", 0.0, blaine=380.0, water=0.50),
        make("6", 200.0, "exact", 0.0, family="CEM II", blaine=400.0, water=0.50),
    ]
    developed = predict._features(train[0])
    assert developed == predict._features(make("1", 80.0, "missing", 25.0, blaine=300.0, water=0.40))

    for kind, age in (("missing", 7.967442), ("exact", 8.0)):
        holdout = make("9", 130.0, kind, 0.0, blaine=350.0, water=0.46)
        library = predict.fit_library([*train, holdout])
        first = predict.predict_holdout(train, holdout, library)
        changed = make("9", 130.0, kind, 40.0, blaine=350.0, water=0.46)
        second = predict.predict_holdout(train, changed, predict.fit_library([*train, changed]))
        assert first.decision_age_h == age
        assert second.decision_age_h == age
        assert first.support == second.support
        _same_predictions(first, second)
        assert first.measured_heat_j_g != second.measured_heat_j_g
        assert first.methods[0].heat_error_j_g != second.methods[0].heat_error_j_g

        kept = holdout.time_h <= 8.0
        short = paste(
            holdout.cement_id,
            holdout.filename,
            holdout.name,
            holdout.family,
            holdout.blaine_m2_kg,
            holdout.water_binder,
            holdout.time_h[kept],
            holdout.flow_w_g[kept],
            holdout.heat_j_g[kept],
        )
        removed = predict.predict_holdout(train, short, library)
        assert removed.support == first.support
        assert removed.measured_heat_j_g is None
        _same_predictions(first, removed)


def test_strength_forecast_ignores_later_breaks():
    predict, _curves, records = _load("materials_strength")
    mix = records.Mix

    def one(ingredients, points):
        stored = tuple((age, (float(strength),)) for age, strength in points)
        return mix(tuple(ingredients), stored)

    development = []
    for index in range(6):
        ingredients = (100.0 + index, 0.0, 0.0, 180.0, 0.0, 1000.0, 800.0)
        points = [(3, 15.0 + index), (7, 22.0 + index), (28, 40.0 + index), (90, 48.0 + index)]
        development.append(one(ingredients, points))
    query = one((210.0, 20.0, 0.0, 175.0, 2.0, 980.0, 760.0), [(3, 12.0), (7, 21.0), (28, 40.0), (90, 55.0)])
    library = [*development, query]
    shapes = predict.shape_without(library)
    ratios = predict.ratio_without(library)
    forecast = predict.forecast_holdout(development, query, shapes[id(query)], ratios[id(query)])
    retrospective = predict.predict_holdout(development, query, shapes[id(query)])

    altered = one(query.ingredients, [(3, 12.0), (7, 21.0), (28, 90.0), (90, 10.0)])
    altered_library = [*development, altered]
    shapes_altered = predict.shape_without(altered_library)
    ratios_altered = predict.ratio_without(altered_library)
    forecast_altered = predict.forecast_holdout(
        development,
        altered,
        shapes_altered[id(altered)],
        ratios_altered[id(altered)],
    )
    retrospective_altered = predict.predict_holdout(development, altered, shapes_altered[id(altered)])

    assert forecast.purpose == "day-7 forecast"
    assert forecast.support == "day-7 break"
    assert retrospective.purpose == "retrospective"
    _same_strength(forecast, forecast_altered)
    assert forecast.methods[0].error_mpa != forecast_altered.methods[0].error_mpa
    original_gap = _method(retrospective, "interpolation").strength_mpa
    altered_gap = _method(retrospective_altered, "interpolation").strength_mpa
    assert original_gap != altered_gap
    original_curve = _method(retrospective, "age_curve").strength_mpa
    altered_curve = _method(retrospective_altered, "age_curve").strength_mpa
    assert original_curve != altered_curve

    bare = one((220.0, 0.0, 0.0, 180.0, 0.0, 1000.0, 800.0), [(28, 40.0), (90, 60.0)])
    bare_shapes = predict.shape_without([*development, bare])
    bare_ratios = predict.ratio_without([*development, bare])
    bare_forecast = predict.forecast_holdout(development, bare, bare_shapes[id(bare)], bare_ratios[id(bare)])
    moved = one(bare.ingredients, [(28, 75.0), (90, 15.0)])
    moved_shapes = predict.shape_without([*development, moved])
    moved_ratios = predict.ratio_without([*development, moved])
    moved_forecast = predict.forecast_holdout(development, moved, moved_shapes[id(moved)], moved_ratios[id(moved)])
    assert bare_forecast.support == "no early break"
    assert _method(bare_forecast, "ratio").strength_mpa is None
    assert _method(bare_forecast, "age_curve").strength_mpa is None
    assert _method(bare_forecast, "gp").strength_mpa is not None
    assert _method(bare_forecast, "gp").strength_mpa == _method(moved_forecast, "gp").strength_mpa
    assert _method(bare_forecast, "gp").error_mpa != _method(moved_forecast, "gp").error_mpa


def _same_predictions(first, second) -> None:
    assert [method.name for method in first.methods] == [method.name for method in second.methods]
    for left, right in zip(first.methods, second.methods, strict=True):
        assert left.heat_j_g == right.heat_j_g or np.isclose(left.heat_j_g, right.heat_j_g)
        assert left.peak_h == right.peak_h or np.isclose(left.peak_h, right.peak_h)


def _method(result, name):
    return next(method for method in result.methods if method.name == name)


def _same_strength(first, second) -> None:
    for name in ("ratio", "age_curve", "gp"):
        assert _method(first, name).strength_mpa == _method(second, name).strength_mpa
