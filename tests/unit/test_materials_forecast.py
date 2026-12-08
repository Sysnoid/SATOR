"""A saved fit can predict before the later measurement exists."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from sator_os_engine.materials import (
    Forecast,
    attach_observation,
    load_fit,
    predict_heat,
    predict_strength,
    save_cement_fit,
    save_strength_fit,
)
from sator_os_engine.materials.loaders import hydration_curves, hydration_predict, strength_records

REPO = Path(__file__).resolve().parents[2]


def test_runtime_modules_ship_inside_the_package():
    from sator_os_engine.materials import loaders

    package = Path(loaders.__file__).resolve().parent
    modules = (
        loaders.strength_records(),
        loaders.strength_predict(),
        loaders.hydration_curves(),
        loaders.hydration_predict(),
    )
    for module in modules:
        path = Path(module.__file__).resolve()
        assert path.parent == package
        assert "examples" not in path.parts


def test_strength_operation_names_control_which_breaks_are_visible(tmp_path: Path):
    records = strength_records()
    fit = save_strength_fit(tmp_path / "strength.json", [_mix(records, index) for index in range(6)], "operations")
    ingredients = [210.0, 20.0, 0.0, 175.0, 2.0, 980.0, 760.0]
    query = {
        "ingredients": ingredients,
        "breaks": [{"age": 7, "values": [21.0]}, {"age": 28, "values": [40.0]}, {"age": 90, "values": [55.0]}],
    }
    changed = {
        "ingredients": ingredients,
        "breaks": [{"age": 7, "values": [21.0]}, {"age": 28, "values": [40.0]}, {"age": 90, "values": [10.0]}],
    }
    default = predict_strength(fit, query, unit="MPa")
    named = predict_strength(fit, query, unit="MPa", operation="forecast")
    retrospective = predict_strength(fit, query, unit="MPa", operation="retrospective")
    moved = predict_strength(fit, changed, unit="MPa", operation="retrospective")
    held = predict_strength(fit, changed, unit="MPa", operation="forecast")
    assert default.operation == "forecast"
    assert default.last_observation_time == 7.0
    assert default.value == named.value
    assert named.last_observation_time == 7.0
    assert named.training_identity == fit.training_identity
    assert held.value == default.value
    assert held.last_observation_time == 7.0
    assert retrospective.operation == "retrospective"
    assert retrospective.last_observation_time == 90.0
    assert retrospective.value != default.value
    assert moved.value != retrospective.value
    assert moved.training_identity == fit.training_identity
    with pytest.raises(ValueError, match="forecats"):
        predict_strength(fit, query, unit="MPa", operation="forecats")


def test_nonfinite_observations_are_not_scored():
    forecast = Forecast(
        "query",
        "forecast",
        "7 day",
        7.0,
        "day",
        "compressive strength",
        "28 day",
        42.5,
        "MPa",
        "gp",
        "1",
        "abc",
        "day-7 break",
        "synthetic",
        1.0,
        "reported",
        "unobserved",
        "available",
    )
    for observed in (float("nan"), float("inf"), float("-inf")):
        scored = attach_observation(forecast, observed, "MPa")
        assert scored.outcome_status == "nonfinite observation"
        assert scored.value == forecast.value
        assert scored.training_identity == forecast.training_identity
        assert scored.method == forecast.method
        assert scored.score is None
        json.dumps(dataclasses.asdict(scored), allow_nan=False)
    assert attach_observation(forecast, 40.0, None).outcome_status == "missing units"
    assert attach_observation(forecast, 40.0, "").outcome_status == "missing units"
    mismatched = attach_observation(forecast, 40.0, "psi")
    assert mismatched.outcome_status == "incompatible units"
    assert mismatched.value == forecast.value
    assert mismatched.score is None
    assert attach_observation(forecast, None, "MPa").outcome_status == "unobserved"
    zero = attach_observation(forecast, 0.0, "MPa")
    ordinary = attach_observation(forecast, 40.0, "MPa")
    assert zero.outcome_status == "observed"
    assert zero.score == forecast.value
    assert ordinary.outcome_status == "observed"
    assert ordinary.score == forecast.value - 40.0
    assert ordinary.value == forecast.value
    assert ordinary.training_identity == forecast.training_identity
    json.dumps(dataclasses.asdict(ordinary), allow_nan=False)


def test_fractional_strength_ages_are_rejected_before_the_cutoff(tmp_path: Path):
    records = strength_records()
    mixes = [_mix(records, index) for index in range(6)]
    fit = save_strength_fit(tmp_path / "strength.json", mixes, "whole days")
    assert fit.training_identity == "c7828404315f0d60266bdb6fb19b93fad43b78e56b0b9b9bfffb4f4d4f0c9d5f"
    assert load_fit(tmp_path / "strength.json").training_identity == fit.training_identity
    saved = json.loads((tmp_path / "strength.json").read_text(encoding="utf-8"))
    assert all(isinstance(item["age"], int) for row in saved["rows"] for item in row["breaks"])
    ingredients = [210.0, 0.0, 0.0, 180.0, 0.0, 980.0, 760.0]

    def query(breaks):
        return {"ingredients": ingredients, "breaks": breaks}

    day7 = predict_strength(fit, query([{"age": 7, "values": [21.0]}]), unit="MPa")
    same_day = predict_strength(fit, query([{"age": 7.0, "values": [21.0]}]), unit="MPa")
    assert day7.last_observation_time == 7.0
    assert same_day.last_observation_time == 7.0
    assert same_day.value == day7.value
    later = query([{"age": 7, "values": [21.0]}, {"age": 28, "values": [40.0]}, {"age": 90, "values": [55.0]}])
    changed = query([{"age": 7, "values": [21.0]}, {"age": 28, "values": [40.0]}, {"age": 90, "values": [10.0]}])
    forecast = predict_strength(fit, later, unit="MPa")
    moved = predict_strength(fit, changed, unit="MPa")
    retrospective = predict_strength(fit, later, unit="MPa", operation="retrospective")
    retrospective_moved = predict_strength(fit, changed, unit="MPa", operation="retrospective")
    assert forecast.last_observation_time == 7.0
    assert moved.last_observation_time == 7.0
    assert moved.value == forecast.value
    assert retrospective.last_observation_time == 90.0
    assert retrospective_moved.value != retrospective.value
    hidden = predict_strength(fit, query([{"age": 8, "values": [22.0]}]), unit="MPa")
    revealed = predict_strength(fit, query([{"age": 8, "values": [22.0]}]), unit="MPa", operation="retrospective")
    assert hidden.last_observation_time is None
    assert revealed.last_observation_time == 8.0
    with pytest.raises(ValueError, match="7.5"):
        predict_strength(fit, query([{"age": 7.5, "values": [21.0]}]), unit="MPa")
    fractional = records.Mix((210.0, 0.0, 0.0, 180.0, 0.0, 980.0, 760.0), ((7.5, (21.0,)),))
    with pytest.raises(ValueError, match="7.5"):
        predict_strength(fit, fractional, unit="MPa")
    with pytest.raises(ValueError, match="7.5"):
        save_strength_fit(tmp_path / "fractional.json", [fractional], "fractional")
    assert not (tmp_path / "fractional.json").exists()


def test_a_repeated_observation_reports_only_the_new_score():
    forecast = _saved_forecast(42.5, "MPa")
    scored = attach_observation(forecast, 40.0, "MPa")
    assert scored.score == 2.5
    assert forecast.score is None
    assert forecast.outcome_status == "unobserved"
    for value, unit, status in (
        (40.0, None, "missing units"),
        (40.0, "", "missing units"),
        (40.0, "psi", "incompatible units"),
        (None, "MPa", "unobserved"),
        (float("nan"), "MPa", "nonfinite observation"),
        (float("inf"), "MPa", "nonfinite observation"),
    ):
        again = attach_observation(scored, value, unit)
        assert again.outcome_status == status
        assert again.score is None
        assert again.value == forecast.value
        assert again.training_identity == forecast.training_identity
        json.dumps(dataclasses.asdict(again), allow_nan=False)
    assert scored.score == 2.5
    assert scored.outcome_status == "observed"
    zero = attach_observation(scored, 0.0, "MPa")
    corrected = attach_observation(scored, 50.0, "MPa")
    assert zero.outcome_status == "observed"
    assert zero.score == 42.5
    assert corrected.score == 42.5 - 50.0
    assert zero.value == corrected.value == forecast.value
    assert zero.training_identity == corrected.training_identity == forecast.training_identity
    heat = _saved_forecast(130.0, "J/g")
    heat_scored = attach_observation(heat, 250.0, "J/g")
    assert heat_scored.score == 130.0 - 250.0
    heat_retry = attach_observation(heat_scored, None, "J/g")
    assert heat_retry.outcome_status == "unobserved"
    assert heat_retry.score is None
    assert heat_scored.score == 130.0 - 250.0
    json.dumps(dataclasses.asdict(zero), allow_nan=False)


def _saved_forecast(value: float, unit: str) -> Forecast:
    return Forecast(
        "query",
        "forecast",
        "7 day" if unit == "MPa" else "8 h",
        7.0 if unit == "MPa" else 8.0,
        "day" if unit == "MPa" else "h",
        "compressive strength" if unit == "MPa" else "released heat",
        "28 day" if unit == "MPa" else "168 h",
        value,
        unit,
        "gp",
        "1",
        "abc",
        "day-7 break",
        "synthetic",
        1.0,
        "reported",
        "unobserved",
        "available",
    )


def test_saved_fit_predicts_without_the_later_outcome(tmp_path: Path):
    records = strength_records()
    mixes = [_mix(records, index) for index in range(6)]
    strength_fit = save_strength_fit(tmp_path / "strength.json", mixes, "synthetic strength")
    query = {
        "ingredients": [210.0, 20.0, 0.0, 175.0, 2.0, 980.0, 760.0],
        "breaks": [{"age": 3, "values": [12.0]}, {"age": 7, "values": [21.0]}],
    }
    leaked = {
        "ingredients": query["ingredients"],
        "breaks": [*query["breaks"], {"age": 28, "values": [90.0]}, {"age": 90, "values": [10.0]}],
    }
    early = predict_strength(strength_fit, query, unit="MPa")
    leaked_forecast = predict_strength(strength_fit, leaked, unit="MPa")
    assert early.value == leaked_forecast.value
    assert early.outcome_status == "unobserved"
    assert early.unit == "MPa"
    assert early.method == "gp"
    assert early.training_identity == strength_fit.training_identity
    scored = attach_observation(early, 40.0, "MPa")
    assert scored.value == early.value
    assert scored.outcome_status == "observed"
    assert scored.score == early.value - 40.0
    assert attach_observation(early, 40.0, None).outcome_status == "missing units"
    assert attach_observation(early, 40.0, "psi").value == early.value
    assert attach_observation(early, 40.0, "psi").score is None

    recipe = predict_strength(strength_fit, {"ingredients": query["ingredients"], "breaks": []}, unit="MPa")
    assert recipe.input_status == "recipe only"
    assert recipe.value is not None
    assert predict_strength(strength_fit, query, unit=None).outcome_status == "missing units"
    assert predict_strength(strength_fit, query, unit="psi").outcome_status == "incompatible units"
    assert predict_strength(strength_fit, query, unit="MPa", failed=True).outcome_status == "failed"

    curves = hydration_curves()
    predict = hydration_predict()
    pastes = [_paste(curves, f"t{index}", 80.0 + 20.0 * index) for index in range(6)]
    cement_fit = save_cement_fit(tmp_path / "cement.json", pastes, "synthetic cement")
    full = _paste(curves, "query", 130.0)
    prefix = full.through(8.0)
    assert predict.main_peak(prefix) is None
    assert predict.main_peak(full) > 8.0
    heat = predict_heat(cement_fit, prefix, unit="J/g")
    assert heat.value is not None
    assert heat.outcome_status == "unobserved"
    assert heat.input_status == "censored"
    assert heat.last_observation_time <= 8.0
    revealed = attach_observation(heat, 250.0, "J/g")
    assert revealed.value == heat.value
    assert revealed.score == heat.value - 250.0
    empty = _paste(curves, "late", 100.0, early=False)
    assert predict_heat(cement_fit, empty, unit="J/g").outcome_status == "unobserved"
    assert predict_heat(cement_fit, prefix, unit=None).input_status == "missing units"
    assert predict_heat(cement_fit, prefix, unit="kJ/kg").input_status == "incompatible units"

    reloaded = load_fit(tmp_path / "strength.json")
    assert predict_strength(reloaded, query).value == early.value
    _fresh_process(tmp_path, early.value, heat.value)


def _fresh_process(tmp_path: Path, strength_value: float, heat_value: float) -> None:
    outside = Path(tempfile.mkdtemp(prefix="sator-outside-"))
    resolved = outside.resolve()
    assert resolved != REPO.resolve()
    assert REPO.resolve() not in resolved.parents
    script = outside / "fresh_forecast.py"
    script.write_text(
        "\n".join(
            [
                "import dataclasses, json, os, sys",
                "from pathlib import Path",
                "from sator_os_engine.materials import load_fit, predict_heat, predict_strength",
                "strength = load_fit(sys.argv[1])",
                "cement = load_fit(sys.argv[2])",
                "query = json.loads(sys.argv[3])",
                "paste = json.loads(sys.argv[4])",
                "heat = predict_heat(cement, paste, unit='J/g')",
                "forecast = predict_strength(strength, query, unit='MPa')",
                "Path(sys.argv[5]).write_text(json.dumps(dataclasses.asdict(forecast)), encoding='utf-8')",
                "print(json.dumps({'cwd': os.getcwd(), 'strength': forecast.value, 'heat': heat.value, 'identity': forecast.training_identity}))",
            ]
        ),
        encoding="utf-8",
    )
    query = {
        "ingredients": [210.0, 20.0, 0.0, 175.0, 2.0, 980.0, 760.0],
        "breaks": [{"age": 3, "values": [12.0]}, {"age": 7, "values": [21.0]}],
    }
    curves = hydration_curves()
    paste = _paste_row(_paste(curves, "query", 130.0).through(8.0))
    forecast_path = outside / "saved_forecast.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            str(tmp_path / "strength.json"),
            str(tmp_path / "cement.json"),
            json.dumps(query),
            json.dumps(paste),
            str(forecast_path),
        ],
        cwd=str(outside),
        check=True,
        capture_output=True,
        text=True,
    )
    found = json.loads(completed.stdout.strip().splitlines()[-1])
    assert Path(found["cwd"]).resolve() == resolved
    assert found["strength"] == strength_value
    assert found["heat"] == heat_value
    saved = forecast_path.read_bytes()
    attach = outside / "attach_forecast.py"
    attach.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "from sator_os_engine.materials import Forecast, attach_observation",
                "path = Path(sys.argv[1])",
                "raw = path.read_bytes()",
                "forecast = Forecast(**json.loads(raw.decode('utf-8')))",
                "scored = attach_observation(forecast, 40.0, 'MPa')",
                "if path.read_bytes() != raw:",
                "    raise SystemExit('saved forecast bytes changed')",
                "print(json.dumps({'value': scored.value, 'method': scored.method, 'identity': scored.training_identity, 'score': scored.score}))",
            ]
        ),
        encoding="utf-8",
    )
    attached = subprocess.run(
        [sys.executable, str(attach), str(forecast_path)],
        cwd=str(outside),
        check=True,
        capture_output=True,
        text=True,
    )
    scored = json.loads(attached.stdout.strip().splitlines()[-1])
    assert forecast_path.read_bytes() == saved
    assert scored["value"] == strength_value
    assert scored["identity"] == found["identity"]
    assert scored["method"] == "gp"
    assert scored["score"] == strength_value - 40.0


def _mix(records, index: int):
    ingredients = (100.0 + index, 0.0, 0.0, 180.0, 0.0, 1000.0, 800.0)
    breaks = (
        (3, (15.0 + index,)),
        (7, (22.0 + index,)),
        (28, (40.0 + index,)),
        (90, (48.0 + index,)),
    )
    return records.Mix(ingredients, breaks)


def _paste(curves, cement_id: str, scale: float, early: bool = True):
    start, count = (0.5, 180) if early else (9.0, 40)
    times = np.linspace(start, 240.0, count)
    heat = scale * (1.0 - np.exp(-times / 20.0))
    flow = np.exp(-0.5 * ((times - 12.0) / 4.0) ** 2) / 1000.0
    return curves.Paste(cement_id, f"{cement_id}.csv", cement_id, "CEM I", 340.0, 0.45, times, flow, heat)


def _paste_row(paste) -> dict:
    return {
        "cement_id": paste.cement_id,
        "filename": paste.filename,
        "name": paste.name,
        "family": paste.family,
        "blaine_m2_kg": paste.blaine_m2_kg,
        "water_binder": paste.water_binder,
        "time_h": paste.time_h.tolist(),
        "flow_w_g": paste.flow_w_g.tolist(),
        "heat_j_g": paste.heat_j_g.tolist(),
    }
