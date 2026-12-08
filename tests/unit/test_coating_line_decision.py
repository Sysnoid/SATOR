"""Constructed coating runs. The archive is not required."""

from __future__ import annotations

from examples.process_coating_line.run import answer
from examples.process_coating_line.study import decide, planning_prediction, prepare

LIMITS = {
    "comma_bar_gap_um": {"low": 80.0, "high": 140.0},
    "web_speed_m_min": {"low": 0.5, "high": 1.5},
    "oven_temperature_C": {"low": 85.0, "high": 110.0},
    "air_speed_m_s": {"low": 5.0, "high": 15.0},
    "coating_ratio_percent": {"low": 110.0, "high": 150.0},
}


def _run(
    experiment_id: str,
    batch: int,
    speed: float,
    gap: float,
    ratio: float,
    dry: float,
    wet: float,
    role: str,
    solids: float = 60.0,
) -> dict:
    return {
        "experiment_id": experiment_id,
        "split": "development" if batch < 9 else "validation",
        "batch": batch,
        "wet_loading_role": role,
        "defects": "none",
        "comma_bar_gap_um": gap,
        "web_speed_m_min": speed,
        "oven_temperature_C": 85.0,
        "air_speed_m_s": 5.0,
        "coating_ratio_percent": ratio,
        "wet_loading_g_m2": wet,
        "dry_loading_g_m2": dry,
        "solids_percent": solids,
    }


def _development() -> list[dict]:
    return [
        _run("A", 2, 0.5, 80, 110, 70, 100, "measured"),
        _run("B", 2, 0.5, 140, 150, 130, 200, "measured"),
        _run("C", 2, 1.5, 80, 150, 80, 120, "measured"),
        _run("D", 3, 1.5, 140, 110, 140, 180, "display"),
        _run("E", 3, 0.5, 80, 110, 75, 90, "display", solids=70),
        _run("F", 3, 0.5, 140, 150, 160, 210, "display", solids=70),
    ]


def _validation() -> list[dict]:
    row = _run("HELD", 9, 1.0, 100, 130, 100, 150, "measured", solids=65)
    row["split"] = "validation"
    return [row]


def test_held_out_measurements_do_not_change_planning_or_rank():
    development = _development()
    prepared = prepare(development)
    validation = _validation()
    first = decide(prepared, development, validation, LIMITS)
    changed_development = []
    for run in development:
        copied = dict(run)
        copied["dry_loading_g_m2"] = float(run["dry_loading_g_m2"]) + 40.0
        copied["wet_loading_g_m2"] = float(run["wet_loading_g_m2"]) + 25.0
        copied["defects"] = "changed"
        changed_development.append(copied)
    changed_validation = [dict(validation[0])]
    changed_validation[0]["dry_loading_g_m2"] = 5.0
    changed_validation[0]["wet_loading_g_m2"] = 5.0
    second = decide(prepared, changed_development, changed_validation, LIMITS)
    assert [row["predicted_dry_g_m2"] for row in first["candidates"]] == [
        row["predicted_dry_g_m2"] for row in second["candidates"]
    ]
    assert [row["experiment_id"] for row in first["candidates"]] == [
        row["experiment_id"] for row in second["candidates"]
    ]
    assert first["validation"][0]["predicted_dry_g_m2"] == second["validation"][0]["predicted_dry_g_m2"]
    assert planning_prediction(prepared, validation[0]) == first["validation"][0]["predicted_dry_g_m2"]


def test_a_speed_above_the_operated_range_names_the_constraint():
    development = [
        _run("FAST", 2, 1.5, 80, 110, 80, 100, "measured"),
        _run("ALSO", 2, 1.5, 140, 150, 120, 180, "measured"),
        _run("THIRD", 2, 1.5, 80, 150, 90, 130, "measured"),
    ]
    prepared = prepare(development)
    result = decide(prepared, development, _validation(), LIMITS)
    assert result["confirmation"]["feasible"] is False
    assert "1.5" in result["confirmation"]["constraint"]
    assert result["confirmation"]["revised_question"]


def test_the_json_answers_the_operating_questions():
    prepared = prepare(_development())
    result = decide(prepared, _development(), _validation(), LIMITS)
    text = answer({"question": result["question"]})
    assert "Binding constraint:" in text
    assert "Observation that would change the answer:" in text
