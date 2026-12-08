"""Shared-oven split-plot schedule, between-day contrasts, and the oats check."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sator_os_engine.core.optimizer.split_plot import (
    COMPARISON_KNOWN_EFFECT,
    COMPARISON_SEED,
    compare_split_plot_intervals,
    oats_contrast_report,
    record_readings,
    reserve_options,
    spend_reserve,
    split_plot_design,
    split_plot_report,
)
from sator_os_engine.settings import Settings, get_settings


def test_shared_oven_commits_three_days_and_reserves_one():
    plan = _oven()
    again = _oven()
    assert plan["status"] == "ready"
    assert plan == again
    assert plan["manager"]["effects_estimable"] is True
    assert plan["budgets"]["days"] == {"budget": 4, "committed": 3, "reserved": 1}
    assert plan["budgets"]["cycles"]["committed"] == 6
    assert plan["budgets"]["panels"] == {"budget": 16, "committed": 12, "reserved": 4}
    assert plan["practical_margin"] == 2.0
    assert "before the outcomes" in plan["decision_rule"]
    days = {row["day_id"] for row in plan["run_sheet"]}
    assert days == {"D1", "D2", "D3"}
    for day in days:
        rows = [row for row in plan["run_sheet"] if row["day_id"] == day]
        assert len({row["cycle_id"] for row in rows}) == 2
        assert {row["settings"]["chamber_temperature_c"] for row in rows} == {40.0, 80.0}
        for cycle in {row["cycle_id"] for row in rows}:
            panels = [row for row in rows if row["cycle_id"] == cycle]
            assert {row["settings"]["wet_film_thickness_um"] for row in panels} == {40.0, 120.0}
            assert {row["settings"]["relative_humidity_pct"] for row in panels} == {50.0}
            assert {row["experimental_unit"]["chamber_temperature_c"] for row in panels} == {"cycle"}
            assert {row["experimental_unit"]["wet_film_thickness_um"] for row in panels} == {"panel"}
    assert {row["day_id"] for row in plan["reserved_sheet"]} == {"D4"}


def test_short_schedule_names_the_missing_day_and_screening_still_warns():
    short = split_plot_design(
        _parameters(),
        8,
        seed=7,
        cycle_factor="chamber_temperature_c",
        panel_factor="wet_film_thickness_um",
        block="day",
        days=2,
        reserve_days=1,
        hold_fixed=["relative_humidity_pct"],
        practical_margin=2.0,
        improvement="decrease",
        outcome_unit="min",
    )
    assert short["status"] == "insufficient_budget"
    assert short["manager"]["effects_estimable"] is False
    assert short["manager"]["shortfall_days"] == 1
    assert short["run_sheet"] == []
    assert "8 panels" in short["manager"]["summary"]

    one_cycle = split_plot_design(
        _parameters(),
        8,
        seed=7,
        cycle_factor="chamber_temperature_c",
        panel_factor="wet_film_thickness_um",
        block="day",
        days=4,
        cycles_per_day=1,
        hold_fixed=["relative_humidity_pct"],
        practical_margin=2.0,
        improvement="decrease",
    )
    assert one_cycle["status"] == "needs_blocking"
    assert one_cycle["run_sheet"] == []
    assert "extra panels" in one_cycle["manager"]["summary"]


def test_forbidden_final_panel_is_not_scheduled(monkeypatch):
    body = _post(
        monkeypatch,
        {
            **_request(),
            "forbidden": [
                {
                    "wet_film_thickness_um": 120,
                    "chamber_temperature_c": 80,
                    "relative_humidity_pct": 50,
                }
            ],
        },
    )
    assert body["manager"]["effects_estimable"] is False
    assert body["run_sheet"] == []
    assert body["blocked_runs"]
    assert "120" in body["manager"]["summary"]


def test_readings_keep_panel_identity_and_a_lost_cycle_is_priced():
    plan = _oven()
    first = record_readings(plan, [{"panel_id": "P01", "outcome": 10.0, "reading_id": 1}])
    second = record_readings(first, [{"panel_id": "P01", "outcome": 12.0, "reading_id": 2}])
    assert second["run_sheet"][0]["outcome"] == pytest.approx(11.0)
    conflict = record_readings(second, [{"panel_id": "P01", "outcome": 99.0, "reading_id": 2}])
    assert conflict["reading_problems"][-1]["problem"] == "conflicting_duplicate"
    assert conflict["run_sheet"][0]["outcome"] == pytest.approx(11.0)
    unknown = record_readings(plan, [{"panel_id": "P99", "outcome": 1.0}])
    assert unknown["reading_problems"][0]["problem"] == "unknown_panel"

    lost = _fill(plan, temperature_effect=-6.0, thickness_effect=4.0)
    dropped = lost["cycle_id"]
    lost_cycle = lost["day_id"]
    kept = record_readings(
        plan,
        [reading for reading in _readings(plan, temperature_effect=-6.0) if reading["cycle_id"] != dropped],
    )
    report = split_plot_report(kept)
    assert report["independent_blocks"] == 2
    assert report["degrees_of_freedom"] == 1
    assert lost_cycle in {item["day_id"] for item in report["excluded"]}
    assert report["replacement"]["cycles"] == 2
    assert report["replacement"]["panels"] == 4
    options = reserve_options(kept)
    assert any(item["purpose"] == "restore_block" and item["replaces"] == lost_cycle for item in options)
    assert any(item["purpose"] == "confirmation" for item in options)


def test_identical_days_adopt_and_the_reserve_is_spent_once():
    plan = _oven()
    filled = record_readings(plan, _readings(plan, temperature_effect=-6.0))
    report = split_plot_report(filled)
    assert report["independent_blocks"] == 3
    assert report["degrees_of_freedom"] == 2
    assert report["contrasts"]["temperature"]["estimate"] == pytest.approx(-6.0)
    assert report["decision"]["interaction_matters"] is False
    assert report["decision"]["average"]["label"] == "adopt"
    spent = spend_reserve(filled, "confirmation")
    again = spend_reserve(spent, "target_interaction")
    assert again["reserve_purpose"] == "confirmation"
    assert [row["panel_id"] for row in again["run_sheet"]] == [row["panel_id"] for row in spent["run_sheet"]]
    assert again["budgets"]["days"]["reserved"] == 0
    assert again["budgets_before_reserve"]["days"]["reserved"] == 1
    confirmed = record_readings(spent, _readings(spent, temperature_effect=-6.0, stage="reserve"))
    checked = split_plot_report(confirmed)
    assert checked["confirmation"]["independent_contrasts"] == 1
    assert checked["confirmation"]["standard_error"] is None
    assert checked["confirmation"]["checks"]["low_panel"]["verdict"] == "confirms"
    overturned = record_readings(spent, _readings(spent, temperature_effect=6.0, stage="reserve"))
    assert split_plot_report(overturned)["confirmation"]["checks"]["low_panel"]["verdict"] == "overturns"
    assert checked["exploratory_pooled"]["label"] == "exploratory"


def test_interaction_is_judged_at_each_thickness():
    plan = _oven()
    readings = []
    for row in plan["run_sheet"]:
        thick = row["settings"]["wet_film_thickness_um"] == pytest.approx(120)
        high = row["settings"]["chamber_temperature_c"] == pytest.approx(80)
        effect = 0.0 if thick else -8.0
        readings.append({"panel_id": row["panel_id"], "outcome": 25.0 + (effect if high else 0.0)})
    report = split_plot_report(record_readings(plan, readings))
    assert report["decision"]["interaction_matters"] is True
    assert report["contrasts"]["interaction"]["sign"] == "difference of differences"
    assert report["decision"]["by_thickness"]["40"]["label"] == "adopt"
    assert report["decision"]["by_thickness"]["120"]["label"] == "negligible"


def _constructed_yields() -> list[dict]:
    rows = []
    for block in range(2):
        for variety in ("Victory", "Golden Rain"):
            for dose in (0.0, 0.6):
                whole = int(variety == "Golden Rain")
                subplot = int(dose == 0.6)
                response = 10 * (block + 1) + whole * (2 + 4 * block) + subplot * (2 + 2 * block)
                response += whole * subplot * (2 + 2 * block)
                rows.append({"Block": str(block), "Variety": variety, "nitro": dose, "yield": response})
    return rows


def test_block_contrasts_use_the_supplied_measurements():
    rows = _constructed_yields()
    report = oats_contrast_report(rows)
    assert report["mapping"]["high_cycle_level"] == "Golden Rain"
    assert report["mapping"]["low_cycle_level"] == "Victory"
    assert report["independent_blocks"] == 2
    assert report["degrees_of_freedom"] == 1
    temperature = report["contrasts"]["temperature"]
    dose = report["contrasts"]["thickness"]
    interaction = report["contrasts"]["interaction"]
    assert temperature["estimate"] == pytest.approx(5.5)
    assert temperature["standard_error"] == pytest.approx(2.5)
    assert dose["estimate"] == pytest.approx(4.5)
    assert dose["standard_error"] == pytest.approx(1.5)
    assert interaction["estimate"] == pytest.approx(3.0)
    assert interaction["standard_error"] == pytest.approx(1.0)
    shuffled = oats_contrast_report(list(reversed(rows)))
    duplicated = oats_contrast_report(rows + rows)
    assert shuffled["contrasts"]["temperature"]["estimate"] == pytest.approx(temperature["estimate"])
    assert duplicated["independent_blocks"] == 2
    assert duplicated["contrasts"]["thickness"]["estimate"] == pytest.approx(dose["estimate"])


def test_oats_example_requires_and_reads_the_callers_csv(tmp_path):
    script = Path(__file__).resolve().parents[2] / "examples" / "split_plot_oats_check.py"
    missing = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True)
    assert missing.returncode == 2
    assert "csv" in missing.stderr.lower()
    path = tmp_path / "constructed.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["Block", "Variety", "nitro", "yield"])
        writer.writeheader()
        writer.writerows(_constructed_yields())
    report = subprocess.run(
        [sys.executable, str(script), str(path)], cwd=tmp_path, check=True, capture_output=True, text=True
    )
    assert "Blocks 2, df 1" in report.stdout
    assert "5.500000 (SE 2.500000)" in report.stdout


def test_flat_panel_interval_is_narrower_than_the_between_day_interval():
    compared = compare_split_plot_intervals(_oven(), n_studies=40, seed=COMPARISON_SEED)
    zero = compared["scenarios"]["zero_temperature"]
    known = compared["scenarios"]["known_temperature"]
    assert compared["metric"] == "temperature_interval_coverage"
    assert known["true_high_minus_low"] == COMPARISON_KNOWN_EFFECT
    assert zero["split_plot_coverage"] > zero["flat_coverage"]
    assert zero["split_plot_mean_width"] > zero["flat_mean_width"]
    assert known["split_plot_coverage"] > known["flat_coverage"]
    again = compare_split_plot_intervals(_oven(), n_studies=40, seed=COMPARISON_SEED)
    assert again["scenarios"]["zero_temperature"]["split_plot_coverage"] == zero["split_plot_coverage"]


def _oven() -> dict:
    return split_plot_design(
        _parameters(),
        16,
        seed=7,
        cycle_factor="chamber_temperature_c",
        panel_factor="wet_film_thickness_um",
        block="day",
        days=4,
        cycles_per_day=2,
        reserve_days=1,
        hold_fixed=["relative_humidity_pct"],
        measure="drying time to the touch-dry endpoint",
        outcome_unit="min",
        practical_margin=2.0,
        improvement="decrease",
        endpoint_source="illustrative touch-dry method",
        endpoint_scope="acrylic clearcoat on pilot coater PC-2",
    )


def _parameters() -> list[dict]:
    return [
        {
            "name": "wet_film_thickness_um",
            "type": "float",
            "min": 40,
            "max": 120,
            "resolution": 1,
            "unit": "µm",
            "source": "illustrative pilot-line window",
            "scope": "acrylic clearcoat on pilot coater PC-2",
        },
        {
            "name": "chamber_temperature_c",
            "type": "float",
            "min": 40,
            "max": 80,
            "resolution": 1,
            "unit": "°C",
            "source": "illustrative pilot-line window",
            "scope": "acrylic clearcoat on pilot coater PC-2",
        },
        {
            "name": "relative_humidity_pct",
            "type": "float",
            "min": 30,
            "max": 70,
            "resolution": 1,
            "unit": "%",
            "source": "illustrative pilot-line window",
            "scope": "acrylic clearcoat on pilot coater PC-2",
        },
    ]


def _request() -> dict:
    return {
        "intent": "split_plot",
        "n": 16,
        "seed": 7,
        "search_space": {"parameters": _parameters()},
        "cycle_factor": "chamber_temperature_c",
        "panel_factor": "wet_film_thickness_um",
        "block": "day",
        "days": 4,
        "cycles_per_day": 2,
        "reserve_days": 1,
        "hold_fixed": ["relative_humidity_pct"],
        "measure": "drying time to the touch-dry endpoint",
        "outcome_unit": "min",
        "practical_margin": 2.0,
        "improvement": "decrease",
    }


def _readings(plan: dict, *, temperature_effect: float, stage: str = "initial") -> list[dict]:
    rows = []
    for row in plan["run_sheet"]:
        if row["stage"] != stage:
            continue
        high = row["settings"]["chamber_temperature_c"] == pytest.approx(80)
        thick = row["settings"]["wet_film_thickness_um"] == pytest.approx(120)
        outcome = 25.0 + (temperature_effect if high else 0.0) + (4.0 if thick else 0.0)
        rows.append(
            {
                "panel_id": row["panel_id"],
                "cycle_id": row["cycle_id"],
                "day_id": row["day_id"],
                "outcome": outcome,
            }
        )
    return rows


def _fill(plan: dict, *, temperature_effect: float, thickness_effect: float) -> dict:
    del thickness_effect
    return _readings(plan, temperature_effect=temperature_effect)[0]


def _post(monkeypatch, payload: dict) -> dict:
    monkeypatch.setenv("SATOR_API_KEY", "test-key")
    get_settings.cache_clear()
    with TestClient(create_app()) as client:
        response = client.post("/v1/design", json=payload, headers={"x-api-key": "test-key"})
    assert response.status_code == 200, response.text
    return response.json()


def create_app():
    from sator_os_engine.api.app import create_app as _create_app

    return _create_app(Settings())
