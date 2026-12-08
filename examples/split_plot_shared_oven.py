"""Shared-oven coating study, from an empty history to a decision in minutes.

One command, from the repository root:

    python examples/split_plot_shared_oven.py

Humidity is held. Temperature is set once per oven cycle. Thickness can change
between panels in that cycle. The ranges are the illustrative coating window.
The filled outcomes are synthetic, and the effects below are stated before any
sheet is drawn. The public oats check is a separate command.
"""

from __future__ import annotations

import numpy as np

from sator_os_engine.core.optimizer.split_plot import (
    COMPARISON_CYCLE_SD,
    COMPARISON_DAY_SD,
    COMPARISON_KNOWN_EFFECT,
    COMPARISON_PANEL_SD,
    COMPARISON_SEED,
    COMPARISON_STUDIES,
    COMPARISON_ZERO_EFFECT,
    compare_split_plot_intervals,
    record_readings,
    reserve_options,
    spend_reserve,
    split_plot_design,
    split_plot_report,
)

PARAMETERS = [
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
SEED = 7
MARGIN = 2.0
# Stated before the sheets are filled. High-minus-low temperature is in minutes.
# Negative means the 80 °C cycle dries faster than the 40 °C cycle.
PRIMARY_TEMPERATURE = -6.0
PRIMARY_THICKNESS = 4.0
INTERACTION_AT_THIN = -8.0
INTERACTION_AT_THICK = 0.0


def main() -> None:
    plan = _plan()
    if plan != _plan():
        raise SystemExit("the same seed did not reproduce the booking")
    _check_plan(plan)
    print("Technician sheet for the first three days")
    print(plan["decision_rule"])
    print(plan["manager"]["summary"])
    _print_sheet(plan["run_sheet"])
    print()
    print(
        "Primary synthetic truth, declared first: "
        f"high temperature changes drying time by {PRIMARY_TEMPERATURE:g} min at both thicknesses, "
        f"and the thick film adds {PRIMARY_THICKNESS:g} min. Noise is zero on this sheet."
    )
    filled = record_readings(plan, _panel_outcomes(plan["run_sheet"], PRIMARY_TEMPERATURE, PRIMARY_THICKNESS))
    report = split_plot_report(filled)
    _print_decision("First three days", report)
    if report["decision"]["average"]["label"] != "adopt":
        raise SystemExit("the declared six-minute benefit did not clear the stored margin")
    print()
    print("Reserved day, booked as a confirmation before its outcomes are opened")
    spent = spend_reserve(filled, "confirmation")
    _print_sheet([row for row in spent["run_sheet"] if row["stage"] == "reserve"])
    consistent = split_plot_report(
        record_readings(spent, _panel_outcomes(spent["reserved_sheet"], PRIMARY_TEMPERATURE, PRIMARY_THICKNESS))
    )
    overturned = split_plot_report(
        record_readings(spent, _panel_outcomes(spent["reserved_sheet"], -PRIMARY_TEMPERATURE, PRIMARY_THICKNESS))
    )
    print(
        "Confirmation consistent with the recommendation: "
        f"{consistent['confirmation']['checks']['low_panel']['verdict']}, "
        f"benefit {consistent['confirmation']['checks']['low_panel']['benefit']:g} min."
    )
    print(
        "Confirmation that overturns it: "
        f"{overturned['confirmation']['checks']['low_panel']['verdict']}, "
        f"benefit {overturned['confirmation']['checks']['low_panel']['benefit']:g} min."
    )
    print("The operating decision stays the first three days. A pooled re-fit would be exploratory.")
    print()
    print("Second path: thickness changes the temperature effect")
    interaction_rows = _interaction_outcomes(plan["run_sheet"])
    interaction = split_plot_report(record_readings(plan, interaction_rows))
    _print_decision("Interaction sheet", interaction)
    if not interaction["decision"]["interaction_matters"]:
        raise SystemExit("the declared interaction was not reported")
    print("The reserve repeats both temperatures and both thicknesses. One day is one contrast.")
    print()
    print("If the second day is lost, the reserve has two competing uses")
    lost_cycle = next(row["cycle_id"] for row in plan["run_sheet"] if row["day_id"] == "D2")
    partial = [
        row
        for row in _panel_outcomes(plan["run_sheet"], PRIMARY_TEMPERATURE, PRIMARY_THICKNESS)
        if row["cycle_id"] != lost_cycle
    ]
    lost = split_plot_report(record_readings(plan, partial))
    print(f"Excluded: {lost['excluded'][0]['day_id']}. Replacement: {lost['replacement']}.")
    for option in reserve_options(record_readings(plan, partial)):
        print(f"  {option['purpose']}: {option['resolves']}")
    print()
    print("Interval coverage against a flat panel fit")
    print(
        f"Declared before the draws: {COMPARISON_STUDIES} studies, seed {COMPARISON_SEED}, "
        f"day sd {COMPARISON_DAY_SD:g}, cycle sd {COMPARISON_CYCLE_SD:g}, panel sd {COMPARISON_PANEL_SD:g}, "
        f"temperature effects {COMPARISON_ZERO_EFFECT:g} and {COMPARISON_KNOWN_EFFECT:g}."
    )
    compared = compare_split_plot_intervals(plan)
    for name, scenario in compared["scenarios"].items():
        print(
            f"  {name}: split coverage {scenario['split_plot_coverage']:.3f} "
            f"(SE {scenario['split_plot_coverage_se']:.3f}), "
            f"flat coverage {scenario['flat_coverage']:.3f}, "
            f"split false adopt {scenario['split_plot_false_adopt']:.3f}, "
            f"flat false adopt {scenario['flat_false_adopt']:.3f}."
        )
    zero = compared["scenarios"]["zero_temperature"]
    if zero["split_plot_coverage"] <= zero["flat_coverage"]:
        raise SystemExit("the flat panel interval was not narrower than the between-day interval")
    print(compared["explanation"])


def _plan() -> dict:
    return split_plot_design(
        PARAMETERS,
        16,
        seed=SEED,
        cycle_factor="chamber_temperature_c",
        panel_factor="wet_film_thickness_um",
        block="day",
        days=4,
        cycles_per_day=2,
        reserve_days=1,
        hold_fixed=["relative_humidity_pct"],
        measure="drying time to the touch-dry endpoint",
        outcome_unit="min",
        practical_margin=MARGIN,
        improvement="decrease",
        endpoint_source="illustrative touch-dry method",
        endpoint_scope="acrylic clearcoat on pilot coater PC-2",
    )


def _check_plan(plan: dict) -> None:
    if plan["status"] != "ready":
        raise SystemExit(plan["manager"]["summary"])
    if len(plan["run_sheet"]) != 12 or len(plan["reserved_sheet"]) != 4:
        raise SystemExit("the booking did not commit 12 panels and reserve 4")
    if plan["manager"]["pure_error_df"] != 2:
        raise SystemExit("the first stage did not have two error degrees of freedom")


def _panel_outcomes(rows: list[dict], temperature_effect: float, thickness_effect: float) -> list[dict]:
    readings = []
    for row in rows:
        high = row["settings"]["chamber_temperature_c"] == 80
        thick = row["settings"]["wet_film_thickness_um"] == 120
        outcome = 25.0 + (temperature_effect if high else 0.0) + (thickness_effect if thick else 0.0)
        readings.append(
            {
                "panel_id": row["panel_id"],
                "cycle_id": row["cycle_id"],
                "outcome": outcome,
            }
        )
    return readings


def _interaction_outcomes(rows: list[dict]) -> list[dict]:
    readings = []
    for row in rows:
        high = row["settings"]["chamber_temperature_c"] == 80
        thick = row["settings"]["wet_film_thickness_um"] == 120
        effect = INTERACTION_AT_THICK if thick else INTERACTION_AT_THIN
        readings.append({"panel_id": row["panel_id"], "outcome": 25.0 + (effect if high else 0.0)})
    return readings


def _print_sheet(rows: list[dict]) -> None:
    print("Temperature is set for the cycle. Thickness is set for the panel. Humidity is held.")
    print("day  cycle  pos  panel  thickness µm  temp °C  RH %")
    for row in rows:
        settings = row["settings"]
        print(
            f"{row['day_id']:3}  {row['cycle_id']:5}  {row['position_within_cycle']:3}  {row['panel_id']:5}  "
            f"{settings['wet_film_thickness_um']:12g}  {settings['chamber_temperature_c']:7g}  "
            f"{settings['relative_humidity_pct']:4g}"
        )


def _print_decision(title: str, report: dict) -> None:
    temperature = report["contrasts"]["temperature"]
    decision = report["decision"]
    print(title)
    print(
        f"  temperature high-minus-low {temperature['estimate']:+.3f} min, "
        f"SE {temperature['standard_error']}, df {report['degrees_of_freedom']}, "
        f"decision {decision['average']['label']}."
    )
    print(f"  {decision['summary']}")
    for level, item in decision["by_thickness"].items():
        print(f"  thickness {level}: {item['label']}, benefit interval {item['interval']}")


if __name__ == "__main__":
    np.set_printoptions(precision=4)
    main()
