"""Twelve-slot coating screen, starting from an empty history.

One command, from the repository root:

    python examples/screening_coating_panels.py

The ranges below are illustrative planning inputs for a lab that coats and
dries each panel on its own. They are not measurements. The filled outcomes
and the Sobol comparison are synthetic, with the effects named before any
result is drawn.

Endpoint: minutes for the panel to reach the lab's written touch-dry point.
Budget: 12 panel slots. Eight corners, three independent centre panels, and
one slot left open. The same seed reproduces the run order.
"""

from __future__ import annotations

import numpy as np

from sator_os_engine.core.models.optimize import OptimizationConfig, OptimizeRequest
from sator_os_engine.core.optimizer.mobo_engine import run_optimization
from sator_os_engine.core.optimizer.screening import (
    SCREENING_COMPARISON_DEFINITION,
    SCREENING_COMPARISON_METRIC,
    compare_screening_designs,
    contrast_report,
    curvature_follow_up,
    observations_from_sheet,
    screening_design,
)

# Illustrative, engineer-supplied operating window.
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
MEASURE = "drying time to the touch-dry endpoint"
SEED = 7
BUDGET = 12
RESERVE = 1
CENTRE_REPLICATES = 3
SCOPE = "acrylic clearcoat on pilot coater PC-2"
# Illustrative labels for this demonstration, not a cited laboratory record.
SOURCE_WINDOW = "illustrative pilot-line window"
SOURCE_ENDPOINT = "illustrative touch-dry method"
SOURCE_REFERENCE = "illustrative standard panel"
# A one-minute change in touch-dry time is the smallest difference this
# demonstration treats as large enough to carry a factor into the next batch.
PRACTICAL_MARGIN_MIN = 1.0

# Synthetic drying time on the coded -1/0/+1 scale, in minutes.
# Stated before the simulated sheet and the design comparison are drawn.
INTERCEPT = 25.0
FACTORIAL_EFFECTS = {
    "wet_film_thickness_um": 4.0,
    "chamber_temperature_c": -6.0,
    "relative_humidity_pct": 3.0,
    "wet_film_thickness_um*chamber_temperature_c": 0.0,
    "wet_film_thickness_um*relative_humidity_pct": 1.5,
    "chamber_temperature_c*relative_humidity_pct": 0.0,
    "wet_film_thickness_um*chamber_temperature_c*relative_humidity_pct": 0.0,
}
CENTRE_SHIFT = 5.0
SHEET_NOISE_SD = 0.25
SHEET_NOISE_SEED = 21


def main() -> None:
    plan = _plan()
    repeat = _plan()
    if plan != repeat:
        raise SystemExit("the same seed did not reproduce the run sheet")
    _check_plan(plan)
    print("Unfilled engineer run sheet")
    print(f"Measure: {MEASURE} (min). Seed {SEED}.")
    _print_sheet(plan)
    print()
    print("Manager summary")
    _print_manager(plan)
    print()
    print("Filled with a synthetic coating response")
    print(
        "Truth, coded units: intercept "
        f"{INTERCEPT:g} min, factorial effects {FACTORIAL_EFFECTS}, "
        f"plus {CENTRE_SHIFT:g} min at the centre only, noise sd {SHEET_NOISE_SD:g}."
    )
    outcomes = _simulate(plan)
    for row, outcome in zip(plan["run_sheet"], outcomes, strict=True):
        row["outcome"] = outcome
    _print_sheet(plan)
    observed = observations_from_sheet(plan)
    print(f"Observation rows for the existing optimizer: {len(observed['X'])} X and Y values.")
    report = contrast_report(plan, outcomes)
    print()
    print("Contrasts from this synthetic sheet")
    print(report["support_rule"])
    print(report["actionable_rule"])
    print(f"Practical margin stored on the plan: {report['practical_margin']:g} min.")
    for name, value in report["coefficients"].items():
        effect = report["effects"][name]
        if name in report["actionable"]:
            mark = "actionable"
        elif name in report["supported"]:
            mark = "detectable, below the margin"
        else:
            mark = "not detectable"
        print(f"  {name}: low-to-high {effect:+.3f} min (coded coefficient {value:+.3f}, {mark})")
    print(f"  low-to-high pure-error standard error: {report['effect_standard_error']:.3f} min")
    curvature_mark = "actionable" if report["curvature_actionable"] else "not actionable"
    print(f"  curvature (centre residual at the physical centre): {report['curvature']:+.3f} min ({curvature_mark})")
    print("  Curvature here does not name the curved factor.")
    print()
    print("Next learning batch, to locate curvature")
    follow = curvature_follow_up(plan)
    print(follow["reason"])
    for row in follow["runs"]:
        print(f"  varies {row['varies']}: {row['settings']}")
    print()
    print("If the next goal is a shorter drying time, hand the same rows to the optimizer")
    suggestion = _optimize(observed)
    print(f"  synthetic suggestion: {suggestion}")
    print()
    print("Screening comparison against Sobol")
    print(f"Metric, declared before the run: {SCREENING_COMPARISON_METRIC}")
    print(SCREENING_COMPARISON_DEFINITION)
    print(
        "The comparison truth is the factorial effects above, with no centre shift. "
        "A centre-only shift is a different question from contrast error under that model."
    )
    comparison = compare_screening_designs(
        PARAMETERS,
        budget=BUDGET,
        reserve=RESERVE,
        centre_replicates=CENTRE_REPLICATES,
        seed=SEED,
        coefficients=FACTORIAL_EFFECTS,
        noise_sd=1.0,
        n_realizations=25,
        realization_seed=11,
    )
    _print_arm("factorial", comparison["factorial"])
    _print_arm("sobol", comparison["sobol"])
    print("Origin: synthetic. Both arms use 11 physical runs and 1 reserved slot.")


def _plan() -> dict:
    return screening_design(
        PARAMETERS,
        BUDGET,
        seed=SEED,
        centre_replicates=CENTRE_REPLICATES,
        reserve=RESERVE,
        measure=MEASURE,
        outcome_unit="min",
        endpoint_source=SOURCE_ENDPOINT,
        endpoint_scope=SCOPE,
        practical_margin=PRACTICAL_MARGIN_MIN,
        references=[
            {
                "name": "standard panel",
                "settings": {
                    "wet_film_thickness_um": 80,
                    "chamber_temperature_c": 60,
                    "relative_humidity_pct": 50,
                },
                "source": SOURCE_REFERENCE,
                "scope": SCOPE,
            }
        ],
    )


def _check_plan(plan: dict) -> None:
    if plan["status"] != "ready" or not plan["manager"]["effects_estimable"]:
        raise SystemExit(plan["manager"]["summary"])
    sheet = plan["run_sheet"]
    centres = [row["run_order"] for row in sheet if row["role"] == "centre"]
    corners = [row for row in sheet if row["role"] == "corner"]
    if len(sheet) != 11 or centres != [3, 6, 9] or len(corners) != 8:
        raise SystemExit("the twelve-slot sheet is not 8 corners and 3 spread centres")
    if plan["manager"]["committed"] + plan["manager"]["reserved"] != BUDGET:
        raise SystemExit("the budget does not account for every physical repeat and the open slot")
    if plan["manager"]["model_rank"] != 9 or plan["manager"]["pure_error_df"] != 2:
        raise SystemExit("the declared model is not full rank with two pure-error degrees of freedom")
    if plan["unattributed"] or plan["practical_margin"] != PRACTICAL_MARGIN_MIN:
        raise SystemExit("the plan is missing a rule attribution or the practical margin")
    ranges = [rule for rule in plan["rules"] if rule["kind"] == "range"]
    if any(rule["source"] != SOURCE_WINDOW or rule["scope"] != SCOPE or not rule["unit"] for rule in ranges):
        raise SystemExit("a factor range is missing its source, unit, or scope")
    for row in sheet:
        for param in PARAMETERS:
            value = row["settings"][param["name"]]
            if not param["min"] <= value <= param["max"]:
                raise SystemExit(f"{row['run_id']} leaves the declared bounds")


def _simulate(plan: dict) -> list[float]:
    rng = np.random.default_rng(SHEET_NOISE_SEED)
    outcomes = []
    for row in plan["run_sheet"]:
        coded = row["coded"]
        value = INTERCEPT
        for name, weight in FACTORIAL_EFFECTS.items():
            term = 1.0
            for part in name.split("*"):
                term *= float(coded[part])
            value += weight * term
        if row["role"] == "centre":
            value += CENTRE_SHIFT
        value += float(rng.normal(0.0, SHEET_NOISE_SD))
        outcomes.append(value)
    return outcomes


def _optimize(observed: dict) -> dict:
    request = OptimizeRequest(
        dataset=observed,
        search_space={"parameters": PARAMETERS},
        objectives={"drying_time_min": {"goal": "min"}},
        optimization_config=OptimizationConfig(
            acquisition="qei",
            mode="lab",
            batch_size=1,
            seed=SEED,
            advanced={"num_restarts": 2, "raw_samples": 16, "acq_maxiter": 20},
        ),
    )
    result = run_optimization(request, device="cpu")
    candidate = dict(result["predictions"][0]["candidate"])
    for param in PARAMETERS:
        value = float(candidate[param["name"]])
        if not param["min"] <= value <= param["max"]:
            raise SystemExit(f"the optimizer left {param['name']} outside its bounds")
    return candidate


def _print_sheet(plan: dict) -> None:
    print(f"{'run':<5}{'order':<7}{'role':<8}{'rep':<5}{'thickness µm':>14}{'temp °C':>10}{'RH %':>8}{'outcome':>10}")
    for row in plan["run_sheet"]:
        settings = row["settings"]
        outcome = "" if row["outcome"] is None else f"{float(row['outcome']):.2f}"
        print(
            f"{row['run_id']:<5}{row['run_order']:<7}{row['role']:<8}"
            f"{row['replicate_index']:<5}"
            f"{settings['wet_film_thickness_um']:>14.0f}"
            f"{settings['chamber_temperature_c']:>10.0f}"
            f"{settings['relative_humidity_pct']:>8.0f}"
            f"{outcome:>10}"
        )
    for slot in plan["reserved_slots"]:
        print(f"open slot {slot['slot']}: {slot['purpose']}")


def _print_manager(plan: dict) -> None:
    manager = plan["manager"]
    print(manager["summary"])
    print(f"Committed {manager['committed']}, reserved {manager['reserved']}, budget {manager['budget']}.")
    print(f"Practical margin: {plan['practical_margin']:g} {plan['outcome_unit']}.")
    for rule in plan["rules"]:
        print(
            f"  {rule['kind']}: {rule['applies_to']} | {rule['unit'] or 'see factor units'} | {rule['source']} | {rule['scope']}"
        )
    for effect in manager["effects"]:
        print(f"  estimable: {effect}")
    for item in manager["cannot_estimate"]:
        print(f"  not from this batch: {item}")
    for item in manager["decisions"]:
        print(f"  decision: {item}")


def _print_arm(name: str, arm: dict) -> None:
    print(
        f"  {name}: mean RMSE {arm['mean_rmse']:.3f}, "
        f"model rank {arm['model_rank']} of {arm['model_columns']}, "
        f"pure-error df {arm['pure_error_df']}, "
        f"physical runs {arm['physical_runs']}, reserve {arm['reserve']}"
    )


if __name__ == "__main__":
    main()
