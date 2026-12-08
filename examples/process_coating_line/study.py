"""Operating decision for dry coating mass on the Warwick pilot coater.

The illustrative band, incumbent rule, and model are fixed from the development
runs. Validation responses are read only while scoring the frozen choice.
"""

from __future__ import annotations

from examples.process_coating_line.model import batch_sensitivity, freeze, predict_dry, predict_from_measured_wet
from examples.process_outcome import named_outcome

BAND_HALF_WIDTH_G_M2 = 15.0
SPECIFICATION = (
    "Illustrative specification, not a customer limit: development-median dry loading "
    f"plus or minus {BAND_HALF_WIDTH_G_M2:.0f} g/m2."
)


def prepare(development: list[dict] | tuple[dict, ...]) -> dict:
    """Freeze the model, band, margin, and incumbent without validation responses."""
    model = freeze(development)
    centre = float(model["band_centre_g_m2"])
    margin = float(model["loo_rmse_g_m2"])
    band = (centre - BAND_HALF_WIDTH_G_M2, centre + BAND_HALF_WIDTH_G_M2)
    incumbent = _incumbent(development, band)
    return {
        "model": model,
        "band_g_m2": band,
        "margin_g_m2": margin,
        "incumbent_id": incumbent["experiment_id"],
        "specification": SPECIFICATION,
    }


def planning_prediction(prepared: dict, settings: dict) -> float:
    """Predict dry loading from known settings. Held-out measurements are not read."""
    return predict_dry(prepared["model"], settings)


def decide(
    prepared: dict,
    development: list[dict] | tuple[dict, ...],
    validation: list[dict] | tuple[dict, ...],
    limits: dict[str, dict[str, float]],
) -> dict:
    incumbent = _by_id(development, prepared["incumbent_id"])
    solids = float(incumbent["solids_percent"])
    ranked = [_candidate(prepared, run, solids) for run in development]
    qualifying = [row for row in ranked if row["qualifies"]]
    faster = [row for row in qualifying if row["web_speed_m_min"] > float(incumbent["web_speed_m_min"])]
    faster.sort(
        key=lambda row: (
            -row["web_speed_m_min"],
            abs(row["predicted_dry_g_m2"] - prepared["model"]["band_centre_g_m2"]),
        )
    )
    incumbent_row = next(row for row in ranked if row["experiment_id"] == incumbent["experiment_id"])
    recommendation, reason, binding = _recommendation(prepared, incumbent, incumbent_row, qualifying, faster)
    selected = faster[0] if recommendation == "faster" else _candidate(prepared, incumbent, solids)
    validation_rows = [_validation_row(prepared, development, run) for run in validation]
    reversals = [row for row in validation_rows if row["reverses_pass_fail"]]
    sheet = _confirmation(prepared, development, incumbent, limits, selected, recommendation)
    question = {
        "how_much_faster_m_min": None
        if recommendation != "faster"
        else float(selected["web_speed_m_min"]) - float(incumbent["web_speed_m_min"]),
        "binding_constraint": binding,
        "observation_that_would_change_this_answer": sheet["what_would_change_the_recommendation"],
    }
    return {
        "label": "measured development fit; validation scored once; confirmation runs are proposed, not observed",
        "specification": prepared["specification"],
        "model": prepared["model"]["name"],
        "model_fit": prepared["model"],
        "margin_g_m2": prepared["margin_g_m2"],
        "band_g_m2": list(prepared["band_g_m2"]),
        "incumbent_id": incumbent["experiment_id"],
        "incumbent_speed_m_min": float(incumbent["web_speed_m_min"]),
        "incumbent_predicted_dry_g_m2": selected["predicted_dry_g_m2"]
        if recommendation != "faster"
        else planning_prediction(prepared, incumbent),
        "recommendation": recommendation,
        "reason": reason,
        "selected": selected,
        "question": question,
        "outcome": named_outcome(
            "dry_loading",
            planning_prediction(prepared, incumbent),
            "g/m2",
            prepared["margin_g_m2"],
            "g/m2",
            "development leave-one-out RMSE of the frozen planning model; validation was not used to choose it",
        ),
        "validation": validation_rows,
        "n_display_wet_excluded": len(prepared["model"]["display_wet_ids"]),
        "n_validation_scored": len(validation_rows),
        "n_reversals": len(reversals),
        "batch_sensitivity": batch_sensitivity(development),
        "confirmation": sheet,
        "candidates": ranked,
    }


def _incumbent(runs: list[dict] | tuple[dict, ...], band: tuple[float, float]) -> dict:
    inside = [run for run in runs if band[0] <= float(run["dry_loading_g_m2"]) <= band[1]]
    pool = inside or list(runs)
    centre = 0.5 * (band[0] + band[1])

    def key(run: dict) -> tuple:
        return (
            -float(run["web_speed_m_min"]),
            abs(float(run["dry_loading_g_m2"]) - centre),
            run["experiment_id"],
        )

    return sorted(pool, key=key)[0]


def _candidate(prepared: dict, run: dict, solids: float) -> dict:
    settings = {name: run[name] for name in run}
    settings["solids_percent"] = solids
    predicted = planning_prediction(prepared, settings)
    margin = float(prepared["margin_g_m2"])
    low, high = prepared["band_g_m2"]
    interval = (predicted - margin, predicted + margin)
    qualifies = interval[0] >= low and interval[1] <= high
    return {
        "experiment_id": run["experiment_id"],
        "batch": run["batch"],
        "web_speed_m_min": float(run["web_speed_m_min"]),
        "comma_bar_gap_um": float(run["comma_bar_gap_um"]),
        "oven_temperature_C": float(run["oven_temperature_C"]),
        "air_speed_m_s": float(run["air_speed_m_s"]),
        "coating_ratio_percent": float(run["coating_ratio_percent"]),
        "predicted_dry_g_m2": predicted,
        "interval_g_m2": [interval[0], interval[1]],
        "qualifies": qualifies,
        "defects": run["defects"],
        "support": "observed development run",
    }


def _recommendation(
    prepared: dict,
    incumbent: dict,
    incumbent_row: dict,
    _qualifying: list[dict],
    faster: list[dict],
) -> tuple[str, str, str]:
    margin = float(prepared["margin_g_m2"])
    half = BAND_HALF_WIDTH_G_M2
    if margin >= half:
        reason = (
            f"The leave-one-out error is {margin:.1f} g/m2 and the illustrative band is only "
            f"{2 * half:.0f} g/m2 wide. No setting can be shown to lie inside the band."
        )
        return "insufficient evidence", reason, "practical error margin wider than the illustrative band"
    if not incumbent_row["qualifies"]:
        reason = (
            f"The measured dry loading of {incumbent['experiment_id']} is inside the illustrative band, "
            f"so it stays the current run at {float(incumbent['web_speed_m_min']):.1f} m/min. "
            f"Its planning prediction is {incumbent_row['predicted_dry_g_m2']:.1f} g/m2 and the "
            f"±{margin:.1f} g/m2 interval does not lie inside the band. A faster setting is not qualified."
        )
        return "insufficient evidence", reason, "planning interval does not fit inside the illustrative band"
    if not faster:
        reason = (
            "No observed faster setting has its whole prediction interval inside the illustrative band. "
            f"The incumbent remains {incumbent['experiment_id']} at {float(incumbent['web_speed_m_min']):.1f} m/min."
        )
        return "retain incumbent", reason, "no faster observed setting qualifies"
    chosen = faster[0]
    reason = (
        f"{chosen['experiment_id']} at {chosen['web_speed_m_min']:.1f} m/min is faster than "
        f"{incumbent['experiment_id']} at {float(incumbent['web_speed_m_min']):.1f} m/min, "
        f"and its predicted dry loading {chosen['predicted_dry_g_m2']:.1f} g/m2 stays inside the band "
        f"after the {margin:.1f} g/m2 margin."
    )
    return "faster", reason, "highest qualifying web speed"


def _validation_row(prepared: dict, development, run: dict) -> dict:
    predicted = planning_prediction(prepared, run)
    actual = float(run["dry_loading_g_m2"])
    signed = predicted - actual
    low, high = prepared["band_g_m2"]
    actual_pass = low <= actual <= high
    predicted_pass = low <= predicted <= high
    margin = float(prepared["margin_g_m2"])
    training = [item["dry_loading_g_m2"] for item in development]
    baseline = float(sorted(training)[len(training) // 2])
    return {
        "experiment_id": run["experiment_id"],
        "batch": run["batch"],
        "actual_dry_g_m2": actual,
        "predicted_dry_g_m2": predicted,
        "in_progress_dry_g_m2": predict_from_measured_wet(prepared["model"], run),
        "signed_error_g_m2": signed,
        "absolute_error_g_m2": abs(signed),
        "baseline_dry_g_m2": baseline,
        "actual_inside_band": actual_pass,
        "predicted_inside_band": predicted_pass,
        "interval_inside_band": predicted - margin >= low and predicted + margin <= high,
        "reverses_pass_fail": actual_pass != predicted_pass,
        "defects": run["defects"],
        "new_batch": run["batch"] not in {item["batch"] for item in development},
    }


def _confirmation(prepared, development, incumbent, limits, selected, recommendation: str) -> dict:
    high_speed = float(limits["web_speed_m_min"]["high"])
    proposed_speed = high_speed if float(incumbent["web_speed_m_min"]) < high_speed else high_speed + 1.0
    contrast = {name: incumbent[name] for name in incumbent}
    contrast["web_speed_m_min"] = proposed_speed
    feasible = proposed_speed <= high_speed
    observed = [
        run
        for run in development
        if abs(float(run["web_speed_m_min"]) - proposed_speed) < 1e-9 and _same_settings(run, incumbent)
    ]
    nearest = _nearest_faster(development, incumbent)
    changed = nearest is not None and not _same_settings(nearest, incumbent)
    if feasible:
        identity = (
            "This exact setting was already run."
            if observed
            else "This combination of observed levels was not run. It is a designed contrast, not observed support."
        )
        confound = (
            f"The nearest observed faster run is {nearest['experiment_id']}. "
            "It also changes other operator settings, so it does not identify web speed alone."
            if changed and nearest is not None
            else "An observed run differs from the incumbent only in web speed."
        )
        change = (
            "Measure dry loading in g/m2. A result inside the illustrative band, after allowing the frozen margin, "
            "would support the faster speed. A result outside the band would keep the incumbent."
        )
    else:
        identity = f"Web speed {proposed_speed:.1f} m/min is above the operated high level of {high_speed:.1f} m/min."
        confound = "The design has no faster level to contrast."
        change = "The revised question is whether the coater can run above its studied high speed, which this sheet cannot answer."
    return {
        "feasible": feasible,
        "constraint": None if feasible else identity,
        "revised_question": None if feasible else change,
        "what_would_change_the_recommendation": change,
        "confounding": confound,
        "runs": [
            _sheet_row(
                "Repeat the incumbent",
                incumbent,
                "Confirm the incumbent dry loading on the same slurry batch.",
                "A dry loading outside the illustrative band would retire the incumbent.",
            ),
            _sheet_row(
                "Faster speed contrast",
                contrast,
                identity + " " + confound,
                change,
            ),
        ],
        "recommendation": recommendation,
        "selected_id": selected["experiment_id"],
    }


def _sheet_row(purpose: str, settings: dict, measure: str, change: str) -> dict:
    return {
        "purpose": purpose,
        "experiment_basis": settings.get("experiment_id", "designed contrast"),
        "batch_assumption": f"batch {settings.get('batch')} solids unless a new slurry is recorded",
        "comma_bar_gap_um": float(settings["comma_bar_gap_um"]),
        "web_speed_m_min": float(settings["web_speed_m_min"]),
        "oven_temperature_C": float(settings["oven_temperature_C"]),
        "air_speed_m_s": float(settings["air_speed_m_s"]),
        "coating_ratio_percent": float(settings["coating_ratio_percent"]),
        "measure": measure,
        "result_that_would_change_the_recommendation": change,
        "units": "dry loading g/m2; web speed m/min",
    }


def _nearest_faster(runs, incumbent: dict) -> dict | None:
    faster = [run for run in runs if float(run["web_speed_m_min"]) > float(incumbent["web_speed_m_min"])]
    if not faster:
        return None
    return min(faster, key=lambda run: _setting_distance(run, incumbent))


def _setting_distance(left: dict, right: dict) -> float:
    scales = {
        "comma_bar_gap_um": 60.0,
        "oven_temperature_C": 25.0,
        "air_speed_m_s": 10.0,
        "coating_ratio_percent": 40.0,
    }
    return sum(abs(float(left[name]) - float(right[name])) / scale for name, scale in scales.items())


def _same_settings(left: dict, right: dict) -> bool:
    names = ("comma_bar_gap_um", "oven_temperature_C", "air_speed_m_s", "coating_ratio_percent")
    return all(abs(float(left[name]) - float(right[name])) < 1e-9 for name in names)


def _by_id(runs, experiment_id: str) -> dict:
    return next(run for run in runs if run["experiment_id"] == experiment_id)
