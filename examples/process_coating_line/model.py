"""Planning models for dry coating mass, fit on the development runs only.

The median uses no settings. The cascade estimates wet loading from the comma
gap and coating ratio, then applies a dry-solids balance. The direct model
uses the same planning-time inputs in one linear equation. Leave-one-out error
on the development runs chooses the model. Validation runs are not an argument.
"""

from __future__ import annotations

import math

import numpy as np

ABSOLUTE_GAIN_G_M2 = 1.0
FEATURES = ("comma_bar_gap_um", "web_speed_m_min", "coating_ratio_percent", "solids_percent")


def freeze(development: list[dict] | tuple[dict, ...]) -> dict:
    """Choose and store the planning model. ``development`` must already be split."""
    runs = list(development)
    if any(run["split"] != "development" for run in runs):
        raise ValueError("model selection accepts development runs only")
    candidates = (
        ("median", _loo(runs, _predict_median)),
        ("cascade", _loo(runs, _predict_cascade)),
        ("direct", _loo(runs, _predict_direct)),
    )
    chosen_name, chosen_rmse = candidates[0]
    for name, rmse in candidates[1:]:
        if chosen_rmse - rmse >= ABSOLUTE_GAIN_G_M2:
            chosen_name, chosen_rmse = name, rmse
    dry = np.array([float(run["dry_loading_g_m2"]) for run in runs])
    centre = float(np.median(dry))
    return {
        "name": chosen_name,
        "loo_rmse_g_m2": chosen_rmse,
        "candidates_loo_rmse_g_m2": {name: rmse for name, rmse in candidates},
        "development_ids": [run["experiment_id"] for run in runs],
        "band_centre_g_m2": centre,
        "closure": _closure(runs),
        "wet_coefficient": _wet_coefficient(runs),
        "direct_coefficients": _direct_coefficients(runs),
        "median_g_m2": centre,
        "measured_wet_ids": [run["experiment_id"] for run in runs if run["wet_loading_role"] == "measured"],
        "display_wet_ids": [run["experiment_id"] for run in runs if run["wet_loading_role"] == "display"],
    }


def predict_dry(model: dict, settings: dict) -> float:
    """Planning prediction from known settings. Measurements on the row are not read."""
    name = model["name"]
    if name == "median":
        return float(model["median_g_m2"])
    if name == "cascade":
        return _cascade_value(settings, model["wet_coefficient"], model["closure"])
    if name == "direct":
        return _direct_value(settings, model["direct_coefficients"])
    raise ValueError(f"unknown model {name}")


def batch_sensitivity(development: list[dict] | tuple[dict, ...]) -> list[dict]:
    """Refit on every batch but one. Batch 2 holds the measured inlet readings."""
    rows = []
    for batch in sorted({int(run["batch"]) for run in development}):
        training = [run for run in development if int(run["batch"]) != batch]
        held = [run for run in development if int(run["batch"]) == batch]
        row = {"left_out_batch": batch, "n_held": len(held)}
        if not training:
            row["note"] = "no runs remain when this batch is left out"
            rows.append(row)
            continue
        row["median_rmse_g_m2"] = _held_rmse(held, [_predict_median(training, run) for run in held])
        row["direct_rmse_g_m2"] = _held_rmse(held, [_predict_direct(training, run) for run in held])
        if len(_measured_wet(training)) < 2:
            row["cascade"] = "no measured inlet readings remain, so the solids balance is not refit"
        else:
            row["cascade_rmse_g_m2"] = _held_rmse(held, [_predict_cascade(training, run) for run in held])
        rows.append(row)
    return rows


def _held_rmse(held: list[dict], predicted: list[float]) -> float:
    actual = np.array([float(run["dry_loading_g_m2"]) for run in held])
    return float(math.sqrt(np.mean(np.square(actual - np.array(predicted)))))


def predict_from_measured_wet(model: dict, run: dict) -> float | None:
    """In-progress estimate. Display readings are not measurements."""
    if run["wet_loading_role"] != "measured" or run["wet_loading_g_m2"] is None:
        return None
    solids = float(run["solids_percent"]) / 100.0
    return float(model["closure"]) * float(run["wet_loading_g_m2"]) * solids


def _loo(runs: list[dict], predictor) -> float:
    errors = []
    for index, run in enumerate(runs):
        training = runs[:index] + runs[index + 1 :]
        errors.append(predictor(training, run) - float(run["dry_loading_g_m2"]))
    return float(math.sqrt(np.mean(np.square(errors))))


def _predict_median(training: list[dict], _settings: dict) -> float:
    return float(np.median([float(run["dry_loading_g_m2"]) for run in training]))


def _predict_cascade(training: list[dict], settings: dict) -> float:
    return _cascade_value(settings, _wet_coefficient(training), _closure(training))


def _predict_direct(training: list[dict], settings: dict) -> float:
    return _direct_value(settings, _direct_coefficients(training))


def _measured_wet(runs: list[dict]) -> list[dict]:
    return [
        run
        for run in runs
        if run["wet_loading_role"] == "measured" and run["wet_loading_g_m2"] is not None and run["solids_percent"]
    ]


def _wet_coefficient(runs: list[dict]) -> float:
    """Wet loading (g/m2) = k * gap (um) * coating ratio / 100, on measured inlet readings."""
    usable = _measured_wet(runs)
    if len(usable) < 2:
        raise RuntimeError("the wet-loading fit needs at least two measured inlet readings")
    factor = np.array([float(run["comma_bar_gap_um"]) * float(run["coating_ratio_percent"]) / 100.0 for run in usable])
    wet = np.array([float(run["wet_loading_g_m2"]) for run in usable])
    return float(np.dot(factor, wet) / np.dot(factor, factor))


def _closure(runs: list[dict]) -> float:
    """Scale in dry = scale * wet * solids fraction. A value of 1 is exact published closure."""
    usable = _measured_wet(runs)
    predicted = np.array([float(run["wet_loading_g_m2"]) * float(run["solids_percent"]) / 100.0 for run in usable])
    actual = np.array([float(run["dry_loading_g_m2"]) for run in usable])
    return float(np.dot(predicted, actual) / np.dot(predicted, predicted))


def _cascade_value(settings: dict, coefficient: float, closure: float) -> float:
    wet = coefficient * float(settings["comma_bar_gap_um"]) * float(settings["coating_ratio_percent"]) / 100.0
    return closure * wet * float(settings["solids_percent"]) / 100.0


def _direct_coefficients(runs: list[dict]) -> list[float]:
    columns = [np.ones(len(runs))]
    columns.extend([float(run[name]) for run in runs] for name in FEATURES)
    features = np.column_stack(columns)
    target = np.array([float(run["dry_loading_g_m2"]) for run in runs])
    coefficients, *_ = np.linalg.lstsq(features, target, rcond=None)
    return [float(value) for value in coefficients]


def _direct_value(settings: dict, coefficients: list[float]) -> float:
    row = [1.0, *(float(settings[name]) for name in FEATURES)]
    return float(np.dot(coefficients, row))
