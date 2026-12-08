"""Fit a day-7 strength study on development groups and calibrate on the rest.

Final-group day-28 labels are not read. The GP interval uses the unrounded
posterior standard deviation. The age baseline keeps a fixed ±5 MPa decision
tolerance and does not receive a calibrated scale.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from sator_os_engine.materials.grouping import Split, assign_split
from sator_os_engine.materials.loaders import strength_predict, strength_records
from sator_os_engine.materials.trust import STRENGTH_TARGET_MPA, STRENGTH_TOLERANCE_MPA, decide

GP_SCALE_GRID = (1.0, 1.28, 1.64, 1.96, 2.58)
MINIMUM_CALIBRATION = 30
INTENDED_COVERAGE = 0.90
BASELINE_HALF_WIDTH_NAME = "fixed decision tolerance"


@dataclass(frozen=True)
class IntervalRule:
    scale: float | None
    status: str
    coverage: float | None
    eligible: int
    coverage_by_scale: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class SavedForecast:
    value_mpa: float | None
    uncertainty_mpa: float | None
    displayed_sd_mpa: float | None
    interval_scale: float | None
    interval_status: str
    support: str
    group_id: str
    role: str
    split_identity: str
    calibration_identity: str
    development_identity: str
    shape: float | None
    ratio: float | None
    baseline_value_mpa: float | None
    baseline_half_width_mpa: float
    baseline_half_width_name: str


class Day7Study:
    def __init__(
        self,
        split: Split,
        model,
        train_count: int,
        shape: float | None,
        ratio: float | None,
        interval: IntervalRule,
        development_identity: str,
        calibration_identity: str,
    ) -> None:
        self.split = split
        self.model = model
        self.train_count = train_count
        self.shape = shape
        self.ratio = ratio
        self.interval = interval
        self.development_identity = development_identity
        self.calibration_identity = calibration_identity
        self.group_counts = split.counts()

    @property
    def split_identity(self) -> str:
        return self.split.identity()


def choose_gp_scale(
    means: list[float | None],
    sds: list[float | None],
    measured: list[float | None],
    *,
    grid: tuple[float, ...] = GP_SCALE_GRID,
    coverage: float = INTENDED_COVERAGE,
    minimum: int = MINIMUM_CALIBRATION,
) -> IntervalRule:
    """Smallest grid scale with the requested coverage. Standard deviations stay unrounded."""
    rows = []
    for mean, deviation, value in zip(means, sds, measured, strict=True):
        if mean is None or deviation is None or value is None:
            continue
        rows.append((float(mean), float(deviation), float(value)))
    eligible = len(rows)
    if eligible < minimum:
        return IntervalRule(None, "insufficient calibration", None, eligible)
    fractions = []
    for scale in grid:
        hits = sum(mean - scale * deviation <= value <= mean + scale * deviation for mean, deviation, value in rows)
        fractions.append((float(scale), hits / eligible))
    for scale, fraction in fractions:
        if fraction >= coverage:
            return IntervalRule(scale, "calibrated", fraction, eligible, tuple(fractions))
    return IntervalRule(None, "insufficient calibration", None, eligible, tuple(fractions))


def fit_day7_study(mixes: list, *, minimum_calibration: int = MINIMUM_CALIBRATION) -> Day7Study:
    split = assign_split(mixes)
    development = sorted(
        (mix for mix in mixes if split.group_of(mix).role == "development"),
        key=lambda mix: mix.ingredients,
    )
    calibration = sorted(
        (mix for mix in mixes if split.group_of(mix).role == "calibration"),
        key=lambda mix: (split.group_of(mix).group_id, mix.ingredients),
    )
    predict = strength_predict()
    model, train_count = predict.fit_recipe_gp(development)
    shape = predict.development_shape(development)
    ratio = predict.development_ratio(development)
    means: list[float | None] = []
    deviations: list[float | None] = []
    measured: list[float | None] = []
    group_ids: list[str] = []
    for mix in calibration:
        if mix.mean_at(predict.TARGET_AGE) is None:
            continue
        posterior = predict.recipe_posterior(model, train_count, mix)
        means.append(posterior.strength_mpa)
        deviations.append(posterior.uncertainty_mpa)
        measured.append(mix.mean_at(predict.TARGET_AGE))
        group_ids.append(split.group_of(mix).group_id)
    interval = choose_gp_scale(means, deviations, measured, minimum=minimum_calibration)
    return Day7Study(
        split,
        model,
        train_count,
        shape,
        ratio,
        interval,
        _digest([_mix_payload(mix) for mix in sorted(development, key=lambda mix: mix.ingredients)]),
        _digest(
            {
                "eligible": interval.eligible,
                "groups": [[group_id, value] for group_id, value in zip(group_ids, measured, strict=True)],
                "scale": interval.scale,
                "status": interval.status,
            }
        ),
    )


def forecast_mix(study: Day7Study, mix) -> SavedForecast:
    """Day-7 forecast. Breaks after day 7 on the query are ignored."""
    predict = strength_predict()
    records = strength_records()
    visible = records.Mix(
        mix.ingredients,
        tuple((age, values) for age, values in mix.strengths_by_age if age <= predict.FORECAST_ORIGIN),
    )
    posterior = predict.recipe_posterior(study.model, study.train_count, visible)
    baseline = predict.day7_baseline(visible, study.shape, study.ratio)
    group = study.split.group_of(mix)
    deviation = posterior.uncertainty_mpa
    return SavedForecast(
        posterior.strength_mpa,
        deviation,
        None if deviation is None else float(f"{deviation:.1f}"),
        study.interval.scale,
        study.interval.status,
        predict.forecast_group(visible),
        group.group_id,
        group.role,
        study.split_identity,
        study.calibration_identity,
        study.development_identity,
        study.shape,
        study.ratio,
        baseline.strength_mpa,
        STRENGTH_TOLERANCE_MPA,
        BASELINE_HALF_WIDTH_NAME,
    )


@dataclass(frozen=True)
class ExternalForecast:
    """A query that is not a member of the fitted split."""

    external_id: str
    value_mpa: float | None
    method: str
    support: str
    ratio: float | None
    shape: float | None
    half_width_mpa: float
    half_width_name: str
    call: str | None
    gp_decision: str
    gp_reason: str
    split_identity: str
    development_identity: str
    calibration_identity: str
    interval_status: str


def forecast_external(study: Day7Study, *, external_id: str, day7_mpa: float | None) -> ExternalForecast:
    """Apply the frozen fit to another lab's day-7 strength.

    The query is not inserted into the split. Without the seven ingredient
    quantities the recipe GP stays withheld. A day-28 label is not an input.
    """
    predict = strength_predict()
    records = strength_records()
    breaks = () if day7_mpa is None else ((predict.FORECAST_ORIGIN, (float(day7_mpa),)),)
    visible = records.Mix((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), breaks)
    baseline = predict.day7_baseline(visible, study.shape, study.ratio)
    call = None
    if baseline.strength_mpa is not None:
        decision = decide(baseline.strength_mpa, STRENGTH_TOLERANCE_MPA, STRENGTH_TARGET_MPA)
        call = None if decision is None else decision.call
    return ExternalForecast(
        external_id,
        baseline.strength_mpa,
        baseline.name,
        predict.forecast_group(visible),
        study.ratio,
        study.shape,
        STRENGTH_TOLERANCE_MPA,
        BASELINE_HALF_WIDTH_NAME,
        call,
        "withheld",
        "recipe descriptors absent",
        study.split_identity,
        study.development_identity,
        study.calibration_identity,
        study.interval.status,
    )


def _mix_payload(mix) -> dict:
    return {
        "breaks": [
            {"age": int(age), "values": [float(value) for value in values]} for age, values in mix.strengths_by_age
        ],
        "ingredients": [float(value) for value in mix.ingredients],
    }


def _digest(payload) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
