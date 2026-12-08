"""Grouped day-7 forecasts stay inside the frozen split.

Artificial mixes only. The UCI table is not loaded here.
"""

from __future__ import annotations

import random

import pytest

from sator_os_engine.materials.grouping import assign_split
from sator_os_engine.materials.loaders import strength_records
from sator_os_engine.materials.study import choose_gp_scale, fit_day7_study, forecast_external, forecast_mix
from sator_os_engine.materials.trust import STRENGTH_TARGET_MPA, decide


def test_groups_stay_disjoint_when_rows_are_shuffled():
    mixes = _population()
    forward = assign_split(mixes)
    shuffled = list(mixes)
    random.Random(4).shuffle(shuffled)
    backward = assign_split(list(reversed(shuffled)))
    assert _role_map(forward) == _role_map(backward)
    roles = {group.role for group in forward.groups}
    assert roles == {"development", "calibration", "final"}
    by_role = {role: {group.group_id for group in forward.groups if group.role == role} for role in roles}
    assert by_role["development"].isdisjoint(by_role["calibration"])
    assert by_role["development"].isdisjoint(by_role["final"])
    assert by_role["calibration"].isdisjoint(by_role["final"])
    counts = forward.counts()
    assert sum(item["groups"] for item in counts.values()) == len(forward.groups)
    assert sum(item["mixes"] for item in counts.values()) == len(mixes)
    assert sum(item["mixes"] for item in counts.values()) == sum(item["groups"] for item in counts.values()) + 1
    assert sum(item["specimens"] for item in counts.values()) > len(mixes)
    close = [mix for mix in mixes if mix.ingredients[0] in (100.0, 100.4)]
    assert forward.group_of(close[0]).group_id == forward.group_of(close[1]).group_id
    assert forward.group_of(close[0]).mix_count == 2
    assert forward.group_of(close[0]).specimen_count == 6


def test_rounded_posterior_sd_changes_the_call_and_the_scale():
    raw_call = decide(40.42, 0.44, STRENGTH_TARGET_MPA)
    rounded_call = decide(40.42, float(f"{0.44:.1f}"), STRENGTH_TARGET_MPA)
    assert raw_call is not None and rounded_call is not None
    assert raw_call.call == "unresolved"
    assert rounded_call.call == "above"
    means = [50.0] * 8 + [40.35, 40.35]
    measured = [50.0] * 8 + [39.96, 39.96]
    raw = choose_gp_scale(means, [1.0] * 8 + [0.36, 0.36], measured, minimum=10)
    rounded = choose_gp_scale(means, [1.0] * 8 + [float(f"{0.36:.1f}")] * 2, measured, minimum=10)
    assert raw.scale == 1.28
    assert raw.status == "calibrated"
    assert rounded.scale == 1.0
    assert raw.eligible == 10


def test_final_label_and_a_later_break_leave_the_saved_forecast_unchanged():
    mixes = _population()
    study = fit_day7_study(mixes, minimum_calibration=2)
    final = next(mix for mix in mixes if study.split.group_of(mix).role == "final" and mix.mean_at(7) is not None)
    recipe_only = next(mix for mix in mixes if mix.mean_at(7) is None and mix.mean_at(3) is None)
    saved = forecast_mix(study, final)
    with_later = forecast_mix(study, _replace_breaks(final, _later(final)))
    bare = forecast_mix(study, _replace_breaks(recipe_only, ((28, (80.0,)),)))
    revealed = forecast_mix(study, _replace_breaks(recipe_only, ((28, (10.0,)), (90, (99.0,)))))
    changed = [_replace_breaks(mix, _later(mix)) if mix is final else mix for mix in mixes]
    refit = fit_day7_study(changed, minimum_calibration=2)
    again = forecast_mix(refit, _replace_breaks(final, _later(final)))
    calibration = next(mix for mix in mixes if study.split.group_of(mix).role == "calibration")
    leaked = [_replace_breaks(mix, ((7, (20.0,)), (28, (5.0,)))) if mix is calibration else mix for mix in mixes]
    moved = fit_day7_study(leaked, minimum_calibration=2)

    assert saved.value_mpa == with_later.value_mpa == again.value_mpa
    assert saved.uncertainty_mpa == with_later.uncertainty_mpa == again.uncertainty_mpa
    assert saved.uncertainty_mpa is not None
    assert float(f"{saved.uncertainty_mpa:.1f}") == saved.displayed_sd_mpa
    assert saved.development_identity == again.development_identity
    assert saved.calibration_identity == again.calibration_identity
    assert saved.split_identity == again.split_identity
    assert saved.shape == again.shape
    assert saved.ratio == again.ratio
    assert saved.interval_scale == again.interval_scale
    assert saved.group_id == again.group_id
    assert saved.support == "day-7 break"
    assert bare.support == "no early break"
    assert bare.value_mpa == revealed.value_mpa
    assert bare.uncertainty_mpa == revealed.uncertainty_mpa
    assert bare.value_mpa is not None
    assert saved.baseline_half_width_mpa == 5.0
    assert saved.baseline_half_width_name == "fixed decision tolerance"
    assert saved.baseline_value_mpa is not None
    assert moved.calibration_identity != study.calibration_identity
    counts = study.group_counts
    assert set(counts) == {"development", "calibration", "final"}
    assert all(item["groups"] > 0 and item["mixes"] >= item["groups"] for item in counts.values())


def test_calibration_identity_is_unchanged_when_a_group_is_shuffled():
    mixes = _calibration_pair()
    forward = fit_day7_study(mixes, minimum_calibration=2)
    pair = [mix for mix in mixes if forward.split.group_of(mix).mix_count == 2]
    assert len(pair) == 2
    assert {forward.split.group_of(mix).role for mix in pair} == {"calibration"}
    assert pair[0].mean_at(28) != pair[1].mean_at(28)
    query = next(mix for mix in mixes if forward.split.group_of(mix).role == "final")
    saved = forecast_mix(forward, query)
    shuffled = list(reversed(mixes))
    backward = fit_day7_study(shuffled, minimum_calibration=2)
    assert forward.calibration_identity == backward.calibration_identity
    assert forward.development_identity == backward.development_identity
    assert forward.interval.coverage_by_scale == backward.interval.coverage_by_scale
    assert forecast_mix(backward, query).value_mpa == saved.value_mpa


def test_external_query_is_not_added_to_the_uci_split():
    mixes = _population()
    study = fit_day7_study(mixes, minimum_calibration=2)
    before = (study.split_identity, study.development_identity, study.calibration_identity)
    forecast = forecast_external(study, external_id="other-lab", day7_mpa=20.0)
    stranger = _mix(strength_records(), 1.0, ((7, (20.0,)), (28, (80.0,))))
    assert forecast.value_mpa == study.ratio * 20.0
    assert forecast.method == "ratio"
    assert forecast.gp_decision == "withheld"
    assert forecast.gp_reason == "recipe descriptors absent"
    assert forecast.external_id == "other-lab"
    assert (study.split_identity, study.development_identity, study.calibration_identity) == before
    with pytest.raises(KeyError):
        study.split.group_of(stranger)


def _population():
    records = strength_records()
    mixes = []
    mixes.append(_mix(records, 100.0, ((7, (22.0, 24.0)), (28, (35.0, 45.0)))))
    mixes.append(_mix(records, 100.4, ((7, (21.0,)), (28, (40.0,)))))
    mixes.append(_mix(records, 160.0, ((14, (30.0,)), (28, (42.0,)))))
    for index in range(10):
        cement = 220.0 + index * 40.0
        mixes.append(_mix(records, cement, ((7, (18.0 + index,)), (28, (36.0 + index,)))))
    return mixes


def _calibration_pair():
    records = strength_records()
    for offset in range(400):
        anchor = 100.0 + offset
        mixes = [
            _mix(records, anchor, ((7, (22.0,)), (28, (30.0,)))),
            _mix(records, anchor + 0.4, ((7, (21.0,)), (28, (70.0,)))),
            _mix(records, anchor + 80.0, ((14, (30.0,)), (28, (42.0,)))),
        ]
        for index in range(10):
            cement = anchor + 140.0 + index * 40.0
            mixes.append(_mix(records, cement, ((7, (18.0 + index,)), (28, (36.0 + index,)))))
        split = assign_split(mixes)
        if split.group_of(mixes[0]).group_id != split.group_of(mixes[1]).group_id:
            continue
        if split.group_of(mixes[0]).role == "calibration":
            return mixes
    raise RuntimeError("no offset put the close pair in calibration")


def _mix(records, cement: float, breaks: tuple[tuple[int, tuple[float, ...]], ...]):
    ingredients = (cement, 0.0, 0.0, 180.0, 0.0, 1000.0, 700.0)
    return records.Mix(ingredients, breaks)


def _replace_breaks(mix, breaks):
    records = strength_records()
    return records.Mix(mix.ingredients, tuple(breaks))


def _later(mix):
    kept = [(age, values) for age, values in mix.strengths_by_age if age <= 7]
    return tuple([*kept, (28, (90.0,)), (90, (99.0,))])


def _role_map(split) -> dict[str, str]:
    return {group.group_id: group.role for group in split.groups}
