"""Artificial campaigns for the cascaded-tanks schedule rule."""

from __future__ import annotations

from examples.process_cascaded_tanks.decide import sobol_schedules
from examples.process_cascaded_tanks.decision import decide, note_schedule, select_eligible

# Outcomes from the saved three-objective campaign, rounded to 10 decimals.
# The constant pump has the lowest feasible tracking RMSE.
RECORDED = [
    ("fixed", 0.6561365804, 2.8, 0.0),
    ("seed", 6.9835376008, 0.4093682606, 0.0),
    ("seed", 3.8679134544, 6.4712100997, 2.0),
    ("seed", 3.1385890301, 2.3158712136, 2.0),
    ("seed", 4.0830030200, 2.3435983841, 2.0),
    ("seed", 3.0587723894, 4.1231483764, 2.0),
    ("seed", 3.1044575020, 3.2344281761, 2.0),
    ("seed", 3.6516152219, 4.2716019902, 2.0),
    ("sator", 2.7366421645, 2.9665713226, 2.0),
    ("sator", 5.7568582969, 1.6213662175, 2.0),
    ("sator", 2.6801607482, 3.2584927212, 2.0),
    ("sator", 5.8330821005, 1.0064096666, 0.0),
    ("sator", 3.1245369396, 3.6535279099, 2.0),
    ("sator", 4.1342538876, 2.4210982727, 2.0),
    ("sator", 2.3473323657, 3.4677796302, 2.0),
    ("sator", 6.1015659671, 1.1702477350, 0.0),
    ("sator", 2.5965492290, 3.1932886572, 2.0),
    ("sator", 6.2080242965, 0.8069988276, 0.0),
    ("sator", 2.2956381298, 3.8069734418, 2.0),
    ("sator", 5.9259769917, 0.9537603235, 0.0),
]


def _row(source: str, tracking: float, effort: float, violation: float) -> dict:
    return {
        "source": source,
        "setpoints": [tracking, effort, violation, 0.0],
        "tracking_rmse_V": tracking,
        "effort_mean_V": effort,
        "violation_V": violation,
    }


def test_fixed_schedule_wins_on_tracking():
    report = decide([_row("fixed", 0.4, 2.8, 0.0), _row("sator", 1.5, 1.0, 0.0), _row("seed", 0.2, 1.0, 2.0)])
    assert report["recommendation"] == "keep fixed"
    assert report["changed"] is False
    assert report["chosen"]["source"] == "fixed"
    assert report["best_new"]["source"] == "sator"


def test_new_schedule_wins_when_it_tracks_better_inside_the_ceiling():
    report = decide([_row("fixed", 1.0, 2.8, 0.0), _row("sator", 0.2, 1.2, 0.0)])
    assert report["recommendation"] == "change"
    assert report["chosen"]["source"] == "sator"
    assert "Change the constant pump" in report["reason"]


def test_no_feasible_new_proposal_keeps_the_incumbent():
    report = decide([_row("fixed", 0.5, 2.8, 0.0), _row("sator", 0.1, 1.0, 2.0), _row("seed", 0.1, 0.4, 1.0)])
    assert report["recommendation"] == "keep fixed"
    assert report["best_new"] is None
    assert report["n_feasible_new"] == 0
    assert "No other evaluated schedule" in report["reason"]


def test_every_violation_is_reported_and_does_not_name_a_winner():
    report = decide([_row("fixed", 0.2, 2.8, 0.4), _row("sator", 0.1, 1.0, 0.2)])
    assert report["recommendation"] == "no feasible schedule"
    assert report["chosen"] is None
    assert report["changed"] is False


def test_nominal_winner_switches_when_the_incumbent_crosses_the_limit():
    fixed = _row("fixed", 0.4, 2.8, 0.0)
    other = _row("proposed", 1.2, 1.0, 0.0)
    nominal = select_eligible([fixed, other])
    disturbed = select_eligible([{**fixed, "violation_V": 1.5}, other])
    assert nominal is not None and nominal["source"] == "fixed"
    assert disturbed is not None and disturbed["source"] == "proposed"
    assert disturbed["source"] != nominal["source"]


def test_effort_breaks_only_a_tracking_tie():
    within_tie = decide([_row("fixed", 0.400, 2.8, 0.0), _row("sator", 0.405, 1.0, 0.0)])
    assert within_tie["recommendation"] == "change"
    assert "lower mean voltage" in within_tie["reason"]
    outside_tie = decide([_row("fixed", 0.400, 2.8, 0.0), _row("sator", 0.440, 1.0, 0.0)])
    assert outside_tie["recommendation"] == "keep fixed"
    assert outside_tie["energy_comparison"]["source"] == "sator"


def test_recorded_campaign_keeps_the_constant_pump():
    report = decide([_row(source, tracking, effort, violation) for source, tracking, effort, violation in RECORDED])
    assert report["recommendation"] == "keep fixed"
    assert report["n_feasible"] == 6
    assert report["n_feasible_new"] == 5
    assert report["best_new"]["source"] == "sator"
    assert report["best_new"]["tracking_rmse_V"] == 5.8330821005


def test_a_rounded_repeat_is_a_duplicate_call():
    occupied: set[tuple[float, ...]] = set()
    assert note_schedule(occupied, [1.0, 2.0, 3.0, 4.0]) is True
    assert note_schedule(occupied, [1.0, 2.0, 3.0, 4.0000004]) is False
    assert len(occupied) == 1


def test_sobol_continuation_skips_schedules_already_accepted():
    first, duplicates = sobol_schedules((0.4, 6.5), 11, set(), 4)
    assert len(first) == 4
    assert duplicates == 0
    occupied = set()
    for values in first:
        assert note_schedule(occupied, values) is True
    second, skipped = sobol_schedules((0.4, 6.5), 11, occupied, 4)
    assert len(second) == 4
    assert skipped >= 4
    assert set(map(tuple, second)).isdisjoint(set(map(tuple, first)))
