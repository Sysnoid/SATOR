"""Artificial campaigns for the cascaded-tanks schedule rule."""

from __future__ import annotations

from examples.process_cascaded_tanks.decide import sobol_schedules
from examples.process_cascaded_tanks.decision import decide, note_schedule, select_eligible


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


def test_a_gap_inside_the_tie_band_is_not_called_outside_it():
    report = decide([_row("fixed", 0.400, 2.8, 0.0), _row("sator", 0.405, 3.0, 0.0)])
    assert report["recommendation"] == "keep fixed"
    assert "outside" not in report["reason"]
    assert "inside the 0.01 V tie band" in report["reason"]
    assert "lower mean voltage" in report["reason"]


def test_an_infeasible_incumbent_is_not_given_an_effort_advantage():
    report = decide([_row("fixed", 0.400, 2.8, 1.0), _row("sator", 0.405, 3.0, 0.0)])
    assert report["recommendation"] == "change"
    assert "lower mean voltage" not in report["reason"]
    assert "ceiling" in report["reason"]
    assert "higher" in report["reason"]


def test_effort_breaks_only_a_tracking_tie():
    within_tie = decide([_row("fixed", 0.400, 2.8, 0.0), _row("sator", 0.405, 1.0, 0.0)])
    assert within_tie["recommendation"] == "change"
    assert "lower mean voltage" in within_tie["reason"]
    outside_tie = decide([_row("fixed", 0.400, 2.8, 0.0), _row("sator", 0.440, 1.0, 0.0)])
    assert outside_tie["recommendation"] == "keep fixed"
    assert outside_tie["energy_comparison"]["source"] == "sator"


def test_campaign_counts_feasible_challengers_and_reports_the_best_of_them():
    rows = [
        _row("fixed", 0.3, 2.0, 0.0),
        _row("seed", 0.9, 1.1, 0.0),
        _row("sator", 0.7, 1.5, 0.0),
        _row("sator", 0.2, 1.0, 1.0),
    ]
    report = decide(rows)
    assert report["recommendation"] == "keep fixed"
    assert report["n_feasible"] == 3
    assert report["n_feasible_new"] == 2
    assert report["best_new"]["source"] == "sator"
    assert report["best_new"]["tracking_rmse_V"] == 0.7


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
