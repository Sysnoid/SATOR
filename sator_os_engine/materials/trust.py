"""Where a materials forecast is allowed to support a decision.

The target and the tolerance below were fixed as illustrative specification
bands before any decision in this module is counted. They are not adjusted
to the scores.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

STRENGTH_TARGET_MPA = 40.0
STRENGTH_TOLERANCE_MPA = 5.0
HEAT_TARGET_J_G = 250.0
HEAT_TOLERANCE_J_G = 20.0
DOSING_KG_M3 = 1.0
DOSING_SENSITIVITY_KG_M3 = 10.0
GIANT_CLUSTER_SHARE = 0.20
_INTERVAL_Z = 1.64


@dataclass(frozen=True)
class Decision:
    call: str
    wrong: bool


@dataclass(frozen=True)
class TrustSummary:
    endpoint: str
    target: float
    tolerance: float
    unit: str
    eligible: int
    total: int
    median_abs: float | None
    bias: float | None
    upper_tail: float | None
    coverage: float | None
    median_width: float | None
    above: int
    below: int
    unresolved: int
    decisive_wrong: int
    baseline_decisive_wrong: int
    largest_cluster: int
    giant_cluster: bool
    sensitivity_largest_cluster: int


def decide(value: float | None, half_width: float | None, target: float) -> Decision | None:
    """Above, below, or unresolved. A missing value makes no call."""
    if value is None or half_width is None:
        return None
    low = value - half_width
    high = value + half_width
    if low > target:
        return Decision("above", False)
    if high < target:
        return Decision("below", False)
    return Decision("unresolved", False)


def mark_wrong(decision: Decision | None, measured: float | None, target: float) -> Decision | None:
    if decision is None or measured is None or decision.call == "unresolved":
        return decision
    wrong = (decision.call == "above" and measured <= target) or (decision.call == "below" and measured >= target)
    return Decision(decision.call, wrong)


def half_width(uncertainty: float | None, tolerance: float) -> float:
    """Posterior interval when the method reports one, otherwise the frozen tolerance."""
    if uncertainty is None:
        return tolerance
    return _INTERVAL_Z * uncertainty


def ingredient_clusters(mixes: list, step: float) -> Counter:
    counts: Counter = Counter()
    for mix in mixes:
        counts[_rounded(mix.ingredients, step)] += 1
    return counts


def nearest_linf(query: tuple[float, ...], others: list[tuple[float, ...]]) -> float | None:
    if not others:
        return None
    return min(_linf(query, other) for other in others)


def _rounded(values: tuple[float, ...], step: float) -> tuple[float, ...]:
    return tuple(round(value / step) * step for value in values)


def _linf(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    return max(abs(a - b) for a, b in zip(left, right, strict=True))


def strength_similarity(mixes: list) -> dict[str, int | bool]:
    """Cluster by rounded dose. A giant cluster is reported, then the 10 kg/m3 check."""
    fine = ingredient_clusters(mixes, DOSING_KG_M3)
    coarse = ingredient_clusters(mixes, DOSING_SENSITIVITY_KG_M3)
    total = len(mixes)
    largest = max(fine.values(), default=0)
    return {
        "mixes": total,
        "clusters": len(fine),
        "largest_cluster": largest,
        "giant_cluster": total > 0 and largest / total > GIANT_CLUSTER_SHARE,
        "sensitivity_clusters": len(coarse),
        "sensitivity_largest_cluster": max(coarse.values(), default=0),
    }


def count_near_training(mixes: list, fold_count: int = 8, limit: float = DOSING_KG_M3) -> dict[str, int]:
    """How many day-28 mixes have another fold-training recipe within `limit` on every ingredient."""
    scored = [mix for mix in mixes if mix.mean_at(28) is not None]
    ordered = sorted(scored, key=lambda mix: mix.ingredients)
    near = 0
    no_early = 0
    near_no_early = 0
    for offset in range(fold_count):
        fold = ordered[offset::fold_count]
        hidden = {id(mix) for mix in fold}
        train = [mix.ingredients for mix in ordered if id(mix) not in hidden]
        for mix in fold:
            distance = nearest_linf(mix.ingredients, train)
            early = any(age <= 7 for age in mix.ages())
            if not early:
                no_early += 1
            if distance is not None and distance <= limit:
                near += 1
                if not early:
                    near_no_early += 1
    return {"scored": len(scored), "near": near, "no_early": no_early, "near_no_early": near_no_early}


def score_day7_decisions(mixes: list) -> TrustSummary:
    """Replay the day-7 forecast and count decisions against the frozen 40 MPa target.

    The GP is the chosen rule. The age-curve-or-ratio fallback is the simple baseline:
    the ratio when a day-7 break exists, otherwise the age curve, otherwise no call.
    """
    from sator_os_engine.materials.loaders import strength_predict

    predict = strength_predict()
    shapes = predict.shape_without(mixes)
    ratios = predict.ratio_without(mixes)
    gp_results = predict.gp_folds(mixes)
    errors = []
    widths = []
    covered = []
    calls = []
    baseline_calls = []
    scored = [mix for mix in mixes if mix.mean_at(predict.TARGET_AGE) is not None]
    for holdout in scored:
        train = [mix for mix in mixes if mix is not holdout]
        result = predict.forecast_holdout(
            train,
            holdout,
            shapes[id(holdout)],
            ratios[id(holdout)],
            gp_results[id(holdout)],
        )
        by_name = {method.name: method for method in result.methods}
        chosen = by_name["gp"]
        if chosen.error_mpa is not None and chosen.strength_mpa is not None:
            errors.append(chosen.error_mpa)
            width = half_width(_sd(chosen.note), STRENGTH_TOLERANCE_MPA)
            widths.append(2.0 * width)
            low = chosen.strength_mpa - width
            high = chosen.strength_mpa + width
            covered.append(low <= result.measured_mpa <= high)
            call = mark_wrong(
                decide(chosen.strength_mpa, width, STRENGTH_TARGET_MPA),
                result.measured_mpa,
                STRENGTH_TARGET_MPA,
            )
            if call is not None:
                calls.append(call)
        baseline = by_name["ratio"] if by_name["ratio"].strength_mpa is not None else by_name["age_curve"]
        base_call = mark_wrong(
            decide(baseline.strength_mpa, STRENGTH_TOLERANCE_MPA, STRENGTH_TARGET_MPA),
            result.measured_mpa,
            STRENGTH_TARGET_MPA,
        )
        if base_call is not None:
            baseline_calls.append(base_call)
    fine = ingredient_clusters(scored, DOSING_KG_M3)
    coarse = ingredient_clusters(scored, DOSING_SENSITIVITY_KG_M3)
    return summarise(
        "28-day strength from a day-7 forecast",
        STRENGTH_TARGET_MPA,
        STRENGTH_TOLERANCE_MPA,
        "MPa",
        errors,
        widths,
        covered,
        calls,
        baseline_calls,
        len(scored),
        list(fine.values()),
        list(coarse.values()),
    )


def cement_family_errors(pastes: list, family: str) -> dict[str, float | int | str | None]:
    """Hold out one cement family and score the GP trained on the others."""
    from sator_os_engine.materials.loaders import hydration_predict

    predict = hydration_predict()
    train = [paste for paste in pastes if paste.family != family]
    held = [paste for paste in pastes if paste.family == family]
    library = predict.fit_library(train)
    errors = []
    for paste in held:
        result = predict.predict_holdout(train, paste, library)
        method = next(item for item in result.methods if item.name == "gp")
        if method.heat_error_j_g is not None:
            errors.append(method.heat_error_j_g)
    absolute = [abs(value) for value in errors]
    return {
        "family": family,
        "eligible": len(errors),
        "total": len(held),
        "median_abs": _median(absolute),
        "bias": _median(errors),
    }


def _sd(note: str) -> float | None:
    import re

    match = re.search(r"sd ([0-9]+(?:\.[0-9]+)?)", note)
    if match is None:
        return None
    return float(match.group(1))


def summarise(
    endpoint: str,
    target: float,
    tolerance: float,
    unit: str,
    errors: list[float],
    widths: list[float],
    covered: list[bool],
    calls: list[Decision],
    baseline_calls: list[Decision],
    total: int,
    cluster_sizes: list[int],
    sensitivity_sizes: list[int],
) -> TrustSummary:
    largest = max(cluster_sizes, default=0)
    share = 0.0 if total == 0 else largest / total
    return TrustSummary(
        endpoint,
        target,
        tolerance,
        unit,
        len(errors),
        total,
        _median([abs(value) for value in errors]),
        _median(errors),
        _upper_tail([abs(value) for value in errors]),
        None if not covered else sum(covered) / len(covered),
        _median(widths),
        sum(item.call == "above" for item in calls),
        sum(item.call == "below" for item in calls),
        sum(item.call == "unresolved" for item in calls),
        sum(item.wrong for item in calls if item.call != "unresolved"),
        sum(item.wrong for item in baseline_calls if item.call != "unresolved"),
        largest,
        share > GIANT_CLUSTER_SHARE,
        max(sensitivity_sizes, default=0),
    )


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def _upper_tail(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(0.9 * (len(ordered) - 1))))
    return ordered[index]
