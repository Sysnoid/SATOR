"""Decide whether a simulated pump schedule replaces the constant pump.

The rule is fixed before candidates are ranked. A schedule is eligible only
when its simulated peak is within the sensor ceiling. Among eligible
schedules, the lower tracking RMSE wins. Mean commanded voltage breaks that
comparison only when the tracking values differ by at most ``TRACKING_TIE_V``.
Mean voltage is an effort proxy, not a measured energy.

An energy comparison is reported beside the decision and does not change it.
It looks only at eligible schedules within ``ENERGY_TRACKING_TOLERANCE_V`` of
the best tracking RMSE and then prefers the lower mean voltage.
"""

from __future__ import annotations

FEASIBLE_VIOLATION_V = 1e-6
TRACKING_TIE_V = 0.01
ENERGY_TRACKING_TOLERANCE_V = 0.05
DUPLICATE_DECIMALS = 6

RECORDED_SURROGATE = (
    "The recorded campaign asked ParEGO to minimize tracking, mean voltage, and violation together. "
    "Those three outputs are a search surrogate. This rule ranks the simulated outcomes."
)
MATCHED_REQUEST = (
    "A new request from schedule.py minimizes tracking RMSE only. "
    "The sensor ceiling is applied to the simulated peak afterwards, and mean voltage is not a search objective."
)


def schedule_key(values: list[float]) -> tuple[float, ...]:
    """Identity used to count a repeated schedule as a duplicate call."""
    return tuple(round(float(value), DUPLICATE_DECIMALS) for value in values)


def note_schedule(occupied: set[tuple[float, ...]], values: list[float]) -> bool:
    """Record ``values`` unless that rounded schedule was already accepted."""
    key = schedule_key(values)
    if key in occupied:
        return False
    occupied.add(key)
    return True


def is_feasible(row: dict) -> bool:
    return float(row["violation_V"]) <= FEASIBLE_VIOLATION_V


def select_eligible(rows: list[dict]) -> dict | None:
    """Return the eligible row this rule would adopt, or ``None`` when none qualify."""
    eligible = [row for row in rows if is_feasible(row)]
    if not eligible:
        return None
    best_tracking = min(float(row["tracking_rmse_V"]) for row in eligible)
    band = [row for row in eligible if float(row["tracking_rmse_V"]) <= best_tracking + TRACKING_TIE_V]
    return min(band, key=lambda row: (float(row["effort_mean_V"]), float(row["tracking_rmse_V"]), str(row["source"])))


def decide(rows: list[dict]) -> dict:
    """Rank one campaign. ``rows`` must contain exactly one ``source == "fixed"`` incumbent."""
    incumbents = [row for row in rows if row["source"] == "fixed"]
    if len(incumbents) != 1:
        raise ValueError("a campaign needs exactly one fixed schedule")
    incumbent = incumbents[0]
    chosen = select_eligible(rows)
    challengers = [row for row in rows if row["source"] != "fixed"]
    best_new = select_eligible(challengers)
    energy = _energy_choice(rows)
    if chosen is None:
        recommendation = "no feasible schedule"
        changed = False
        reason = "Every evaluated schedule crosses the sensor ceiling, so the constant pump is not replaced."
    elif chosen["source"] == "fixed":
        recommendation = "keep fixed"
        changed = False
        reason = _keep_reason(incumbent, best_new, rows)
    else:
        recommendation = "change"
        changed = True
        reason = _change_reason(incumbent, chosen)
    return {
        "recommendation": recommendation,
        "changed": changed,
        "reason": reason,
        "chosen": None if chosen is None else _public(chosen),
        "incumbent": _public(incumbent),
        "best_new": None if best_new is None else _public(best_new),
        "energy_comparison": None if energy is None else _public(energy),
        "n_evaluated": len(rows),
        "n_feasible": sum(is_feasible(row) for row in rows),
        "n_feasible_new": sum(is_feasible(row) for row in challengers),
    }


def _keep_reason(incumbent: dict, best_new: dict | None, rows: list[dict]) -> str:
    if best_new is None:
        return "Keep the constant pump. No other evaluated schedule stays within the sensor ceiling."
    best_tracking = min(float(row["tracking_rmse_V"]) for row in rows if is_feasible(row))
    if float(incumbent["tracking_rmse_V"]) > best_tracking:
        return (
            "Keep the constant pump. Its tracking is inside the "
            f"{TRACKING_TIE_V:.2f} V tie band and its mean voltage is lower. "
            "Mean voltage is an effort proxy."
        )
    gap = float(best_new["tracking_rmse_V"]) - float(incumbent["tracking_rmse_V"])
    return (
        "Keep the constant pump. It has the lowest tracking RMSE among schedules inside the sensor ceiling. "
        f"The best other feasible schedule is {best_new['source']} and is {gap:.3f} V worse, "
        f"outside the {TRACKING_TIE_V:.2f} V tie band."
    )


def _change_reason(incumbent: dict, chosen: dict) -> str:
    gap = float(incumbent["tracking_rmse_V"]) - float(chosen["tracking_rmse_V"])
    if gap > TRACKING_TIE_V:
        return (
            f"Change the constant pump. The {chosen['source']} schedule tracks {gap:.3f} V better "
            "and stays within the sensor ceiling."
        )
    return (
        f"Change the constant pump. Tracking is within {TRACKING_TIE_V:.2f} V and the "
        f"{chosen['source']} schedule has a lower mean voltage. Mean voltage is an effort proxy."
    )


def _energy_choice(rows: list[dict]) -> dict | None:
    eligible = [row for row in rows if is_feasible(row)]
    if not eligible:
        return None
    best_tracking = min(float(row["tracking_rmse_V"]) for row in eligible)
    band = [row for row in eligible if float(row["tracking_rmse_V"]) <= best_tracking + ENERGY_TRACKING_TOLERANCE_V]
    return min(band, key=lambda row: (float(row["effort_mean_V"]), float(row["tracking_rmse_V"]), str(row["source"])))


def _public(row: dict) -> dict:
    return {
        "source": row["source"],
        "setpoints": [float(value) for value in row["setpoints"]] if "setpoints" in row else None,
        "tracking_rmse_V": float(row["tracking_rmse_V"]),
        "effort_mean_V": float(row["effort_mean_V"]),
        "violation_V": float(row["violation_V"]),
    }
