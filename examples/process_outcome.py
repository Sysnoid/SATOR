"""A named result shared by the tank replay and the coating-line pilot.

Both callers report one outcome, the unit it is in, the constraint margin
used to interpret it, and where the evidence came from.
"""

from __future__ import annotations


def named_outcome(
    name: str,
    value: float,
    unit: str,
    constraint_margin: float,
    constraint_margin_unit: str,
    evidence: str,
) -> dict[str, float | str]:
    return {
        "name": name,
        "value": float(value),
        "unit": unit,
        "constraint_margin": float(constraint_margin),
        "constraint_margin_unit": constraint_margin_unit,
        "evidence": evidence,
    }
