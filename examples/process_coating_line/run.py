"""Answer whether a faster coating web still meets the dry-loading band.

From the repository root::

    python -m examples.process_coating_line.run

The command downloads the Warwick archive when the local checksum does not
match, writes the audit, validation table, confirmation sheet, and JSON
decision under ``artifacts/``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from examples.process_coating_line.data import load_study
from examples.process_coating_line.study import decide, prepare

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


def main() -> None:
    study = load_study()
    prepared = prepare(study["development"])
    result = decide(prepared, study["development"], study["validation"], study["factor_limits"])
    result["source"] = study["source"]
    result["audit"] = study["audit"]
    result["study_id"] = "wmg-comma-coater-mmc1"
    result["model_id"] = prepared["model"]["name"]
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    _write_audit(study)
    _write_validation(result)
    _write_sheet(result)
    (ARTIFACTS / "decision.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(_text(result))


def answer(payload: dict) -> str:
    """Read the JSON a caller would use for the three operating questions."""
    question = payload["question"]
    faster = question["how_much_faster_m_min"]
    speed = "no faster qualified setting" if faster is None else f"{faster:.1f} m/min faster"
    return (
        f"{speed}. Binding constraint: {question['binding_constraint']}. "
        f"Observation that would change the answer: {question['observation_that_would_change_this_answer']}"
    )


def _write_audit(study: dict) -> None:
    lines = [
        "Warwick comma coater — column audit",
        study["source"]["foil_basis"],
        f"Archive {study['source']['url']}",
        f"SHA-256 {study['source']['sha256']}",
        "",
        "Development runs: " + ", ".join(run["experiment_id"] for run in study["development"]),
        "Validation runs: " + ", ".join(run["experiment_id"] for run in study["validation"]),
        "Display wet readings, excluded from the inlet fit: "
        + ", ".join(run["experiment_id"] for run in study["development"] if run["wet_loading_role"] == "display"),
        "",
    ]
    for row in study["audit"]:
        lines.append(f"{row['column']}: {row['when_known']} ({row['unit']})")
    (ARTIFACTS / "audit.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_validation(result: dict) -> None:
    path = ARTIFACTS / "validation.csv"
    fields = [
        "experiment_id",
        "batch",
        "new_batch",
        "actual_dry_g_m2",
        "predicted_dry_g_m2",
        "in_progress_dry_g_m2",
        "signed_error_g_m2",
        "absolute_error_g_m2",
        "baseline_dry_g_m2",
        "actual_inside_band",
        "predicted_inside_band",
        "reverses_pass_fail",
        "defects",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result["validation"])


def _write_sheet(result: dict) -> None:
    lines = ["Proposed confirmation runs", result["confirmation"]["confounding"], ""]
    for run in result["confirmation"]["runs"]:
        lines.append(run["purpose"])
        lines.append(
            f"  gap {run['comma_bar_gap_um']:.0f} um, speed {run['web_speed_m_min']:.1f} m/min, "
            f"oven {run['oven_temperature_C']:.0f} C, air {run['air_speed_m_s']:.0f} m/s, "
            f"ratio {run['coating_ratio_percent']:.0f} %"
        )
        lines.append(f"  {run['batch_assumption']}")
        lines.append(f"  {run['measure']}")
        lines.append(f"  {run['result_that_would_change_the_recommendation']}")
        lines.append("")
    (ARTIFACTS / "confirmation.txt").write_text("\n".join(lines), encoding="utf-8")


def _text(result: dict) -> str:
    lines = [
        "COATING LINE PILOT — measured runs",
        result["specification"],
        f"Frozen model: {result['model']}. Leave-one-out margin {result['margin_g_m2']:.1f} g/m2.",
        f"Illustrative band {result['band_g_m2'][0]:.1f} to {result['band_g_m2'][1]:.1f} g/m2.",
        f"Incumbent {result['incumbent_id']} at {result['incumbent_speed_m_min']:.1f} m/min.",
        result["reason"],
        answer(result),
        "",
        "Validation runs scored after fixing the model and acceptance band.",
        f"{'run':22s} {'actual':8s} {'predicted':10s} {'signed':8s} {'abs':8s} {'pass':6s} {'baseline':8s}",
    ]
    for row in result["validation"]:
        passed = "yes" if row["actual_inside_band"] else "no"
        lines.append(
            f"{row['experiment_id']:22s} {row['actual_dry_g_m2']:8.1f} {row['predicted_dry_g_m2']:10.1f} "
            f"{row['signed_error_g_m2']:8.1f} {row['absolute_error_g_m2']:8.1f} {passed:6s} "
            f"{row['baseline_dry_g_m2']:8.1f}"
        )
    lines.extend(
        [
            "",
            f"Display wet readings excluded from the inlet fit: {result['n_display_wet_excluded']}.",
            f"Validation rows scored: {result['n_validation_scored']}. "
            f"Point predictions on the other side of the band from the measurement: {result['n_reversals']}.",
            "Defects are listed in artifacts/decision.json beside each candidate. "
            "Dry loading does not establish yield, drying completeness, or energy.",
            "JSON: artifacts/decision.json",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
