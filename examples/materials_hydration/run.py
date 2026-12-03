"""Predict seven-day heat and the main peak from calorimetry available at eight hours.

One command, from the repository root:

    python examples/materials_hydration/run.py

The measured zip shipped beside this script is the calorimetry archive in
https://zenodo.org/records/15212785
The affinity and exponential fit archives in that record are not used.
To download the measured zip again:

    python examples/materials_hydration/run.py --fetch
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from curves import DATASET_DOI, DATASET_PAGE, PAPER_DOI, Paste, fetch_archive, load_pastes, primary_id  # noqa: E402
from predict import (  # noqa: E402
    HORIZON_H,
    WINDOW_H,
    HoldoutResult,
    assert_coverage,
    fit_library,
    main_peak,
    predict_holdout,
)

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "data" / "isothermal-calorimetry-cements.zip"
OUTPUTS = HERE / "outputs"
# Review on 2026-12-03. Those features interpolated across the sample after 8 h.
PREVIOUS_GP_HEAT_MAE = 14.2
PREVIOUS_GP_PEAK_MAE = 0.97
PREVIOUS_PEAKS_SCORED = 64


def main() -> None:
    args = _arguments()
    if args.fetch or not ARCHIVE.exists():
        print(f"fetching {DATASET_PAGE}")
        fetch_archive(ARCHIVE)
    pastes, digest = load_pastes(ARCHIVE)
    assert_coverage(pastes)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    chosen = primary_id(pastes)
    _print_source(pastes, digest, chosen)
    library = fit_library(pastes)
    by_id = {paste.cement_id: paste for paste in pastes}
    primary_train = [paste for paste in pastes if paste.cement_id != chosen]
    primary = predict_holdout(primary_train, by_id[chosen], library)
    _print_primary(primary)
    plot_path = OUTPUTS / f"cement_{chosen}_heat_and_peak.png"
    _plot(primary, plot_path)
    rotated = []
    for holdout in pastes:
        train = [paste for paste in pastes if paste.cement_id != holdout.cement_id]
        rotated.append(predict_holdout(train, holdout, library))
    table_path = OUTPUTS / "hydration_errors.csv"
    _write_table(rotated, table_path)
    _print_table(rotated, chosen)
    _print_summary(rotated)
    print(f"\nplot: {plot_path}")
    print(f"table: {table_path}")


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict cement heat at 168 h from the first 8 h.")
    parser.add_argument("--fetch", action="store_true", help="download the measured calorimetry zip before loading")
    return parser.parse_args()


def _print_source(pastes: list[Paste], digest: str, chosen: str) -> None:
    print(f"source: {DATASET_PAGE}")
    print(f"doi: {DATASET_DOI}  paper: {PAPER_DOI}  licence CC BY 4.0")
    print(f"sha256: {digest}")
    print(f"pastes: {len(pastes)} measured records at 20 C. Fit archives are not loaded.")
    counts: dict[str, int] = {}
    for paste in pastes:
        counts[paste.family] = counts.get(paste.family, 0) + 1
    print("families: " + ", ".join(f"{name} {count}" for name, count in sorted(counts.items())))
    peaks = [main_peak(paste) for paste in pastes if paste.cement_id != chosen]
    observed = [peak for peak in peaks if peak is not None]
    print(
        f"forecast origin: {WINDOW_H:g} h, last sample at or before that time. "
        f"Scored horizon: heat at {HORIZON_H:g} h. "
        f"Development main peaks inside the record: {len(observed)} of {len(peaks)}, "
        f"earliest {min(observed):.1f} h."
    )
    print(
        "median shape pools every training paste. "
        "Support compares boundary heat inside the cement family."
    )
    print(f"primary holdout: CEM I id {chosen}, the lower central CEM I identity. Hidden as a whole paste.")


def _print_primary(result: HoldoutResult) -> None:
    paste = result.paste
    peak = "before the record" if result.measured_peak_h is None else f"{result.measured_peak_h:.1f} h"
    gap_min = (WINDOW_H - result.decision_age_h) * 60.0
    print(
        f"\n{paste.cement_id} {paste.family}  {paste.name}  support {result.support}  "
        f"w/b {paste.water_binder:g}  Blaine {paste.blaine_m2_kg:.0f} m2/kg"
    )
    print(f"decision sample: {result.decision_age_h:.3f} h, {gap_min:.1f} min before {WINDOW_H:g} h")
    measured = "n/a" if result.measured_heat_j_g is None else f"{result.measured_heat_j_g:.0f} J/g"
    print(f"measured heat at {HORIZON_H:g} h: {measured}    main peak: {peak}")
    for method in result.methods:
        heat = "n/a" if method.heat_j_g is None else f"{method.heat_j_g:.0f} J/g ({method.heat_error_j_g:+.0f})"
        if method.peak_h is None:
            late = "n/a"
        elif method.peak_late_h is None:
            late = f"{method.peak_h:.1f} h"
        else:
            late = f"{method.peak_h:.1f} h ({method.peak_late_h:+.1f})"
        print(f"  {method.name:12} heat {heat:22} peak {late:18} {method.note}")


def _plot(result: HoldoutResult, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paste = result.paste
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.6))
    colors = {"median": "#1f77b4", "exponential": "#ff7f0e", "gp": "#2ca02c"}
    heat_axis, flow_axis = axes
    heat_axis.plot(paste.time_h, paste.heat_j_g, color="black", lw=1.3, label="measured")
    flow_axis.plot(paste.time_h, paste.flow_w_g * 1000.0, color="black", lw=1.1, label="measured")
    for method in result.methods:
        color = colors[method.name]
        label = method.name
        if method.heat_curve is not None and method.time_h is not None and method.flow_w_g is not None:
            heat_axis.plot(method.time_h, method.heat_curve, color=color, lw=1.4, label=label)
            flow_axis.plot(method.time_h, method.flow_w_g * 1000.0, color=color, lw=1.3, label=label)
        elif method.heat_j_g is not None:
            heat_axis.scatter([HORIZON_H], [method.heat_j_g], color=color, zorder=3, label=label)
        if method.peak_h is not None:
            flow_axis.axvline(method.peak_h, color=color, lw=0.8, ls="--")
    for axis in axes:
        axis.axvline(WINDOW_H, color="0.4", lw=0.7, ls=":")
        axis.axvline(result.decision_age_h, color="0.2", lw=0.8, ls="--")
    view = paste.through(WINDOW_H)
    heat_axis.scatter(
        [result.decision_age_h],
        [view.heat_j_g[-1]],
        color="black",
        s=18,
        zorder=4,
        label="decision sample",
    )
    heat_axis.set_xlim(0.0, HORIZON_H)
    flow_axis.set_xlim(0.0, 36.0)
    heat_axis.set_xlabel("Time (h)")
    flow_axis.set_xlabel("Time (h)")
    heat_axis.set_ylabel("Released heat (J/g)")
    flow_axis.set_ylabel("Heat flow (mW/g)")
    heat_axis.set_title(f"{paste.cement_id} heat")
    flow_axis.set_title(f"{paste.cement_id} main peak")
    heat_axis.legend(fontsize=7)
    flow_axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _write_table(results: list[HoldoutResult], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "cement_id",
                "family",
                "support",
                "blaine_m2_kg",
                "water_binder",
                "decision_age_h",
                "measured_heat_168h_J_g",
                "measured_peak_h",
                "method",
                "predicted_heat_J_g",
                "heat_error_J_g",
                "predicted_peak_h",
                "peak_late_h",
                "note",
            ]
        )
        for result in results:
            paste = result.paste
            for method in result.methods:
                writer.writerow(
                    [
                        paste.cement_id,
                        paste.family,
                        result.support,
                        f"{paste.blaine_m2_kg:.0f}",
                        f"{paste.water_binder:.2f}",
                        f"{result.decision_age_h:.4f}",
                        "" if result.measured_heat_j_g is None else f"{result.measured_heat_j_g:.2f}",
                        "" if result.measured_peak_h is None else f"{result.measured_peak_h:.4f}",
                        method.name,
                        "" if method.heat_j_g is None else f"{method.heat_j_g:.2f}",
                        "" if method.heat_error_j_g is None else f"{method.heat_error_j_g:.2f}",
                        "" if method.peak_h is None else f"{method.peak_h:.4f}",
                        "" if method.peak_late_h is None else f"{method.peak_late_h:.4f}",
                        method.note,
                    ]
                )


def _print_table(results: list[HoldoutResult], chosen: str) -> None:
    print(
        "\nid    family             support         heat meas   median     exp        gp"
        "       peak   med    exp    gp"
    )
    ordered = sorted(
        results,
        key=lambda result: (result.paste.cement_id != chosen, result.paste.family, result.paste.cement_id),
    )
    for result in ordered:
        paste = result.paste
        by_name = {method.name: method for method in result.methods}
        peak = "n/a" if result.measured_peak_h is None else f"{result.measured_peak_h:.1f}"
        measured = float("nan") if result.measured_heat_j_g is None else result.measured_heat_j_g
        print(
            f"{paste.cement_id:<5} {paste.family:<18} {result.support:<15} "
            f"{measured:7.0f}    {_signed(by_name['median'].heat_error_j_g):>7}  "
            f"{_signed(by_name['exponential'].heat_error_j_g):>7}  {_signed(by_name['gp'].heat_error_j_g):>7}   "
            f"{peak:>5}  {_signed(by_name['median'].peak_late_h):>6} {_signed(by_name['exponential'].peak_late_h):>6} "
            f"{_signed(by_name['gp'].peak_late_h):>6}"
        )
    print("heat and peak cells are signed errors. Positive heat is too much heat at 168 h. Positive peak is late.")


def _print_summary(results: list[HoldoutResult]) -> None:
    gaps_min = [(WINDOW_H - result.decision_age_h) * 60.0 for result in results]
    exact = sum(abs(result.decision_age_h - WINDOW_H) <= 1e-9 for result in results)
    print(
        f"\ndecision sample: last observation at or before {WINDOW_H:g} h. "
        f"Gap median {_median(gaps_min):.1f} min, max {max(gaps_min):.1f} min. "
        f"Exact {WINDOW_H:g} h samples: {exact} of {len(results)}."
    )
    print("median shape: every other paste. Support label: boundary heat within the cement family.")
    print(
        f"previous review, interpolated across the next sample: "
        f"GP median abs {PREVIOUS_GP_HEAT_MAE:.1f} J/g and {PREVIOUS_GP_PEAK_MAE:.2f} h, "
        f"{PREVIOUS_PEAKS_SCORED} peaks."
    )
    print("this replay, sample at or before the origin, median absolute error")
    missed = sum(result.measured_peak_h is None for result in results)
    scored_heat = sum(result.measured_heat_j_g is not None for result in results)
    for name in ("median", "exponential", "gp"):
        heat = [
            abs(method.heat_error_j_g)
            for result in results
            for method in result.methods
            if method.name == name and method.heat_error_j_g is not None
        ]
        peak = [
            abs(method.peak_late_h)
            for result in results
            for method in result.methods
            if method.name == name and method.peak_late_h is not None
        ]
        print(
            f"  {name:12} heat {_median(heat):5.1f} J/g ({len(heat)} of {scored_heat})"
            f"    peak {_median(peak):4.2f} h ({len(peak)} scored, {missed} before the record)"
        )


def _signed(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.1f}"


def _median(values: list[float]) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


if __name__ == "__main__":
    main()
