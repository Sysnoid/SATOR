"""Predict the flow curve of an unseen xanthan preparation.

One command, from the repository root:

    python examples/materials_viscosity/run.py

The rheology archive shipped beside this script is version 4 of
https://data.mendeley.com/datasets/ntgfb38k69/4
To download it again:

    python examples/materials_viscosity/run.py --fetch

A local copy can be passed explicitly:

    python examples/materials_viscosity/run.py --archive path\\to\\Rheological_data.zip
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from curves import (  # noqa: E402
    DATASET_DOI,
    DATASET_PAGE,
    EXCLUDED_FOLDERS,
    Archive,
    FlowCurve,
    fetch_archive,
    load_archive,
)
from predict import (  # noqa: E402
    PRIMARY,
    SHEAR_RATES,
    VISCOSITY_UNIT,
    WINDOW,
    HoldoutResult,
    predict_holdout,
    protocol_label,
)

HERE = Path(__file__).resolve().parent
DEFAULT_ARCHIVE = HERE / "data" / "Rheological_data.zip"
OUTPUTS = HERE / "outputs"


def main() -> None:
    args = _arguments()
    path = args.archive
    if args.fetch or not path.exists():
        print(f"fetching {DATASET_PAGE}")
        fetch_archive(path)
    archive = load_archive(path)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    _write_long_form(archive)
    _print_source(archive)
    _require_window([curve for curve in archive.curves if curve.folder != PRIMARY])
    results = [
        predict_holdout([curve for curve in archive.curves if curve.folder != holdout.folder], holdout)
        for holdout in archive.curves
    ]
    primary = next(result for result in results if result.curve.folder == PRIMARY)
    _print_primary(primary)
    plot_path = OUTPUTS / "XG_NaCl_0.5_measured_vs_predicted.png"
    _plot(primary, plot_path)
    table_path = OUTPUTS / "viscosity_errors.csv"
    _write_table(results, table_path)
    _print_table(results)
    _print_summary(results)
    print(f"\nplot: {plot_path}")
    print(f"table: {table_path}")


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare xanthan viscosity predictions for eleven preparations.")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--fetch", action="store_true", help="download the rheology zip before loading")
    return parser.parse_args()


def _print_source(archive: Archive) -> None:
    print(f"source: {DATASET_PAGE}")
    print(f"doi: {DATASET_DOI}  licence CC BY 4.0")
    print(f"file: {archive.path}")
    print(f"sha256: {archive.sha256}")
    print(
        "protocol: Physica MCR301, parallel plate, 21 °C, controlled shear rate "
        "from 0.01 to 1000 1/s. Xanthan is 1 g/L. NaCl and the order of addition change."
    )
    present = ", ".join(archive.excluded_present) or "none"
    print(f"preparations: {len(archive.curves)}. Excluded folders present: {present}.")
    print(f"excluded by the data paper's eleven: {', '.join(EXCLUDED_FOLDERS)}.")
    print(
        f"frozen shear rates: {SHEAR_RATES[0]:g} and {SHEAR_RATES[1]:g} 1/s. "
        f"Power-law window: {WINDOW[0]:g} to {WINDOW[1]:g} 1/s."
    )
    print("primary holdout: xanthan then NaCl at 0.5 M (XG_NaCl_0.5), the middle of that series.")
    print("blending: ln(viscosity) linear in salt, within one addition order.")
    print("gp: SATOR exact GP (build_models) on the two viscosities, salt only, within one addition order.")


def _require_window(curves: list[FlowCurve]) -> None:
    short = []
    for curve in curves:
        low = min(curve.shear_rate)
        high = max(curve.shear_rate)
        if low > WINDOW[0] or high < WINDOW[1]:
            short.append(curve.folder)
    if short:
        raise RuntimeError(
            f"Development curves do not cover {WINDOW[0]:g}–{WINDOW[1]:g} 1/s: {', '.join(short)}. "
            "Do not move the frozen shear rates using the holdout."
        )


def _print_primary(result: HoldoutResult) -> None:
    curve = result.curve
    print(
        f"\n{protocol_label(curve.protocol)}, {curve.salt_mol_l:g} M  "
        f"folder {curve.folder}  support {result.support}"
    )
    for method in result.methods:
        cells = []
        for reading in method.readings:
            if reading.relative is None:
                cells.append(f"{reading.shear_rate:g}/s unmeasured")
            else:
                cells.append(
                    f"{reading.shear_rate:g}/s {reading.predicted:.4f} vs {reading.measured:.4f} "
                    f"({_percent(reading.relative)})"
                )
        rms = "n/a" if method.curve_relative_rms is None else f"{100 * method.curve_relative_rms:.1f}%"
        print(f"  {method.name:15} {'; '.join(cells)}; curve rms {rms}")
        if method.note and method.name != "interpolation":
            print(f"  {'':15} {method.note}")
    if result.power_spread is not None:
        print(
            f"  power-law restarts within 1% of best loss differ by "
            f"{result.power_spread:.4f} {VISCOSITY_UNIT} at 1/s"
        )


def _plot(result: HoldoutResult, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curve = result.curve
    figure, axis = plt.subplots(figsize=(8.2, 5.2))
    axis.loglog(curve.shear_rate, curve.viscosity, color="black", lw=1.4, label="measured")
    colors = {"interpolation": "#1f77b4", "power_law": "#ff7f0e", "gp": "#2ca02c"}
    markers = {"interpolation": "s", "power_law": "D", "gp": "^"}
    legend = {"interpolation": "interpolation", "power_law": "power law", "gp": "GP"}
    shown: set[str] = set()
    for method in result.methods:
        label = legend[method.name]
        if method.curve_shear is not None and method.curve_viscosity is not None:
            axis.loglog(method.curve_shear, method.curve_viscosity, color=colors[method.name], lw=1.8, label=label)
            shown.add(method.name)
        for reading in method.readings:
            if reading.predicted is None:
                continue
            point_label = None if method.name in shown else label
            shown.add(method.name)
            axis.scatter(
                [reading.shear_rate],
                [reading.predicted],
                marker=markers[method.name],
                color=colors[method.name],
                s=42,
                zorder=5,
                label=point_label,
            )
    for rate in SHEAR_RATES:
        axis.axvline(rate, color="0.75", lw=0.8, zorder=0)
    axis.set_xlabel("Shear rate (1/s)")
    axis.set_ylabel(f"Viscosity ({VISCOSITY_UNIT})")
    axis.set_title("Xanthan then NaCl, 0.5 M  ·  measured curve revealed after the fit")
    axis.legend(loc="lower left", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _write_long_form(archive: Archive) -> None:
    path = OUTPUTS / "flow_curves_long.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "archive_path",
                "folder",
                "protocol",
                "salt_mol_l",
                "shear_rate_1_per_s",
                "shear_stress_Pa",
                "viscosity_Pa_s",
            ]
        )
        for curve in archive.curves:
            rows = zip(curve.shear_rate, curve.shear_stress, curve.viscosity, strict=True)
            for shear_rate, stress, viscosity in rows:
                writer.writerow(
                    [
                        curve.archive_path,
                        curve.folder,
                        curve.protocol,
                        curve.salt_mol_l,
                        shear_rate,
                        stress,
                        viscosity,
                    ]
                )


def _write_table(results: list[HoldoutResult], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "folder",
                "protocol",
                "salt_mol_l",
                "support",
                "method",
                "shear_rate_1_per_s",
                "measured_Pa_s",
                "predicted_Pa_s",
                "relative_error",
                "curve_relative_rms",
            ]
        )
        for result in results:
            curve = result.curve
            for method in result.methods:
                for reading in method.readings:
                    writer.writerow(
                        [
                            curve.folder,
                            curve.protocol,
                            curve.salt_mol_l,
                            result.support,
                            method.name,
                            reading.shear_rate,
                            f"{reading.measured:.6f}",
                            "" if reading.predicted is None else f"{reading.predicted:.6f}",
                            "" if reading.relative is None else f"{reading.relative:.6f}",
                            "" if method.curve_relative_rms is None else f"{method.curve_relative_rms:.6f}",
                        ]
                    )


def _print_table(results: list[HoldoutResult]) -> None:
    print("\npreparation                 support         1/s interp  power      gp         10/s interp  power      gp")
    for result in results:
        methods = {method.name: method for method in result.methods}
        curve = result.curve
        label = f"{protocol_label(curve.protocol)} {curve.salt_mol_l:g} M"
        rate_1 = (
            f"{_cell(methods['interpolation'], 1.0):10} "
            f"{_cell(methods['power_law'], 1.0):10} "
            f"{_cell(methods['gp'], 1.0):10}"
        )
        rate_10 = (
            f"{_cell(methods['interpolation'], 10.0):12} "
            f"{_cell(methods['power_law'], 10.0):10} "
            f"{_cell(methods['gp'], 10.0)}"
        )
        print(f"{label:28} {result.support:15} {rate_1} {rate_10}")
    print("cells are signed relative error: positive means a higher predicted viscosity.")
    print("curve rms relative error is in the csv, over 1 to 100 1/s, for interpolation and the power law.")


def _print_summary(results: list[HoldoutResult]) -> None:
    print("\nsummary (median absolute relative error)")
    for name in ("interpolation", "power_law", "gp"):
        pieces = []
        for rate in SHEAR_RATES:
            values = _absolute_errors(results, name, rate, support=None)
            pieces.append(f"{rate:g}/s {_median(values):.1f}%" if values else f"{rate:g}/s n/a")
        curves = [
            100 * method.curve_relative_rms
            for result in results
            for method in result.methods
            if method.name == name and method.curve_relative_rms is not None
        ]
        curve_text = f"curve {_median(curves):.1f}%" if curves else "curve n/a"
        print(f"  {name:15} {'; '.join(pieces)}; {curve_text}")
    print("by geometry, median absolute relative error at 1/s and 10/s")
    for support in ("interpolation", "extrapolation"):
        group = [result for result in results if result.support == support]
        if not group:
            continue
        pieces = []
        for name in ("interpolation", "power_law", "gp"):
            values = []
            for rate in SHEAR_RATES:
                values.extend(_absolute_errors(group, name, rate, support=support))
            pieces.append(f"{name} {_median(values):.1f}%" if values else f"{name} n/a")
        labels = ", ".join(f"{protocol_label(result.curve.protocol)} {result.curve.salt_mol_l:g}" for result in group)
        print(f"  {support:15} n={len(group)}  {'; '.join(pieces)}   [{labels}]")


def _absolute_errors(results: list[HoldoutResult], name: str, rate: float, support: str | None) -> list[float]:
    values = []
    for result in results:
        if support is not None and result.support != support:
            continue
        for method in result.methods:
            if method.name != name:
                continue
            for reading in method.readings:
                if reading.shear_rate == rate and reading.relative is not None:
                    values.append(100 * abs(reading.relative))
    return values


def _cell(method, rate: float) -> str:
    reading = next(item for item in method.readings if item.shear_rate == rate)
    if reading.relative is None:
        return "n/a"
    return _percent(reading.relative)


def _percent(relative: float) -> str:
    return f"{100 * relative:+.1f}%"


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


if __name__ == "__main__":
    main()
