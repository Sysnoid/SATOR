"""Predict drying stop time for an unseen temperature and slice thickness.

One command, from the repository root:

    python examples/materials_drying/run.py

The kinetics workbook shipped beside this script is PLOS ONE s011
(https://doi.org/10.1371/journal.pone.0341428.s011). To download it again:

    python examples/materials_drying/run.py --fetch

A local copy can be passed explicitly:

    python examples/materials_drying/run.py --workbook path\\to\\journal.pone.0341428.s011.xlsx
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from predict import (  # noqa: E402
    MOISTURE_UNIT,
    PRIMARY,
    THRESHOLD,
    WET_BASIS_STOP,
    HoldoutResult,
    first_passage,
    predict_holdout,
)
from workbook import SOURCE_PAGE, SOURCE_URL, Curve, Workbook, fetch_workbook, load_workbook  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_WORKBOOK = HERE / "data" / "journal.pone.0341428.s011.xlsx"
OUTPUTS = HERE / "outputs"


def main() -> None:
    args = _arguments()
    path = args.workbook
    if args.fetch or not path.exists():
        print(f"fetching {SOURCE_URL}")
        fetch_workbook(path)
    book = load_workbook(path)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    _write_long_form(book)
    _print_source(book)
    _print_curve_checks(book.curves)
    primary_train = [curve for curve in book.curves if curve.key != PRIMARY]
    _require_development_crossings(primary_train)
    results = [
        predict_holdout([curve for curve in book.curves if curve.key != holdout.key], holdout)
        for holdout in book.curves
    ]
    by_key = {curve.key: curve for curve in book.curves}
    primary = next(result for result in results if (result.temperature_c, result.thickness_mm) == PRIMARY)
    _print_primary(primary)
    plot_path = OUTPUTS / "60C_4mm_measured_vs_predicted.png"
    _plot(primary, by_key[PRIMARY], plot_path)
    table_path = OUTPUTS / "timing_errors.csv"
    _write_table(results, book, table_path)
    _print_table(results, book)
    _print_summary(results)
    print(f"\nplot: {plot_path}")
    print(f"table: {table_path}")


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare drying stop-time predictions on the nine apple curves.")
    parser.add_argument("--workbook", type=Path, default=DEFAULT_WORKBOOK)
    parser.add_argument("--fetch", action="store_true", help="download s011 before loading")
    return parser.parse_args()


def _print_source(book: Workbook) -> None:
    print(f"source: {SOURCE_URL}")
    print(f"methods: {SOURCE_PAGE}")
    print(f"file: {book.path}")
    print(f"sha256: {book.sha256}")
    print(f"workbook created {book.created}, modified {book.modified}")
    print(
        "protocol: cabinet dryer at 1 m/s; 25 g slices, diameter 43 mm; "
        "mass every 10 min. The paper ran triplicates, but Drying Kinetics "
        "has one column per temperature-thickness condition."
    )
    print(
        f"moisture: dry basis, {MOISTURE_UNIT}. "
        f"Initial 4.714285714 = 0.825/0.175 (82.5% wet basis)."
    )
    print(
        f"frozen threshold: {WET_BASIS_STOP:.0%} wet basis = {THRESHOLD:.6f} {MOISTURE_UNIT}. "
        "Fixed from the eight curves other than 60 C / 4 mm."
    )
    print("crossing: first sample at or below the threshold, timed by linear interpolation.")
    print("score: minutes outside that bracketing interval. Inside the interval is 'within'.")
    print("gp: SATOR exact GP (build_models) on development stop times; endpoint only.")


def _print_curve_checks(curves: list[Curve]) -> None:
    rises = 0
    for curve in curves:
        pairs = zip(curve.moisture, curve.moisture[1:], strict=False)
        rises += sum(later > earlier for earlier, later in pairs)
    print(f"curves: {len(curves)}; moisture increases between samples: {rises}")


def _require_development_crossings(train: list[Curve]) -> None:
    missed = [curve for curve in train if first_passage(curve.time_min, curve.moisture) is None]
    if missed:
        names = ", ".join(_label(curve.temperature_c, curve.thickness_mm) for curve in missed)
        raise RuntimeError(
            f"Frozen threshold {THRESHOLD:.6f} is not reached by development curves ({names}). "
            "Do not retune it using the 60 C / 4 mm holdout."
        )


def _print_primary(result: HoldoutResult) -> None:
    print(f"\n60 C / 4 mm  column {result.column}  header {result.header!r}  support {result.support}")
    if result.passage is None:
        print("measured: threshold unreached")
    else:
        passage = result.passage
        print(
            "measured bracket: "
            f"{passage.t_above_min:.0f} min ({passage.moisture_above:.4f}) and "
            f"{passage.t_below_min:.0f} min ({passage.moisture_below:.4f}); "
            f"interpolated crossing {passage.t_star_min:.1f} min"
        )
    for method in result.methods:
        stop = "unreached" if method.stop_min is None else f"{method.stop_min:.1f} min"
        rmse = "n/a" if method.rmse is None else f"{method.rmse:.4f} {MOISTURE_UNIT}"
        print(f"  {method.name:15} stop {stop:14} {_format_score(method.score):16} curve rmse {rmse}")
        if method.note and method.name != "interpolation":
            print(f"  {'':15} {method.note}")
    if result.newton_stop_spread_min is not None:
        print(f"  newton restarts within 1% of best loss differ by {result.newton_stop_spread_min:.1f} min")


def _plot(result: HoldoutResult, curve: Curve, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8.2, 5.0))
    axis.plot(curve.time_min, curve.moisture, "o", color="black", ms=4.5, label="measured")
    if result.passage is not None:
        axis.scatter(
            [result.passage.t_above_min, result.passage.t_below_min],
            [result.passage.moisture_above, result.passage.moisture_below],
            s=80,
            facecolors="none",
            edgecolors="crimson",
            linewidths=1.6,
            zorder=4,
            label="bracketing samples",
        )
    colors = {"interpolation": "#1f77b4", "newton": "#ff7f0e", "gp": "#2ca02c"}
    markers = {"interpolation": "s", "newton": "D", "gp": "^"}
    for method in result.methods:
        if method.curve_time_min is not None and method.curve_moisture is not None:
            axis.plot(
                method.curve_time_min,
                method.curve_moisture,
                color=colors[method.name],
                lw=1.8,
                label=method.name,
            )
        if method.stop_min is not None:
            axis.scatter(
                [method.stop_min],
                [THRESHOLD],
                marker=markers[method.name],
                color=colors[method.name],
                s=46,
                zorder=5,
                label=f"{method.name} stop",
            )
    axis.axhline(THRESHOLD, color="0.35", ls="--", lw=1, label=f"threshold {THRESHOLD:.3f}")
    axis.set_xlabel("Time (min)")
    axis.set_ylabel(f"Moisture ({MOISTURE_UNIT})")
    axis.set_title("60 °C / 4 mm  ·  measured curve revealed after the fit")
    stops = [method.stop_min for method in result.methods if method.stop_min is not None]
    axis.set_xlim(0.0, max([curve.time_min[-1], *stops]) + 15.0)
    axis.set_ylim(0.0, max(curve.moisture) * 1.08)
    axis.legend(loc="upper right", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _write_long_form(book: Workbook) -> None:
    path = OUTPUTS / "kinetics_long.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sheet",
                "column",
                "header",
                "time_column",
                "time_header",
                "temperature_C",
                "thickness_mm",
                "time_min",
                "moisture_dry_basis",
            ]
        )
        for curve in book.curves:
            for time_min, moisture in zip(curve.time_min, curve.moisture, strict=True):
                writer.writerow(
                    [
                        curve.sheet,
                        curve.column,
                        curve.header,
                        curve.time_column,
                        curve.time_header,
                        curve.temperature_c,
                        curve.thickness_mm,
                        time_min,
                        moisture,
                    ]
                )


def _write_table(results: list[HoldoutResult], book: Workbook, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "temperature_C",
                "thickness_mm",
                "column",
                "header",
                "support",
                "measured_status",
                "bracket_lo_min",
                "bracket_hi_min",
                "measured_crossing_min",
                "paper_drying_time_min",
                "method",
                "predicted_stop_min",
                "decision",
                "minutes_outside_bracket",
                "signed_minutes_vs_crossing",
                "curve_rmse",
            ]
        )
        for result in results:
            passage = result.passage
            published = book.drying_time_min.get((result.temperature_c, result.thickness_mm))
            for method in result.methods:
                writer.writerow(
                    [
                        result.temperature_c,
                        result.thickness_mm,
                        result.column,
                        result.header,
                        result.support,
                        "reached" if passage else "threshold unreached",
                        "" if passage is None else passage.t_above_min,
                        "" if passage is None else passage.t_below_min,
                        "" if passage is None else f"{passage.t_star_min:.4f}",
                        "" if published is None else published,
                        method.name,
                        "" if method.stop_min is None else f"{method.stop_min:.4f}",
                        method.score.status,
                        "" if method.score.minutes_outside is None else f"{method.score.minutes_outside:.4f}",
                        "" if method.score.signed_minutes is None else f"{method.score.signed_minutes:.4f}",
                        "" if method.rmse is None else f"{method.rmse:.6f}",
                    ]
                )


def _print_table(results: list[HoldoutResult], book: Workbook) -> None:
    print("\ncondition      support         measured          interpolation        Newton               GP")
    for result in results:
        methods = {method.name: method for method in result.methods}
        published = book.drying_time_min.get((result.temperature_c, result.thickness_mm))
        paper = "" if published is None else f"  paper {published:.0f}"
        print(
            f"{_label(result.temperature_c, result.thickness_mm):14} "
            f"{result.support:15} "
            f"{_measured(result):16} "
            f"{_call(methods['interpolation']):20} "
            f"{_call(methods['newton']):20} "
            f"{_call(methods['gp']):20}"
            f"{paper}"
        )
    print("measured is the bracketing interval and the interpolated crossing.")
    print("method cells are minutes outside that interval: early, late, within, miss, or unreached.")
    print("'paper' is the Drying Time sheet, shown only as a check; it was not a fitting target.")


def _print_summary(results: list[HoldoutResult]) -> None:
    print("\nsummary (absolute minutes outside the measured bracket; within counts as 0)")
    for name in ("interpolation", "newton", "gp"):
        scores = [method.score for result in results for method in result.methods if method.name == name]
        timed = [score.minutes_outside for score in scores if score.minutes_outside is not None]
        misses = sum(score.status == "miss" for score in scores)
        unreached = sum(score.status == "unreached" for score in scores)
        within = sum(score.status == "within" for score in scores)
        median = float(np_median(timed))
        print(
            f"  {name:15} median {median:.1f} min   "
            f"within {within}   miss {misses}   unreached {unreached}"
        )
    print("by geometry, median minutes outside the bracket")
    for support in ("interpolation", "edge", "extrapolation"):
        group = [result for result in results if result.support == support]
        if not group:
            continue
        pieces = []
        for name in ("interpolation", "newton", "gp"):
            timed = [
                method.score.minutes_outside
                for result in group
                for method in result.methods
                if method.name == name and method.score.minutes_outside is not None
            ]
            pieces.append(f"{name} {np_median(timed):.1f}" if timed else f"{name} n/a")
        labels = ", ".join(_label(result.temperature_c, result.thickness_mm) for result in group)
        print(f"  {support:15} n={len(group):1}  {'; '.join(pieces)}   [{labels}]")


def _measured(result: HoldoutResult) -> str:
    if result.passage is None:
        return "unreached"
    return f"{result.passage.t_above_min:.0f}-{result.passage.t_below_min:.0f} ({result.passage.t_star_min:.1f})"


def _call(method) -> str:
    return _format_score(method.score)


def _format_score(score) -> str:
    if score.status in {"within", "miss", "unreached"} or score.minutes_outside is None:
        return score.status
    return f"{score.status} {score.minutes_outside:.1f}"


def _label(temperature: float, thickness: float) -> str:
    return f"{temperature:.0f} C / {thickness:.0f} mm"


def np_median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


if __name__ == "__main__":
    main()
