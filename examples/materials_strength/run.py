"""Predict 28-day compressive strength as a day-7 forecast and as a retrospective reconstruction.

One command, from the repository root:

    python examples/materials_strength/run.py

The table shipped beside this script is the UCI concrete compressive
strength file (https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength).
To download it again:

    python examples/materials_strength/run.py --fetch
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
    FORECAST_ORIGIN,
    TARGET_AGE,
    HoldoutResult,
    forecast_example,
    forecast_holdout,
    gp_folds,
    predict_holdout,
    primary_mix,
    ratio_without,
    shape_without,
    support_of,
)
from records import DATASET_DOI, DATASET_PAGE, INGREDIENTS, Mix, fetch_table, load_mixes  # noqa: E402

HERE = Path(__file__).resolve().parent
TABLE = HERE / "data" / "data.csv"
OUTPUTS = HERE / "outputs"


def main() -> None:
    args = _arguments()
    if args.fetch or not TABLE.exists():
        print(f"fetching {DATASET_PAGE}")
        fetch_table(TABLE)
    mixes, digest, duplicates = load_mixes(TABLE)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    chosen = primary_mix(mixes)
    _print_source(mixes, digest, duplicates, chosen)
    shapes = shape_without(mixes)
    ratios = ratio_without(mixes)
    gp_results = gp_folds(mixes)
    example = forecast_example(mixes)
    primary = predict_holdout(
        [mix for mix in mixes if mix is not chosen],
        chosen,
        shapes[id(chosen)],
        gp_results[id(chosen)],
    )
    primary_forecast = forecast_holdout(
        [mix for mix in mixes if mix is not chosen],
        chosen,
        shapes[id(chosen)],
        ratios[id(chosen)],
        gp_results[id(chosen)],
    )
    example_forecast = forecast_holdout(
        [mix for mix in mixes if mix is not example],
        example,
        shapes[id(example)],
        ratios[id(example)],
        gp_results[id(example)],
    )
    print("\nretrospective reconstruction")
    _print_result(primary)
    print("\nday-7 forecast of the same mix")
    _print_result(primary_forecast)
    print("\nday-7 forecast, mix broken at 3, 7, 28 and 90 days")
    _print_ingredients(example)
    _print_result(example_forecast)
    plot_path = OUTPUTS / "primary_28day_strength.png"
    _plot(primary, plot_path, "Retrospective reconstruction, primary mix")
    forecast_plot = OUTPUTS / "day7_forecast_3_7_28_90.png"
    _plot_forecast(example_forecast, forecast_plot)
    retrospective = []
    forecasts = []
    scored = [mix for mix in mixes if mix.mean_at(TARGET_AGE) is not None]
    for index, holdout in enumerate(scored, start=1):
        train = [mix for mix in mixes if mix is not holdout]
        retrospective.append(predict_holdout(train, holdout, shapes[id(holdout)], gp_results[id(holdout)]))
        forecasts.append(
            forecast_holdout(train, holdout, shapes[id(holdout)], ratios[id(holdout)], gp_results[id(holdout)])
        )
        if index % 40 == 0:
            print(f"scored {index} of {len(scored)} mixes")
    table_path = OUTPUTS / "strength_errors.csv"
    _write_table([*retrospective, *forecasts], table_path)
    _print_table(retrospective, chosen)
    _print_summary(retrospective, forecasts)
    print(f"\nplot: {plot_path}")
    print(f"forecast plot: {forecast_plot}")
    print(f"table: {table_path}")


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict 28-day strength from a day-7 forecast or later breaks.")
    parser.add_argument("--fetch", action="store_true", help="download the UCI concrete table before loading")
    return parser.parse_args()


def _print_source(mixes: list[Mix], digest: str, duplicates: int, chosen: Mix) -> None:
    print(f"source: {DATASET_PAGE}")
    print(f"doi: {DATASET_DOI}  Yeh, Cement and Concrete Research 28 (1998) 1797")
    print(f"sha256: {digest}")
    specimens = sum(len(values) for mix in mixes for _, values in mix.strengths_by_age)
    print(f"rows: {specimens} specimens, {duplicates} exact duplicate rows dropped")
    print(f"mixes: {len(mixes)}. A mix is one combination of the seven ingredient quantities.")
    counts: dict[str, int] = {}
    for mix in mixes:
        kind = support_of(mix)
        counts[kind] = counts.get(kind, 0) + 1
    print("28-day coverage: " + ", ".join(f"{name} {count}" for name, count in sorted(counts.items())))
    print(f"scored age: {TARGET_AGE} days. Forecast origin: {FORECAST_ORIGIN} days.")
    print(
        "retrospective reconstruction may use a later break from the same mix. "
        "The day-7 forecast uses ingredients and breaks at or before day 7. "
        "The ratio needs a 7-day break. The age curve needs any break by day 7. "
        "The GP uses the recipe only."
    )
    print("primary retrospective mix: the lower central mix whose other ages bracket 28 days.")
    _print_ingredients(chosen)


def _print_ingredients(mix: Mix) -> None:
    pairs = ", ".join(f"{name} {value:g}" for name, value in zip(INGREDIENTS, mix.ingredients, strict=True))
    print(f"ingredients, kg/m3: {pairs}")
    ages = ", ".join(str(age) for age in mix.ages())
    print(f"ages, days: {ages}")


def _print_result(result: HoldoutResult) -> None:
    span = ""
    if result.replicate_span_mpa > 0.0:
        span = f"  replicate span {result.replicate_span_mpa:.2f} MPa"
    print(f"\n{result.purpose}  {result.support}  measured {result.measured_mpa:.1f} MPa{span}")
    for method in result.methods:
        if method.strength_mpa is None or method.error_mpa is None:
            print(f"  {method.name:15} n/a  {method.note}")
        else:
            print(f"  {method.name:15} {method.strength_mpa:5.1f} MPa ({method.error_mpa:+.1f})  {method.note}")


def _plot(result: HoldoutResult, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.4, 4.6))
    ages = []
    strengths = []
    for age in result.mix.ages():
        mean = result.mix.mean_at(age)
        if mean is None:
            continue
        ages.append(age)
        strengths.append(mean)
    axis.plot(ages, strengths, "o", color="black", ms=5, label="measured")
    measured = result.mix.mean_at(TARGET_AGE)
    if measured is not None:
        axis.scatter([TARGET_AGE], [measured], s=36, color="black", zorder=3)
    colors = {"interpolation": "#1f77b4", "age_curve": "#ff7f0e", "gp": "#2ca02c"}
    for method in result.methods:
        color = colors[method.name]
        label = method.name.replace("_", " ")
        if method.ages is not None and method.curve is not None and method.name != "gp":
            axis.plot(method.ages, method.curve, color=color, lw=1.4, label=label)
        if method.strength_mpa is not None:
            axis.scatter([TARGET_AGE], [method.strength_mpa], color=color, zorder=4)
    axis.set_xscale("log")
    axis.set_xlabel("Age (days)")
    axis.set_ylabel("Compressive strength (MPa)")
    axis.set_title(title)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _plot_forecast(result: HoldoutResult, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.4, 4.6))
    early_ages = []
    early_strengths = []
    later_ages = []
    later_strengths = []
    for age in result.mix.ages():
        mean = result.mix.mean_at(age)
        if mean is None:
            continue
        if age <= FORECAST_ORIGIN:
            early_ages.append(age)
            early_strengths.append(mean)
        else:
            later_ages.append(age)
            later_strengths.append(mean)
    axis.plot(early_ages, early_strengths, "o", color="black", ms=5, label="available by day 7")
    axis.plot(later_ages, later_strengths, "o", color="black", ms=5, mfc="none", label="scored later")
    colors = {"ratio": "#9467bd", "age_curve": "#ff7f0e", "gp": "#2ca02c"}
    for method in result.methods:
        color = colors[method.name]
        label = method.name.replace("_", " ")
        if method.name == "age_curve" and method.ages is not None and method.curve is not None:
            axis.plot(method.ages, method.curve, color=color, lw=1.4, label=label)
        elif method.strength_mpa is not None:
            axis.scatter([TARGET_AGE], [method.strength_mpa], color=color, zorder=4, label=label)
    axis.set_xscale("log")
    axis.set_xlabel("Age (days)")
    axis.set_ylabel("Compressive strength (MPa)")
    axis.set_title("Day-7 forecast, breaks at 3, 7, 28 and 90 days")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _write_table(results: list[HoldoutResult], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        names = ("interpolation", "age_curve", "ratio", "gp")
        header = ["purpose", "support", "measured_mpa", "replicate_span_mpa", *INGREDIENTS]
        for name in names:
            header.extend([f"{name}_mpa", f"{name}_error_mpa"])
        writer.writerow(header)
        for result in results:
            by_name = {method.name: method for method in result.methods}
            row = [
                result.purpose,
                result.support,
                f"{result.measured_mpa:.4f}",
                f"{result.replicate_span_mpa:.4f}",
                *[f"{value:g}" for value in result.mix.ingredients],
            ]
            for name in names:
                method = by_name.get(name)
                if method is None or method.strength_mpa is None:
                    row.append("")
                else:
                    row.append(f"{method.strength_mpa:.4f}")
                if method is None or method.error_mpa is None:
                    row.append("")
                else:
                    row.append(f"{method.error_mpa:.4f}")
            writer.writerow(row)


def _print_table(results: list[HoldoutResult], chosen: Mix) -> None:
    shown = [result for result in results if result.support != "no other age"]
    print("\nretrospective reconstruction")
    print("support          measured   interp    curve     gp")
    ordered = sorted(shown, key=lambda result: (result.mix is not chosen, result.support, result.measured_mpa))
    for result in ordered:
        by_name = {method.name: method for method in result.methods}
        print(
            f"{result.support:<16} {result.measured_mpa:7.1f}  "
            f"{_signed(by_name['interpolation'].error_mpa):>7}  "
            f"{_signed(by_name['age_curve'].error_mpa):>7}  "
            f"{_signed(by_name['gp'].error_mpa):>7}"
        )
    print("cells are MPa. Positive means the prediction is stronger than the measurement.")


def _print_summary(retrospective: list[HoldoutResult], forecasts: list[HoldoutResult]) -> None:
    print("\nretrospective reconstruction, MPa. Bias is the median signed error.")
    groups = ("interpolation", "extrapolation", "no other age")
    for group in groups:
        subset = [result for result in retrospective if result.support == group]
        print(f"  {group} ({len(subset)} mixes)")
        for name in ("interpolation", "age_curve", "gp"):
            _print_method_stats(subset, name)
    print("\nday-7 forecast, MPa. Bias is the median signed error.")
    print("  paired on mixes with a 7-day break")
    day7 = [result for result in forecasts if result.support == "day-7 break"]
    print(f"  day-7 break ({len(day7)} mixes)")
    for name in ("ratio", "age_curve", "gp"):
        _print_method_stats(day7, name)
    early = [result for result in forecasts if result.support == "early break"]
    print(f"  early break, no 7-day result ({len(early)} mixes)")
    for name in ("ratio", "age_curve", "gp"):
        _print_method_stats(early, name)
    none = [result for result in forecasts if result.support == "no early break"]
    print(f"  no early break ({len(none)} mixes)")
    for name in ("ratio", "age_curve", "gp"):
        _print_method_stats(none, name)


def _print_method_stats(results: list[HoldoutResult], name: str) -> None:
    signed = [
        method.error_mpa
        for result in results
        for method in result.methods
        if method.name == name and method.error_mpa is not None
    ]
    if not signed:
        print(f"    {name:15} n/a")
        return
    absolute = [abs(value) for value in signed]
    print(
        f"    {name:15} abs {_median(absolute):5.2f}  bias {_median(signed):+5.2f}  scored {len(signed)}"
    )


def _signed(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.1f}"


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


if __name__ == "__main__":
    main()
