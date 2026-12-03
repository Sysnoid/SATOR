"""Predict 28-day compressive strength for an unseen concrete mix.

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
    TARGET_AGE,
    HoldoutResult,
    gp_folds,
    predict_holdout,
    primary_mix,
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
    gp_results = gp_folds(mixes)
    primary = predict_holdout(
        [mix for mix in mixes if mix is not chosen],
        chosen,
        shapes[id(chosen)],
        gp_results[id(chosen)],
    )
    _print_result(primary)
    plot_path = OUTPUTS / "primary_28day_strength.png"
    _plot(primary, plot_path)
    rotated = []
    scored = [mix for mix in mixes if mix.mean_at(TARGET_AGE) is not None]
    for index, holdout in enumerate(scored, start=1):
        train = [mix for mix in mixes if mix is not holdout]
        rotated.append(predict_holdout(train, holdout, shapes[id(holdout)], gp_results[id(holdout)]))
        if index % 40 == 0:
            print(f"scored {index} of {len(scored)} mixes")
    table_path = OUTPUTS / "strength_errors.csv"
    _write_table(rotated, table_path)
    _print_table(rotated, chosen)
    _print_summary(rotated)
    print(f"\nplot: {plot_path}")
    print(f"table: {table_path}")


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict 28-day concrete strength from the other ages of a mix.")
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
    print(
        f"frozen target: strength at {TARGET_AGE} days. "
        "The age curve and the within-mix interpolation use only the other ages of that mix."
    )
    print("primary holdout: the lower central mix whose other ages bracket 28 days.")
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
    print(f"\nsupport {result.support}  measured {result.measured_mpa:.1f} MPa{span}")
    for method in result.methods:
        if method.strength_mpa is None or method.error_mpa is None:
            print(f"  {method.name:15} n/a  {method.note}")
        else:
            print(f"  {method.name:15} {method.strength_mpa:5.1f} MPa ({method.error_mpa:+.1f})  {method.note}")


def _plot(result: HoldoutResult, path: Path) -> None:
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
    axis.set_title("28-day strength, primary mix")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _write_table(results: list[HoldoutResult], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        header = ["support", "measured_mpa", "replicate_span_mpa", *INGREDIENTS]
        for name in ("interpolation", "age_curve", "gp"):
            header.extend([f"{name}_mpa", f"{name}_error_mpa"])
        writer.writerow(header)
        for result in results:
            by_name = {method.name: method for method in result.methods}
            row = [
                result.support,
                f"{result.measured_mpa:.4f}",
                f"{result.replicate_span_mpa:.4f}",
                *[f"{value:g}" for value in result.mix.ingredients],
            ]
            for name in ("interpolation", "age_curve", "gp"):
                method = by_name[name]
                row.append("" if method.strength_mpa is None else f"{method.strength_mpa:.4f}")
                row.append("" if method.error_mpa is None else f"{method.error_mpa:.4f}")
            writer.writerow(row)


def _print_table(results: list[HoldoutResult], chosen: Mix) -> None:
    shown = [result for result in results if result.support != "no other age"]
    print("\nsupport          measured   interp    curve     gp")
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


def _print_summary(results: list[HoldoutResult]) -> None:
    print("\nsummary, median absolute error, MPa")
    groups = ("interpolation", "extrapolation", "no other age")
    for group in groups:
        subset = [result for result in results if result.support == group]
        print(f"  {group} ({len(subset)} mixes)")
        for name in ("interpolation", "age_curve", "gp"):
            errors = [
                abs(method.error_mpa)
                for result in subset
                for method in result.methods
                if method.name == name and method.error_mpa is not None
            ]
            if not errors:
                print(f"    {name:15} n/a")
            else:
                print(f"    {name:15} {_median(errors):5.2f}  scored {len(errors)}")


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
