"""Predict cure time for an unseen epoxy hold and an unseen heating ramp.

One command, from the repository root:

    python examples/materials_cure/run.py

The example reads the twelve kinetic CSV runs from a local copy of
https://zenodo.org/records/8113838. To fetch the inputs before running:

    python examples/materials_cure/run.py --fetch
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kinetics import (  # noqa: E402
    CONVERSION,
    PRIMARY,
    HoldoutResult,
    development_time_errors,
    enthalpy_of,
    fit_laws,
    predict_holdout,
)
from traces import DATASET_DOI, DATASET_PAGE, PAPER_DOI, Run, fetch_traces, load_runs  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUTPUTS = HERE / "outputs"


def main() -> None:
    args = _arguments()
    if args.fetch or any(not (DATA / name).exists() for name in _expected()):
        print(f"fetching {DATASET_PAGE}")
        fetch_traces(DATA)
    runs, digest = load_runs(DATA)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    _print_source(runs, digest)
    primary_train = [run for run in runs if run.filename not in PRIMARY]
    _print_peak_times(primary_train)
    enthalpy, source = enthalpy_of(primary_train)
    nth, kamal = fit_laws(primary_train, enthalpy)
    _print_development(primary_train, enthalpy, nth, kamal, source)
    by_name = {run.filename: run for run in runs}
    primary = [predict_holdout(primary_train, by_name[name], enthalpy, nth, kamal) for name in PRIMARY]
    for result in primary:
        _print_result(result)
    plot_path = OUTPUTS / "holdout_70C_and_10Kmin.png"
    _plot(primary, plot_path)
    rotated = []
    for holdout in runs:
        train = [run for run in runs if run.filename != holdout.filename]
        train_enthalpy, _ = enthalpy_of(train)
        train_nth, train_kamal = fit_laws(train, train_enthalpy)
        rotated.append(predict_holdout(train, holdout, train_enthalpy, train_nth, train_kamal))
    table_path = OUTPUTS / "cure_time_errors.csv"
    _write_table(rotated, table_path)
    _print_table(rotated)
    _print_summary(rotated)
    print(f"\nplot: {plot_path}")
    print(f"table: {table_path}")


def _expected():
    from traces import KINETIC_FILES

    return KINETIC_FILES


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare epoxy cure predictions on the DTU DSC runs.")
    parser.add_argument("--fetch", action="store_true", help="download the twelve kinetic CSVs before loading")
    return parser.parse_args()


def _print_source(runs: list[Run], digest: str) -> None:
    print(f"source: {DATASET_PAGE}")
    print(f"doi: {DATASET_DOI}  paper: {PAPER_DOI}  licence CC BY 4.0")
    print(f"sha256: {digest}")
    holds = sum(run.kind == "isotherm" for run in runs)
    ramps = sum(run.kind == "ramp" for run in runs)
    print(f"runs: {holds} holds, {ramps} ramps.")
    print("Glass-transition files in the same record are not cure curves and are not used.")
    print(
        f"frozen conversion: {CONVERSION:.0%} of the total enthalpy. "
        "Total enthalpy is the peak area of the slowest development ramp."
    )
    print("program input: the hold temperature, or -40 °C plus the stated heating rate.")
    print("primary holdouts, hidden together: 70 °C and 10 K/min.")


def _print_peak_times(train: list[Run]) -> None:
    print("\ndevelopment isotherms, time of the maximum exotherm")
    for run in train:
        if run.kind != "isotherm":
            continue
        moment = float(run.time_min[int(np_argmax(run.excess_mW_mg))])
        print(f"  {run.level:5.0f} °C  peak at {moment:.1f} min")


def _print_development(train, enthalpy, nth, kamal, source: Run) -> None:
    print(f"\nreference enthalpy {enthalpy:.1f} J/g from {source.filename} ({source.level:g} K/min)")
    print(f"nth-order  {nth.note}")
    print(f"Kamal      {kamal.note}")
    for law in (nth, kamal):
        errors = development_time_errors(train, enthalpy, law)
        print(f"  {law.name:10} development median |time error| {_median([abs(error) for error in errors]):.1f} min")


def _print_result(result: HoldoutResult) -> None:
    run = result.run
    label = _label(run)
    measured = "unreached" if result.measured_stop_min is None else f"{result.measured_stop_min:.1f} min"
    print(f"\n{label}  support {result.support}  measured 50% at {measured}  heat {result.measured_heat_J_g:.0f} J/g")
    for method in result.methods:
        stop = "unreached" if method.stop_min is None else f"{method.stop_min:.1f} min"
        late = "n/a" if method.minutes_late is None else f"{method.minutes_late:+.1f} min"
        heat = "n/a" if method.heat_error_J_g is None else f"{method.heat_error_J_g:+.0f} J/g"
        print(f"  {method.name:15} stop {stop:14} late {late:12} heat error {heat}")


def _plot(results: list[HoldoutResult], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.6))
    colors = {"interpolation": "#1f77b4", "nth_order": "#ff7f0e", "kamal": "#d62728", "gp": "#2ca02c"}
    for axis, result in zip(axes, results, strict=True):
        run = result.run
        if run.kind == "isotherm":
            axis.plot(run.time_min, run.excess_mW_mg, color="black", lw=1.2, label="measured")
            xlabel = "Time (min)"
        else:
            axis.plot(run.nominal_c, run.excess_mW_mg, color="black", lw=1.2, label="measured")
            xlabel = "Nominal temperature (°C)"
        for method in result.methods:
            if method.heat_mW_mg is None:
                continue
            abscissa = method.time_min if run.kind == "isotherm" else method.temperature_c
            axis.plot(
                abscissa,
                method.heat_mW_mg,
                color=colors[method.name],
                lw=1.4,
                label=method.name.replace("_", " "),
            )
        axis.axhline(0.0, color="0.6", lw=0.6)
        if run.kind == "isotherm":
            _focus_hold(axis, run, result)
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Excess heat flow (mW/mg)")
        axis.set_title(_label(run))
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _focus_hold(axis, run: Run, result: HoldoutResult) -> None:
    """Keep the opening instrument spike from flattening the exotherm."""
    import numpy as np

    stops = [result.measured_stop_min, *(method.stop_min for method in result.methods)]
    known = [value for value in stops if value is not None]
    right = max(known) * 2.5 if known else float(run.time_min[-1])
    axis.set_xlim(0.0, right)
    pieces = [run.excess_mW_mg[(run.time_min >= 0.5) & (run.time_min <= right)]]
    for method in result.methods:
        if method.heat_mW_mg is None or method.time_min is None:
            continue
        mask = (method.time_min >= 0.5) & (method.time_min <= right)
        pieces.append(method.heat_mW_mg[mask])
    stacked = np.concatenate([piece for piece in pieces if len(piece)])
    low = min(0.0, float(stacked.min()))
    high = float(stacked.max())
    pad = 0.08 * (high - low)
    axis.set_ylim(low - pad, high + pad)


def _write_table(results: list[HoldoutResult], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "filename",
                "kind",
                "level",
                "support",
                "enthalpy_J_g",
                "measured_heat_J_g",
                "measured_50pct_min",
                "method",
                "predicted_50pct_min",
                "minutes_late",
                "heat_error_J_g",
            ]
        )
        for result in results:
            run = result.run
            for method in result.methods:
                writer.writerow(
                    [
                        run.filename,
                        run.kind,
                        run.level,
                        result.support,
                        f"{result.enthalpy_J_g:.2f}",
                        f"{result.measured_heat_J_g:.2f}",
                        "" if result.measured_stop_min is None else f"{result.measured_stop_min:.4f}",
                        method.name,
                        "" if method.stop_min is None else f"{method.stop_min:.4f}",
                        "" if method.minutes_late is None else f"{method.minutes_late:.4f}",
                        "" if method.heat_error_J_g is None else f"{method.heat_error_J_g:.2f}",
                    ]
                )


def _print_table(results: list[HoldoutResult]) -> None:
    print("\nprogram              support         measured   interp     nth-order  Kamal      GP")
    for result in results:
        methods = {method.name: method for method in result.methods}
        measured = "unreached" if result.measured_stop_min is None else f"{result.measured_stop_min:.1f}"
        print(
            f"{_label(result.run):20} {result.support:15} {measured:10} "
            f"{_late(methods['interpolation']):10} {_late(methods['nth_order']):10} "
            f"{_late(methods['kamal']):10} {_late(methods['gp'])}"
        )
    print("method cells are minutes late: positive means the predicted 50% conversion is after the measurement.")


def _print_summary(results: list[HoldoutResult]) -> None:
    print("\nsummary, median absolute minutes late")
    for name in ("interpolation", "nth_order", "kamal", "gp"):
        values = [
            abs(method.minutes_late)
            for result in results
            for method in result.methods
            if method.name == name and method.minutes_late is not None
        ]
        missed = sum(method.stop_min is None for result in results for method in result.methods if method.name == name)
        text = f"{_median(values):.1f} min" if values else "n/a"
        print(f"  {name:15} {text:10} missed {missed}")


def _late(method) -> str:
    if method.minutes_late is None:
        return "unreached" if method.stop_min is None else "n/a"
    return f"{method.minutes_late:+.1f}"


def _label(run: Run) -> str:
    if run.kind == "isotherm":
        return f"{run.level:.0f} °C hold"
    return f"{run.level:.0f} K/min ramp"


def np_argmax(values) -> int:
    best = 0
    for index, value in enumerate(values):
        if value > values[best]:
            best = index
    return best


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


if __name__ == "__main__":
    main()
