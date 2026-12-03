"""Held-out free run of the Cascaded Tanks benchmark.

From the repository root::

    python -m examples.process_cascaded_tanks.replay

Fits a linear baseline and a two-tank volume balance on the estimation record
only, then free-runs both on the withheld pump input. Writes the review plot
and the error table under ``artifacts/``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from examples.process_cascaded_tanks.data import DOI, STATE_INIT_SAMPLES, ZIP_MD5, ZIP_URL, Records, load_records
from examples.process_cascaded_tanks.metrics import Score, check_timing_rule, score_forecast, slope_threshold
from examples.process_cascaded_tanks.models import (
    VolumeModel,
    discretization_gap,
    fit_linear,
    fit_volume,
    initialize_linear,
    initialize_volume,
    simulate_linear,
    simulate_volume,
    solve_ivp_disagreement,
)

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


def main() -> None:
    check_timing_rule()
    records = load_records()
    threshold = slope_threshold(records.y_est, records.ts)
    print("fitting linear baseline on the estimation record", flush=True)
    linear = fit_linear(records.u_est, records.y_est)
    print(f"  estimation RMSE {linear.estimation_rmse:.4f} V", flush=True)
    print("fitting volume-balance candidates on the estimation record", flush=True)
    volume, candidates = fit_volume(records.u_est, records.y_est, records.ts)
    ivp_gap = solve_ivp_disagreement(volume, records.u_est, records.ts)
    step_gap = discretization_gap(volume, records.u_est, records.ts)

    y_linear_est = simulate_linear(linear, records.u_est)
    y_volume_est = simulate_volume(volume, records.u_est, records.ts).y
    y_linear_shared = simulate_linear(linear, records.u_test)
    y_volume_shared = simulate_volume(volume, records.u_test, records.ts).y

    linear_state = initialize_linear(linear, records.u_test, records.y_test, STATE_INIT_SAMPLES)
    volume_state = initialize_volume(volume, records.u_test, records.y_test, records.ts, STATE_INIT_SAMPLES)
    y_linear_window = simulate_linear(linear, records.u_test, linear_state)
    y_volume_window = simulate_volume(volume, records.u_test, records.ts, volume_state).y

    scores = {
        ("linear", "shared initial state", "all 1024"): score_forecast(
            records.y_test, y_linear_shared, records.ts, threshold
        ),
        ("linear", "first 50 test samples", "51..1024"): score_forecast(
            records.y_test[STATE_INIT_SAMPLES:],
            y_linear_window[STATE_INIT_SAMPLES:],
            records.ts,
            threshold,
        ),
        ("volume", "shared initial state", "all 1024"): score_forecast(
            records.y_test, y_volume_shared, records.ts, threshold
        ),
        ("volume", "first 50 test samples", "51..1024"): score_forecast(
            records.y_test[STATE_INIT_SAMPLES:],
            y_volume_window[STATE_INIT_SAMPLES:],
            records.ts,
            threshold,
        ),
    }

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    _plot_estimation(records, y_linear_est, y_volume_est)
    _plot_heldout(records, y_linear_window, y_volume_window)
    _write_candidates(candidates, volume)
    _write_scores(scores)
    _write_volume_model(volume, records)
    report = _report(
        records,
        threshold,
        linear,
        volume,
        candidates,
        scores,
        ivp_gap,
        step_gap,
        linear_state,
        volume_state,
    )
    (ARTIFACTS / "summary.txt").write_text(report, encoding="utf-8")
    print(report)


def _plot_estimation(records: Records, y_linear: np.ndarray, y_volume: np.ndarray) -> None:
    time = np.arange(records.n) * records.ts
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=True, constrained_layout=True)
    axes[0].plot(time, records.u_est, color="0.25", lw=1.0)
    axes[0].set_ylabel("pump voltage (V)")
    axes[0].set_title("Estimation record — input and output, with both free-run fits")
    axes[1].plot(time, records.y_est, color="black", lw=1.2, label="measured lower tank")
    axes[1].plot(time, y_linear, color="#1f77b4", lw=1.0, label="linear baseline")
    axes[1].plot(time, y_volume, color="#d62728", lw=1.0, label="two-tank balance")
    axes[1].set_ylabel("lower tank (V)")
    axes[1].set_xlabel("time (s)")
    axes[1].legend(loc="best", frameon=False)
    fig.savefig(ARTIFACTS / "estimation_io.png", dpi=140)
    plt.close(fig)


def _plot_heldout(records: Records, y_linear: np.ndarray, y_volume: np.ndarray) -> None:
    time = np.arange(records.n) * records.ts
    init_end = STATE_INIT_SAMPLES * records.ts
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.0), sharex=True, constrained_layout=True)
    axes[0].plot(time, records.u_test, color="0.25", lw=1.0)
    axes[0].set_ylabel("pump voltage (V)")
    axes[0].set_title("Withheld pump input — free-run lower tank (window-initialized)")
    axes[1].plot(time, records.y_test, color="black", lw=1.2, label="measured")
    axes[1].plot(time, y_linear, color="#1f77b4", lw=1.0, label="linear baseline")
    axes[1].plot(time, y_volume, color="#d62728", lw=1.0, label="two-tank balance")
    axes[1].set_ylabel("lower tank (V)")
    axes[1].legend(loc="best", frameon=False)
    axes[2].plot(time, y_linear - records.y_test, color="#1f77b4", lw=1.0, label="linear")
    axes[2].plot(time, y_volume - records.y_test, color="#d62728", lw=1.0, label="volume")
    axes[2].axhline(0.0, color="0.5", lw=0.6)
    axes[2].set_ylabel("residual (V)")
    axes[2].set_xlabel("time (s)")
    axes[2].legend(loc="best", frameon=False)
    axes[2].text(
        0.01,
        0.04,
        "grey band: 50-sample initialization, not scored",
        transform=axes[2].transAxes,
        fontsize=8,
        color="0.35",
    )
    for axis in axes:
        axis.axvspan(0.0, init_end, color="0.85", zorder=0)
    fig.savefig(ARTIFACTS / "heldout_replay.png", dpi=140)
    plt.close(fig)


def _write_candidates(candidates: tuple[VolumeModel, ...], chosen: VolumeModel) -> None:
    path = ARTIFACTS / "candidates.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "candidate",
                "dynamic_parameters",
                "estimation_rmse_V",
                "upper_saturated_fraction",
                "lower_saturated_fraction",
                "selected",
            ]
        )
        for model in candidates:
            writer.writerow(
                [
                    model.name,
                    model.n_free,
                    f"{model.estimation_rmse:.6f}",
                    f"{model.upper_saturated_fraction:.6f}",
                    f"{model.lower_saturated_fraction:.6f}",
                    "yes" if model.name == chosen.name and model.estimation_rmse == chosen.estimation_rmse else "no",
                ]
            )


def _write_scores(scores: dict[tuple[str, str, str], Score]) -> None:
    path = ARTIFACTS / "error_table.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "initialization",
                "scored_samples",
                "rmse_V",
                "peak_abs_V",
                "mean_abs_timing_s",
                "mean_signed_timing_s",
                "events",
                "censored_events",
            ]
        )
        for (model, init, scored), score in scores.items():
            writer.writerow(
                [
                    model,
                    init,
                    scored,
                    f"{score.rmse_v:.6f}",
                    f"{score.peak_v:.6f}",
                    f"{score.mean_abs_timing_s:.3f}",
                    f"{score.mean_signed_timing_s:.3f}",
                    score.n_events,
                    score.n_censored,
                ]
            )


def _report(
    records: Records,
    threshold: float,
    linear,
    volume: VolumeModel,
    candidates: tuple[VolumeModel, ...],
    scores: dict[tuple[str, str, str], Score],
    ivp_gap: float,
    step_gap: float,
    linear_state: tuple[float, float],
    volume_state: tuple[float, float],
) -> str:
    csv_gap = max(records.csv_max_abs_diff.values())
    lines = [
        "Cascaded Tanks held-out replay",
        f"Source: doi:{DOI}",
        f"Zip: {ZIP_URL}",
        f"MD5: {ZIP_MD5}",
        f"Sampling period: {records.ts:.0f} s. Length: {records.n} samples. Units: volts.",
        f"CSV versus MAT max |difference|: {csv_gap:.3e} (MAT values are used; CSV is the rounded export).",
        "",
        "Measured signals",
        "  Input: pump voltage, zero-order hold.",
        "  Output: lower-tank capacitive sensor, uncalibrated volts. The upper tank is not in the files.",
        f"  Estimation output reaches {float(np.max(records.y_est)):.1f} V on "
        f"{int(np.sum(np.isclose(records.y_est, np.max(records.y_est))))} samples.",
        f"  First measured outputs differ by {records.y_est[0] - records.y_test[0]:+.3f} V "
        f"(estimation {records.y_est[0]:.3f} V, test {records.y_test[0]:.3f} V).",
        "",
        "Initialization",
        "  Shared-state score: initial state estimated on the estimation record and reused.",
        "  The 2016 paper states that this unknown state is the same on both records and",
        "  scores every test sample. The first measured outputs above are not equal, so that",
        "  shared measured level is not exact.",
        f"  Window score: official loader convention. The first {STATE_INIT_SAMPLES} test outputs",
        "  re-estimate only the initial state. Parameters stay frozen. Samples after the window",
        "  are a free run. RMSE on those samples is the benchmark figure of merit, in volts.",
        "  The test output is not fed back at later samples.",
        "",
        "Volume-balance candidates (estimation free-run)",
    ]
    for model in candidates:
        mark = "  selected" if model is volume else "          "
        lines.append(
            f"{mark}  {model.name:28s}  params {model.n_free}  RMSE {model.estimation_rmse:.4f} V"
            f"  alpha {model.alpha:.3f}"
            f"  upper-at-lip {model.upper_saturated_fraction:.3f}"
            f"  lower-at-rail {model.lower_saturated_fraction:.3f}"
        )
    lines.extend(
        [
            "  Selection: same parameter count needs a 0.01 V estimation-RMSE drop;",
            "  an extra dynamic parameter also needs a 2% relative drop. Otherwise the simpler candidate stays.",
            "",
            "Frozen volume model",
            f"  name {volume.name}",
            f"  a {volume.a:.6g}  b {volume.b:.6g}  c {volume.c:.6g}",
            f"  z(0) {volume.z0:.6g}  x2(0) {volume.x20:.6g}  offset {volume.offset:.6g}",
            f"  z_max {volume.z_max}  rail {volume.rail}  alpha {volume.alpha:.4f}"
            f"  (free fraction: {'yes' if volume.alpha_free else 'no'})",
            "  alpha is the fraction of upper-tank overflow routed into the lower tank.",
            "  0 loses the excess to the reservoir. 1 routes all of it, in the orifice scaling.",
            _fraction_note(volume),
            "  z is the latent upper level after removing the unmeasured scale. It is not a voltage.",
            f"  RK4, 16 substeps versus 64 substeps: max |difference| {step_gap:.4e} V.",
            f"  RK4 versus solve_ivp on the same discontinuous right-hand side: max |difference| {ivp_gap:.4e} V.",
            "  Reported trajectories use the 16-substep RK4 with projection onto the lip.",
            "",
            "Frozen linear baseline",
            f"  poles {linear.pole_1:.4f}, {linear.pole_2:.4f}",
            f"  d1 {linear.d1:.6g}  d2 {linear.d2:.6g}  b1 {linear.b1:.6g}  b2 {linear.b2:.6g}",
            f"  estimation state ({linear.x0:.4f}, {linear.x1:.4f})",
            f"  test-window state ({linear_state[0]:.4f}, {linear_state[1]:.4f})",
            f"  test-window volume state (z, x2) = ({volume_state[0]:.6g}, {volume_state[1]:.4f})",
            "",
            "Event rule",
            "  A rapid change is a 5-sample slope at or above the estimation-record 90th percentile,",
            f"  which is {threshold:.5f} V/s. Peaks closer than 20 samples are merged.",
            "  Timing error is the lag, from -40 s to +40 s, that best aligns an 11-sample window.",
            "  Positive lag: the prediction arrives later than the measurement. A lag on the search edge is censored.",
            "",
            "Held-out free-run error",
            _score_table(scores),
            "",
            "Primary benchmark figure of merit: RMSE after the 50-sample window, in volts.",
            "Plots: artifacts/estimation_io.png and artifacts/heldout_replay.png (shaded band is the init window).",
            "The shaded samples are not included in the window-initialization scores.",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_volume_model(volume: VolumeModel, records: Records) -> None:
    """Parameters frozen on the estimation record. Schedule comparisons load this file."""
    payload = {
        "label": "frozen_on_estimation_record",
        "measured_test_input": False,
        "name": volume.name,
        "a": volume.a,
        "b": volume.b,
        "c": volume.c,
        "z0": volume.z0,
        "x20": volume.x20,
        "z_max": volume.z_max,
        "rail": volume.rail,
        "alpha": volume.alpha,
        "alpha_free": volume.alpha_free,
        "offset": volume.offset,
        "n_free": volume.n_free,
        "estimation_rmse_V": volume.estimation_rmse,
        "ts_s": records.ts,
        "pump_voltage_min_V": float(np.min(records.u_est)),
        "pump_voltage_max_V": float(np.max(records.u_est)),
        "pump_voltage_mean_V": float(np.mean(records.u_est)),
    }
    (ARTIFACTS / "volume_model.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _fraction_note(volume: VolumeModel) -> str:
    """Say whether a free overflow fraction was actually separated from the boundary."""
    if not volume.alpha_free:
        return "  The routing fraction is fixed for this candidate."
    if volume.alpha >= 0.98 or volume.alpha <= 0.02:
        edge = 1.0 if volume.alpha >= 0.98 else 0.0
        return (
            f"  The free fraction finished at {volume.alpha:.2f}, on the boundary alpha = {edge:.0f}. "
            "The estimation record does not separate an interior split from that boundary."
        )
    return "  The free fraction finished inside (0, 1), so a partial split is supported on the estimation record."


def _score_table(scores: dict[tuple[str, str, str], Score]) -> str:
    header = f"{'model':8s} {'initialization':24s} {'scored':10s} {'RMSE V':8s} {'peak V':8s} {'|timing| s':11s} {'signed s':9s} {'events':7s} {'censored':8s}"
    rows = [header]
    for (model, init, scored), score in scores.items():
        rows.append(
            f"{model:8s} {init:24s} {scored:10s} {score.rmse_v:8.4f} {score.peak_v:8.4f} "
            f"{score.mean_abs_timing_s:11.2f} {score.mean_signed_timing_s:9.2f} {score.n_events:7d} {score.n_censored:8d}"
        )
    return "\n".join(rows)


if __name__ == "__main__":
    main()
