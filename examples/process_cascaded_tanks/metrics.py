"""Free-run scores in measured sensor volts.

The benchmark figure of merit is the root-mean-square simulation error
(Schoukens et al., 2016, eq. 4; the current loader scores it after the
initialization window). Peak error is the maximum absolute residual on the
same samples. Timing error uses the event rule declared in ``timing_error``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Frozen from the estimation record before any test score is computed.
SLOPE_PERCENTILE = 90.0
EVENT_HALF_WIDTH = 2  # samples on each side of a 5-sample slope
EVENT_MIN_SEPARATION = 20  # samples; 80 s at Ts = 4 s
TIMING_HALF_WIDTH = 5  # samples compared at each event
TIMING_MAX_LAG = 10  # samples searched, i.e. +/- 40 s


@dataclass(frozen=True)
class Score:
    rmse_v: float
    peak_v: float
    mean_abs_timing_s: float
    mean_signed_timing_s: float
    n_events: int
    n_censored: int
    n_scored: int


def rmse(y: np.ndarray, y_hat: np.ndarray) -> float:
    err = np.asarray(y_hat, dtype=float) - np.asarray(y, dtype=float)
    return float(np.sqrt(np.mean(err**2)))


def peak_abs(y: np.ndarray, y_hat: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(y_hat, dtype=float) - np.asarray(y, dtype=float))))


def slope_threshold(y_est: np.ndarray, ts: float) -> float:
    """90th percentile of the estimation-record slope. Applied unchanged to the test record."""
    return float(np.nanpercentile(_slopes(y_est, ts), SLOPE_PERCENTILE))


def check_timing_rule() -> None:
    """A pure delay of 3 samples must be reported as +12 s at Ts = 4 s."""
    ts = 4.0
    sample = np.arange(400, dtype=float)
    y = np.sin(2.0 * np.pi * sample / 100.0)
    delay = 3
    y_hat = np.sin(2.0 * np.pi * (sample - delay) / 100.0)
    threshold = float(np.nanpercentile(_slopes(y, ts), 70.0))
    scored = score_forecast(y, y_hat, ts, threshold)
    if scored.n_events < 1 or abs(scored.mean_signed_timing_s - delay * ts) > 1e-9:
        raise RuntimeError(f"timing rule failed the delay check: {scored}")


def score_forecast(y: np.ndarray, y_hat: np.ndarray, ts: float, threshold: float) -> Score:
    """Score one free run. ``y`` and ``y_hat`` are already restricted to the scored samples."""
    events = _events(y, ts, threshold)
    timing = _timing(y, y_hat, ts, events)
    return Score(
        rmse_v=rmse(y, y_hat),
        peak_v=peak_abs(y, y_hat),
        mean_abs_timing_s=timing[0],
        mean_signed_timing_s=timing[1],
        n_events=int(events.size),
        n_censored=timing[2],
        n_scored=int(y.shape[0]),
    )


def _slopes(y: np.ndarray, ts: float) -> np.ndarray:
    """Absolute slope from a 5-sample difference, in volts per second. Ends are NaN."""
    slopes = np.full(y.shape[0], np.nan)
    if y.shape[0] <= 2 * EVENT_HALF_WIDTH:
        return slopes
    span = 2 * EVENT_HALF_WIDTH
    slopes[EVENT_HALF_WIDTH:-EVENT_HALF_WIDTH] = np.abs(y[span:] - y[:-span]) / (span * ts)
    return slopes


def _events(y: np.ndarray, ts: float, threshold: float) -> np.ndarray:
    """Rapid-change indices. Keep local slope peaks at least ``EVENT_MIN_SEPARATION`` apart.

    An index is usable only when every timing lag still lies inside the scored record.
    """
    slopes = _slopes(y, ts)
    margin = TIMING_HALF_WIDTH + TIMING_MAX_LAG
    usable = np.zeros(y.shape[0], dtype=bool)
    if y.shape[0] > 2 * margin:
        usable[margin:-margin] = True
    candidates = np.flatnonzero(usable & np.isfinite(slopes) & (slopes >= threshold))
    order = candidates[np.argsort(slopes[candidates])[::-1]]
    kept: list[int] = []
    for index in order:
        if all(abs(int(index) - previous) >= EVENT_MIN_SEPARATION for previous in kept):
            kept.append(int(index))
    return np.asarray(sorted(kept), dtype=int)


def _timing(y: np.ndarray, y_hat: np.ndarray, ts: float, events: np.ndarray) -> tuple[float, float, int]:
    """Mean lag of the prediction at each measured event.

    The lag L (samples) minimizes the absolute deviation between the measured
    window and the predicted window shifted by L. Positive L means the predicted
    change arrives later than the measured change. A lag on the edge of the
    +/- TIMING_MAX_LAG search is counted as censored.
    """
    if events.size == 0:
        return float("nan"), float("nan"), 0
    lags = np.empty(events.size, dtype=float)
    censored = 0
    half = TIMING_HALF_WIDTH
    for i, center in enumerate(events):
        measured = y[center - half : center + half + 1]
        best_lag = 0
        best_err = float("inf")
        for lag in range(-TIMING_MAX_LAG, TIMING_MAX_LAG + 1):
            start = center + lag - half
            predicted = y_hat[start : start + measured.shape[0]]
            err = float(np.mean(np.abs(predicted - measured)))
            if err < best_err:
                best_err = err
                best_lag = lag
        lags[i] = best_lag * ts
        if abs(best_lag) == TIMING_MAX_LAG:
            censored += 1
    return float(np.mean(np.abs(lags))), float(np.mean(lags)), censored
