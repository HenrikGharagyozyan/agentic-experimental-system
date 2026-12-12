"""Stability of the cell's response and voltage-series summaries (LC cell procedures).

A fixed reference mask is shown while the camera records frames; if the medium still moves
(the cell has not settled after a voltage change, or drifts), the speckle decorrelates.
The lab judges this by the Pearson r of frames (card lcc_settling_and_history):
r of each frame vs the first and vs the previous one. Pure functions, no I/O.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from experimental_system.scientific_core.types import FloatArray


def pearson(a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    """Pearson r of two frames over pixels (0 when either frame is constant)."""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.shape != y.shape:
        raise ValueError(f"frames differ in shape: {x.shape} vs {y.shape}")
    x = x - x.mean()
    y = y - y.mean()
    denominator = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum()) / denominator if denominator > 0 else 0.0


def frame_correlations(frames: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    """r of every frame vs the first (K,) and of consecutive frames (K - 1,)."""
    f = np.asarray(frames, dtype=np.float64)
    if f.ndim != 2 or len(f) < 2:
        raise ValueError("need at least two frames of shape (K, M)")
    to_first = np.array([pearson(f[0], frame) for frame in f])
    to_previous = np.array([pearson(a, b) for a, b in zip(f[:-1], f[1:], strict=True)])
    return to_first, to_previous


@dataclass(frozen=True)
class Stability:
    stability_r: float  # r(last frame, first frame): all motion during the record
    stability_r_previous: float  # mean r of consecutive frames: repeatability ceiling
    stability_r_tail: float  # r(last frame, first frame of the settle window)
    settled: bool  # stability_r_tail >= r_settled
    brightness_change: float  # mean(last) / mean(first) - 1


def stability(
    frames: npt.ArrayLike,
    r_settled: float,
    times: npt.ArrayLike | None = None,
    settle_window: float | None = None,
) -> Stability:
    """Stability of one fixed-mask record (K, M).

    Without a settle window the whole record decides (qualify_cell: the record starts
    after the dwell). With ``times`` (K,) and ``settle_window`` seconds only the end of
    the record decides (voltage_history: the record starts at the voltage change, so its
    first frames move by design).
    """
    f = np.asarray(frames, dtype=np.float64)
    to_first, to_previous = frame_correlations(f)
    start = 0
    if settle_window is not None:
        if times is None:
            raise ValueError("settle_window needs the frame times")
        start = window_start(times, settle_window, len(f))
    tail = pearson(f[start], f[-1])
    first_mean = float(f[0].mean())
    change = float(f[-1].mean()) / first_mean - 1.0 if first_mean > 0 else 0.0
    return Stability(
        float(to_first[-1]), float(to_previous.mean()), tail, tail >= r_settled, change
    )


def window_start(times: npt.ArrayLike, settle_window: float, n_frames: int) -> int:
    """Index of the first frame of the last ``settle_window`` seconds (>= 2 frames left)."""
    t = np.asarray(times, dtype=np.float64)
    if t.shape != (n_frames,):
        raise ValueError("times must have one entry per frame")
    start = int(np.searchsorted(t, t[-1] - settle_window - 1e-9))
    return min(start, n_frames - 2)


def history_correlation(frames_a: npt.ArrayLike, frames_b: npt.ArrayLike) -> tuple[float, float]:
    """r between two histories at one voltage: (first vs first frame, last vs last)."""
    a = np.asarray(frames_a, dtype=np.float64)
    b = np.asarray(frames_b, dtype=np.float64)
    return pearson(a[0], b[0]), pearson(a[-1], b[-1])


def hysteresis_gap(
    voltages: Sequence[float],
    approach: Sequence[int],
    locality: Sequence[float],
    trusted: Sequence[bool],
) -> float | None:
    """Mean |D(up) - D(down)| over voltages measured both ways with trusted points.

    approach: +1 reached from below (up), -1 from above (down). Voltages are matched to
    1 mV. None when no voltage has a trusted point in both directions.
    """
    if not len(voltages) == len(approach) == len(locality) == len(trusted):
        raise ValueError("voltages, approach, locality and trusted differ in length")
    up: dict[int, list[float]] = {}
    down: dict[int, list[float]] = {}
    for v, a, d, ok in zip(voltages, approach, locality, trusted, strict=True):
        if ok:
            (up if a > 0 else down).setdefault(round(v * 1000), []).append(d)
    gaps = [abs(np.mean(up[k]) - np.mean(down[k])) for k in up.keys() & down.keys()]
    return float(np.mean(gaps)) if gaps else None
