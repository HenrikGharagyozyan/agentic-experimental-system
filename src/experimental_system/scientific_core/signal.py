"""Signal quality of camera measurements from repeated frames of one mask.

With K frames of the same SLM mask, the frame-to-frame scatter of each pixel is the
measurement noise (read + shot noise), whatever its origin - this works on hardware too.

    signal = mean over modes of the per-mode mean counts
    noise  = sqrt(mean over modes of the per-mode variance + 1/12)
    snr    = signal / noise          (Huang et al. 2021: mean intensity / std of the noise)
    signal_level = signal / 255      (fraction of the 8-bit range actually used)

The 1/12 term is the variance of 8-bit quantization (uniform rounding error of one
count); it keeps the SNR finite for noise-free simulations.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from experimental_system.scientific_core.optics import CAMERA_MAX_COUNTS

QUANTIZATION_VARIANCE = 1.0 / 12.0


@dataclass(frozen=True)
class SignalQuality:
    signal_counts: float
    noise_counts: float
    snr: float
    signal_level: float


def signal_quality(
    frames: npt.NDArray[np.generic], modes: Sequence[int] | npt.NDArray[np.integer]
) -> SignalQuality:
    """Signal, noise and SNR of ``frames`` (K x M counts, K >= 2) at the given modes."""
    data = np.asarray(frames, dtype=np.float64)
    if data.ndim != 2 or data.shape[0] < 2:
        raise ValueError(f"need at least 2 repeated frames (K x M), got shape {data.shape}")
    selected = data[:, np.asarray(modes, dtype=np.int64)]
    if selected.shape[1] == 0:
        raise ValueError("no modes selected for the signal estimate")
    signal = float(selected.mean(axis=0).mean())
    noise = float(np.sqrt(selected.var(axis=0, ddof=1).mean() + QUANTIZATION_VARIANCE))
    return SignalQuality(
        signal_counts=signal,
        noise_counts=noise,
        snr=signal / noise,
        signal_level=signal / CAMERA_MAX_COUNTS,
    )
