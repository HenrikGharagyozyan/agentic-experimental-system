"""The partner lab's TM retrieval protocol (GGS-like fit with a coherent background b).

Reference: the lab's ``paper_tm_review.fit`` / ``evaluate`` and ``paper_tm_acquire``
(read-only, never imported), described in ``docs/lab/TM_PROTOCOL_NOTES.md``.

Axes follow the LAB convention throughout this module (not the M x N convention of
``transmission`` / ``phase_retrieval``):

- ``codes``         (L, N)    uint8 phase codes, [mask, control]; phase = 2 pi c / 256;
- ``design``        (L, N+1)  [mask, control + background column of ones];
- ``intensity``     (L, M)    measured intensity, [mask, output] (camera DN in the lab);
- ``coefficients``  (N+1, M)  [control + background, output]: rows 0..N-1 are T
                              (input x output), row N is the coherent background b;
- ``power``         (M, N)    [output (detector), control].

Our M x N transmission matrix is ``coefficients[:N].T``. Every output column of
``coefficients`` is known only up to its own global phase (intensity-only data).
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

PHASE_LEVELS = 256  # uint8 codes c -> phase 2 pi c / 256
HALF_CODE_RANGE = 128  # blind_half draws codes from 0..127 only

ComplexDType = type[np.complex64] | type[np.complex128]
CodesArray = npt.NDArray[np.uint8]
AnyComplex = npt.NDArray[np.complexfloating[Any, Any]]


@dataclass(frozen=True)
class SplitCounts:
    """Number of masks per subset, in acquisition order: train, validation, two blinds."""

    train: int
    validation: int
    blind_full: int
    blind_half: int

    def __post_init__(self) -> None:
        if min(self.train, self.validation, self.blind_full, self.blind_half) < 1:
            raise ValueError("every subset needs at least one mask")

    @property
    def total(self) -> int:
        return self.train + self.validation + self.blind_full + self.blind_half

    def slices(self) -> dict[str, slice]:
        """Half-open mask ranges: train, validation, blind_full, blind_half."""
        bounds = np.cumsum([0, self.train, self.validation, self.blind_full, self.blind_half])
        names = ("train", "validation", "blind_full", "blind_half")
        return {name: slice(int(bounds[i]), int(bounds[i + 1])) for i, name in enumerate(names)}


# Lab split sizes (paper_tm_acquire.COUNTS): N = 16 (square) or 32 (grouped), and N = 400.
SQUARE_COUNTS = SplitCounts(train=768, validation=128, blind_full=192, blind_half=192)
FINE_COUNTS = SplitCounts(train=3072, validation=256, blind_full=256, blind_half=256)


def split_codes(rng: np.random.Generator, n_controls: int, counts: SplitCounts) -> CodesArray:
    """Fresh random codes (counts.total, n_controls) in acquisition order.

    train / validation / blind_full use codes 0..255, blind_half only 0..127 (half of the
    phase range: tests generalisation outside the training distribution). The order of
    ``rng`` calls is the lab's, so the same seed gives the same codes.
    """
    if n_controls < 1:
        raise ValueError("n_controls must be >= 1")
    sizes = (counts.train, counts.validation, counts.blind_full, counts.blind_half)
    parts = [
        # dtype=uint8 is part of the lab's call: it changes the random stream.
        rng.integers(
            0, HALF_CODE_RANGE if i == 3 else PHASE_LEVELS, (size, n_controls), dtype=np.uint8
        )
        for i, size in enumerate(sizes)
    ]
    return np.concatenate(parts)


def field(codes: npt.ArrayLike, dtype: ComplexDType = np.complex128) -> AnyComplex:
    """Design matrix (L, N+1): [exp(2 pi i c / 256) per control, 1 for the background b]."""
    c = np.asarray(codes)
    if c.ndim != 2:
        raise ValueError("codes must have shape (masks, controls)")
    if c.size and (c.min() < 0 or c.max() >= PHASE_LEVELS):
        raise ValueError("codes must lie in 0..255")
    # The lab computes in float32/complex64; complex128 is our default precision.
    angles: npt.NDArray[np.floating[Any]] = (
        c.astype(np.float32) if dtype is np.complex64 else c.astype(np.float64)
    )
    phasors = np.exp(2j * np.pi * angles / PHASE_LEVELS)
    return np.column_stack((phasors, np.ones(len(c)))).astype(dtype)
