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
# complex64 or complex128 / float32 or float64: precision follows the ``dtype`` argument.
AnyComplex = npt.NDArray[Any]
AnyReal = npt.NDArray[Any]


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
    angles: AnyReal = c.astype(np.float32) if dtype is np.complex64 else c.astype(np.float64)
    phasors = np.exp(2j * np.pi * angles / PHASE_LEVELS)
    return np.column_stack((phasors, np.ones(len(c)))).astype(dtype)


# --- fit (paper_tm_review.fit) -------------------------------------------------------------

FIT_ITERATIONS = 240
SPECTRAL_ITERATIONS = 25
N_STARTS = 4  # 0: initial (or random), 1: spectral, 2..: random
PINV_RCOND = 1e-7
_TINY = 1e-8


@dataclass(frozen=True)
class FitResult:
    coefficients: AnyComplex  # (N+1, M) [control + background, output], best start per output
    validation_mse: AnyReal  # (n_starts, M) intensity MSE per start
    chosen_start: npt.NDArray[np.int64]  # (M,) index of the start kept for each output


def predict(design: AnyComplex, coefficients: AnyComplex) -> AnyReal:
    """Predicted intensity (L, M) = |A W|^2, background b included."""
    return np.asarray(np.abs(design @ coefficients) ** 2)


def iterate(
    design: AnyComplex,
    design_pinv: AnyComplex,
    amplitudes: AnyReal,
    start: AnyComplex,
    iterations: int = FIT_ITERATIONS,
) -> AnyComplex:
    """GGS-like alternating projections with |E|^1 (all outputs at once, independent).

    W <- A^+ [a * E / |E|] with E = A W; where |E| = 0 the phase factor is taken as 1.
    ``design`` (L, N+1), ``design_pinv`` (N+1, L), ``amplitudes`` a = sqrt(I) (L, M),
    ``start`` (N+1, M). No stopping rule: a fixed number of iterations, as in the lab.
    """
    c = start.copy()
    for _ in range(iterations):
        estimate = design @ c
        magnitude = np.abs(estimate)
        phase = np.divide(estimate, magnitude, out=np.ones_like(estimate), where=magnitude > 0)
        c = design_pinv @ (amplitudes * phase)
    return c


def spectral_start(
    design: AnyComplex,
    intensity: AnyReal,
    iterations: int = SPECTRAL_ITERATIONS,
) -> AnyComplex:
    """Spectral initialisation (N+1, M): power iterations of A^H diag(I / mean I) A.

    Columns are normalised every iteration and finally scaled to sqrt(mean I) per output.
    """
    mean = intensity.mean(axis=0)
    weights = intensity / np.maximum(mean, _TINY)
    adjoint = design.conj().T
    s = np.ones((design.shape[1], intensity.shape[1]), dtype=design.dtype)
    for _ in range(iterations):
        s = adjoint @ (weights * (design @ s))
        s /= np.maximum(np.linalg.norm(s, axis=0), _TINY)
    return np.asarray(s * np.sqrt(mean))


def fit(
    design: AnyComplex,
    intensity: npt.ArrayLike,
    validation_design: AnyComplex,
    validation_intensity: npt.ArrayLike,
    *,
    seed: int,
    initial: AnyComplex | None = None,
    n_starts: int = N_STARTS,
    iterations: int = FIT_ITERATIONS,
    rcond: float = PINV_RCOND,
    dtype: ComplexDType = np.complex128,
) -> FitResult:
    """Multistart fit of T and b; the start with the lowest VALIDATION MSE wins per output.

    ``design`` (L_train, N+1) and ``validation_design`` (L_val, N+1) come from ``field``;
    intensities are (L, M) in camera units (no normalisation). Starts: 0 = ``initial``
    (e.g. a lifted coarser solution) or random, 1 = spectral, 2.. = random complex Gaussian
    with columns scaled to sqrt(mean I). Random starts use ``np.random.default_rng(seed)``
    in the lab's call order. Blind masks must never be passed here.
    """
    if n_starts < 1:
        raise ValueError("n_starts must be >= 1")
    real = np.float32 if dtype is np.complex64 else np.float64
    x = np.asarray(design, dtype=dtype)
    vx = np.asarray(validation_design, dtype=dtype)
    y = np.asarray(intensity, dtype=real)
    vy = np.asarray(validation_intensity, dtype=real)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("design (L, N+1) and intensity (L, M) must have the same L")
    if vx.shape[1] != x.shape[1] or vy.shape != (vx.shape[0], y.shape[1]):
        raise ValueError("validation design/intensity do not match the training shapes")
    shape = (x.shape[1], y.shape[1])
    if initial is not None and initial.shape != shape:
        raise ValueError(f"initial must have shape {shape}")
    pinv = np.linalg.pinv(x, rcond=rcond).astype(dtype)
    amplitudes = np.sqrt(np.maximum(y, 0))
    scale = np.sqrt(y.mean(axis=0))
    rng = np.random.default_rng(seed)
    best = np.zeros(shape, dtype=dtype)
    loss = np.full(shape[1], np.inf)
    errors = []
    for k in range(n_starts):
        if k == 0 and initial is not None:
            start = np.asarray(initial, dtype=dtype)
        elif k == 1:
            start = spectral_start(x, y).astype(dtype)
        else:
            start = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)
            start *= scale / np.maximum(np.linalg.norm(start, axis=0), _TINY)
        c = iterate(x, pinv, amplitudes, start, iterations)
        err = np.mean((predict(vx, c) - vy) ** 2, axis=0)
        better = err < loss  # strict: on a tie the earlier start is kept
        best[:, better] = c[:, better]
        loss = np.minimum(loss, err)
        errors.append(err)
    mse = np.asarray(errors)
    return FitResult(coefficients=best, validation_mse=mse, chosen_start=np.argmin(mse, axis=0))
