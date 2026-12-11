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


# --- blind quality and acceptance gates (paper_tm_review.evaluate) --------------------------

GATE_R = 0.90  # per-output Pearson r threshold
GATE_FRACTION = 0.90  # required mean r and fraction of good outputs
FLAG_SIGMAS = 6.0  # robust sigmas
FLAG_SPAN_FRACTION = 0.15  # of the train P95 - P5 intensity span
FLAG_MIN = 3.0  # absolute floor, in intensity units (camera DN in the lab)
_MAD_TO_SIGMA = 1.4826


def pearson_columns(a: npt.ArrayLike, b: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Pearson r per column of two (L, M) arrays (0 for a constant column)."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    denominator = np.sqrt((x * x).sum(axis=0) * (y * y).sum(axis=0))
    return np.asarray((x * y).sum(axis=0) / np.maximum(denominator, 1e-20))


def large_residual_flags(
    measured: npt.ArrayLike, predicted: npt.ArrayLike, train_intensity: npt.ArrayLike
) -> npt.NDArray[np.bool_]:
    """(L, M) True where |res - median(res)| exceeds the per-output limit.

    res = predicted - measured; limit = max(6 * 1.4826 * MAD(res), 15% of the train
    P95 - P5 intensity span, 3 intensity units). A screening rule, not a test.
    """
    residual = np.asarray(predicted, dtype=np.float64) - np.asarray(measured, dtype=np.float64)
    centre = np.median(residual, axis=0)
    sigma = _MAD_TO_SIGMA * np.median(np.abs(residual - centre), axis=0)
    train = np.asarray(train_intensity, dtype=np.float64)
    span = np.quantile(train, 0.95, axis=0) - np.quantile(train, 0.05, axis=0)
    limit = np.maximum.reduce(
        (FLAG_SIGMAS * sigma, FLAG_SPAN_FRACTION * span, np.full(len(span), FLAG_MIN))
    )
    return np.asarray(np.abs(residual - centre) > limit)


@dataclass(frozen=True)
class BlindQuality:
    """Quality of a fit on ONE blind subset (the lab judges blind_full and blind_half apart)."""

    r: npt.NDArray[np.float64]  # (M,) Pearson r of measured vs predicted intensity
    flags: npt.NDArray[np.bool_]  # (L_blind, M) large-residual flags
    rmse: npt.NDArray[np.float64]  # (M,) intensity units
    mean_r: float
    fraction_r90: float  # outputs with r >= 0.90
    fraction_joint_pass: float  # outputs with r >= 0.90 and no flagged residual
    flagged_outputs: int
    correlation_gate: bool  # mean r >= 0.90 and fraction_r90 >= 0.90
    joint_gate: bool  # mean r >= 0.90 and fraction_joint_pass >= 0.90


def blind_quality(
    measured: npt.ArrayLike, predicted: npt.ArrayLike, train_intensity: npt.ArrayLike
) -> BlindQuality:
    """Per-output r, residual flags and both acceptance gates for one blind subset (L, M)."""
    obs = np.asarray(measured, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    if obs.shape != pred.shape or obs.ndim != 2:
        raise ValueError("measured and predicted must have the same (L, M) shape")
    r = pearson_columns(obs, pred)
    flags = large_residual_flags(obs, pred, train_intensity)
    good = (r >= GATE_R) & ~flags.any(axis=0)
    mean_r = float(r.mean())
    fraction_r90 = float((r >= GATE_R).mean())
    fraction_good = float(good.mean())
    return BlindQuality(
        r=r,
        flags=flags,
        rmse=np.sqrt(np.mean((obs - pred) ** 2, axis=0)),
        mean_r=mean_r,
        fraction_r90=fraction_r90,
        fraction_joint_pass=fraction_good,
        flagged_outputs=int(flags.any(axis=0).sum()),
        correlation_gate=mean_r >= GATE_R and fraction_r90 >= GATE_FRACTION,
        joint_gate=mean_r >= GATE_R and fraction_good >= GATE_FRACTION,
    )


# --- locality ------------------------------------------------------------------------------


def coupling_power(coefficients: AnyComplex) -> npt.NDArray[np.float64]:
    """Normalised coupling power (M, N) = [output (detector), control].

    |T|^2 transposed to output x control and normalised to sum 1 over the controls of each
    output; the background row b is excluded. Invariant to the per-output phase.
    """
    t = np.asarray(coefficients)[:-1]
    power = np.abs(t.T).astype(np.float64) ** 2
    return np.asarray(power / np.maximum(power.sum(axis=1, keepdims=True), 1e-12))


def local_power(
    power: npt.ArrayLike, own_control: npt.ArrayLike | None = None
) -> npt.NDArray[np.float64]:
    """(M,) share of each output's power that comes from its own control.

    ``own_control[j]`` is the control facing output j; by default j itself (the lab's
    "square" geometry: diag(power)). Its mean is the diagonal power fraction D (TMDP);
    1/N means no locality, 1 means fully local.
    """
    p = np.asarray(power, dtype=np.float64)
    own = np.arange(p.shape[0]) if own_control is None else np.asarray(own_control)
    if own.shape != (p.shape[0],) or own.min() < 0 or own.max() >= p.shape[1]:
        raise ValueError("own_control must give one valid control index per output")
    return np.asarray(p[np.arange(p.shape[0]), own])
