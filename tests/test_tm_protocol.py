"""Lab TM protocol (scientific_core.tm_protocol) on synthetic data, no lab files needed."""

import numpy as np
import pytest

from experimental_system.scientific_core import tm_protocol as tp

SMALL = tp.SplitCounts(train=40, validation=10, blind_full=12, blind_half=12)


# --- model and splits ----------------------------------------------------------------------


def test_split_counts_slices_are_contiguous() -> None:
    s = tp.SQUARE_COUNTS.slices()
    assert s == {
        "train": slice(0, 768),
        "validation": slice(768, 896),
        "blind_full": slice(896, 1088),
        "blind_half": slice(1088, 1280),
    }
    assert tp.SQUARE_COUNTS.total == 1280 and tp.FINE_COUNTS.total == 3840
    with pytest.raises(ValueError, match="at least one mask"):
        tp.SplitCounts(train=10, validation=0, blind_full=1, blind_half=1)


def test_split_codes_ranges_and_determinism() -> None:
    codes = tp.split_codes(np.random.default_rng(7), 16, tp.SQUARE_COUNTS)
    again = tp.split_codes(np.random.default_rng(7), 16, tp.SQUARE_COUNTS)
    assert codes.shape == (1280, 16) and codes.dtype == np.uint8
    assert np.array_equal(codes, again)
    s = tp.SQUARE_COUNTS.slices()
    assert codes[: s["blind_half"].start].max() > 127  # full range before blind_half
    assert codes[s["blind_half"]].max() <= 127  # half range in blind_half


def test_field_is_phasors_plus_background_column() -> None:
    codes = np.array([[0, 64], [128, 192]], dtype=np.uint8)
    x = tp.field(codes)
    assert x.shape == (2, 3) and x.dtype == np.complex128
    np.testing.assert_allclose(x[:, :2], [[1, 1j], [-1, -1j]], atol=1e-12)
    np.testing.assert_array_equal(x[:, 2], [1, 1])
    assert tp.field(codes, np.complex64).dtype == np.complex64
    with pytest.raises(ValueError, match="0..255"):
        tp.field(np.array([[256]]))
    with pytest.raises(ValueError, match="shape"):
        tp.field(np.array([1, 2]))


# --- fit -----------------------------------------------------------------------------------


def _synthetic(
    n: int = 6, m: int = 5, counts: tp.SplitCounts = SMALL, background: float = 0.5, seed: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Codes, true coefficients (N+1, M) in lab axes, noiseless intensities (L, M)."""
    rng = np.random.default_rng(seed)
    codes = tp.split_codes(rng, n, counts)
    t = (rng.standard_normal((n, m)) + 1j * rng.standard_normal((n, m))) / np.sqrt(2 * n)
    b = background * (rng.standard_normal(m) + 1j * rng.standard_normal(m)) / np.sqrt(2)
    coefficients = np.vstack((t, b))
    return codes, coefficients, tp.predict(tp.field(codes), coefficients)


def _column_correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """|<a_j, b_j>| / (|a_j| |b_j|) per output column: invariant to the column phase."""
    inner = np.abs(np.sum(np.conj(a) * b, axis=0))
    return np.asarray(inner / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)))


def test_fit_recovers_t_and_b_up_to_column_phase() -> None:
    codes, truth, intensity = _synthetic()
    x = tp.field(codes)
    s = SMALL.slices()
    result = tp.fit(
        x[s["train"]], intensity[s["train"]], x[s["validation"]], intensity[s["validation"]], seed=1
    )
    assert result.coefficients.shape == truth.shape
    assert result.validation_mse.shape == (tp.N_STARTS, truth.shape[1])
    assert _column_correlation(result.coefficients, truth).min() > 0.999
    np.testing.assert_allclose(  # blind masks were never used, still predicted
        tp.predict(x[s["blind_full"]], result.coefficients),
        intensity[s["blind_full"]],
        rtol=1e-3,
        atol=1e-6,
    )


def test_fit_picks_the_lowest_validation_error_per_output() -> None:
    codes, _, intensity = _synthetic(seed=4)
    x = tp.field(codes)
    s = SMALL.slices()
    args = (x[s["train"]], intensity[s["train"]], x[s["validation"]], intensity[s["validation"]])
    result = tp.fit(*args, seed=2)
    np.testing.assert_array_equal(result.chosen_start, result.validation_mse.argmin(axis=0))
    best = result.validation_mse.min(axis=0)
    own = np.mean((tp.predict(x[s["validation"]], result.coefficients) - args[3]) ** 2, axis=0)
    np.testing.assert_allclose(own, best, rtol=1e-9, atol=1e-15)
    again = tp.fit(*args, seed=2)
    np.testing.assert_array_equal(again.coefficients, result.coefficients)  # deterministic


def test_fit_initial_start_and_dtype() -> None:
    codes, truth, intensity = _synthetic()
    x = tp.field(codes)
    s = SMALL.slices()
    args = (x[s["train"]], intensity[s["train"]], x[s["validation"]], intensity[s["validation"]])
    lifted = tp.fit(*args, seed=0, initial=truth, n_starts=1, iterations=1)
    assert _column_correlation(lifted.coefficients, truth).min() > 0.999  # truth is a fixed point
    single = tp.fit(*args, seed=0, dtype=np.complex64)
    assert single.coefficients.dtype == np.complex64
    with pytest.raises(ValueError, match="initial must have shape"):
        tp.fit(*args, seed=0, initial=truth[:-1])
    with pytest.raises(ValueError, match="same L"):
        tp.fit(x[:5], intensity[:4], *args[2:], seed=0)


def test_spectral_start_shape_and_scale() -> None:
    codes, _, intensity = _synthetic()
    x = tp.field(codes)
    s = tp.spectral_start(x, intensity)
    assert s.shape == (x.shape[1], intensity.shape[1])
    np.testing.assert_allclose(np.linalg.norm(s, axis=0), np.sqrt(intensity.mean(axis=0)))
