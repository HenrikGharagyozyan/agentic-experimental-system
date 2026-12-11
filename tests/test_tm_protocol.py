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


# --- blind quality and gates ---------------------------------------------------------------


def test_pearson_columns() -> None:
    a = np.array([[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]])
    r = tp.pearson_columns(a, np.array([[2.0, 5.0], [4.0, 3.0], [6.0, 1.0]]))
    np.testing.assert_allclose(r, [1.0, 0.0])  # constant column -> 0, no division error


def test_large_residual_flags_use_the_maximum_of_three_limits() -> None:
    rng = np.random.default_rng(0)
    measured = 100 + rng.normal(0, 1, (200, 2))
    predicted = measured + rng.normal(0, 0.1, (200, 2))
    predicted[5, 0] += 4.0  # above the 3-unit floor (span and MAD are small here)
    predicted[6, 1] += 2.0  # below the floor: not flagged
    train = np.tile([[0.0, 0.0]], (100, 1))
    flags = tp.large_residual_flags(measured, predicted, train)
    assert flags[5, 0] and not flags[6, 1] and flags.sum() == 1
    wide = np.column_stack((np.linspace(0, 100, 100), np.linspace(0, 100, 100)))
    assert not tp.large_residual_flags(measured, predicted, wide).any()  # 15% of span = 13.5


def test_blind_quality_gates() -> None:
    rng = np.random.default_rng(1)
    measured = rng.uniform(10, 200, (300, 10))
    train = measured[:100]
    perfect = tp.blind_quality(measured, measured + rng.normal(0, 0.5, measured.shape), train)
    assert perfect.mean_r > 0.99 and perfect.correlation_gate and perfect.joint_gate
    assert perfect.fraction_r90 == 1.0 and perfect.flagged_outputs == 0

    noisy = measured.copy()
    noisy[:, 0] = rng.uniform(10, 200, 300)  # one output unpredictable: 9/10 = 0.9 still ok
    one_bad = tp.blind_quality(measured, noisy, train)
    assert one_bad.fraction_r90 == 0.9 and one_bad.correlation_gate == (one_bad.mean_r >= 0.9)

    outliers = measured + rng.normal(0, 0.5, measured.shape)
    outliers[0, :2] += 60.0  # one large residual in two outputs (limit ~ 0.15 * span ~ 26)
    flagged = tp.blind_quality(measured, outliers, train)
    assert flagged.correlation_gate and flagged.flagged_outputs == 2
    assert flagged.fraction_joint_pass == 0.8 and not flagged.joint_gate

    with pytest.raises(ValueError, match="same"):
        tp.blind_quality(measured, measured[:, :3], train)


# --- locality ------------------------------------------------------------------------------


def test_coupling_power_is_normalised_and_phase_invariant() -> None:
    _, coefficients, _ = _synthetic(n=4, m=4)
    power = tp.coupling_power(coefficients)
    assert power.shape == (4, 4)
    np.testing.assert_allclose(power.sum(axis=1), 1.0)
    rotated = coefficients * np.exp(1j * np.array([0.3, 1.0, -2.0, 0.7]))[None, :]
    np.testing.assert_allclose(tp.coupling_power(rotated), power)
    b_only = coefficients.copy()
    b_only[-1] *= 100  # the background row does not enter
    np.testing.assert_allclose(tp.coupling_power(b_only), power)


def test_local_power_diagonal_and_mapping() -> None:
    uniform = np.full((4, 4), 0.25)
    np.testing.assert_allclose(tp.local_power(uniform), 0.25)  # 1/N: no locality
    local = np.eye(3)
    np.testing.assert_allclose(tp.local_power(local), 1.0)
    np.testing.assert_allclose(tp.local_power(local, [1, 2, 0]), 0.0)
    with pytest.raises(ValueError, match="own_control"):
        tp.local_power(local, [0, 1])
