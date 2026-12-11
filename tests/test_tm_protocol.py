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
