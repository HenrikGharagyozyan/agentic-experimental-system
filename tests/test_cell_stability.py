"""Fixed-mask stability, cross-history r and the hysteresis gap (pure functions)."""

import numpy as np
import pytest

from experimental_system.scientific_core import cell_stability as cs


def test_pearson() -> None:
    a = np.array([1.0, 2.0, 3.0, 4.0])
    assert cs.pearson(a, 2 * a + 1) == pytest.approx(1.0)
    assert cs.pearson(a, -a) == pytest.approx(-1.0)
    assert cs.pearson(a, np.ones(4)) == 0.0  # constant frame
    with pytest.raises(ValueError):
        cs.pearson(a, a[:3])


def _drifting_frames(n_frames: int, step: float, rng: np.random.Generator) -> np.ndarray:
    """Frames whose pattern moves by ``step`` per frame (AR(1) mixing of fresh noise)."""
    base = rng.exponential(size=200)
    frames = [base]
    for _ in range(n_frames - 1):
        frames.append(np.sqrt(1 - step) * frames[-1] + np.sqrt(step) * rng.exponential(size=200))
    return np.stack(frames)


def test_frame_correlations_and_stability() -> None:
    rng = np.random.default_rng(0)
    static = np.repeat(rng.exponential(size=(1, 200)), 10, axis=0)
    st = cs.stability(static, r_settled=0.9)
    assert st.stability_r == pytest.approx(1.0) and st.settled
    assert st.brightness_change == pytest.approx(0.0)
    moving = _drifting_frames(30, 0.1, rng)
    to_first, to_previous = cs.frame_correlations(moving)
    assert to_first[0] == pytest.approx(1.0) and to_first[-1] < 0.3
    assert to_previous.mean() > 0.85  # each step is small
    assert not cs.stability(moving, r_settled=0.9).settled
    with pytest.raises(ValueError):
        cs.frame_correlations(moving[:1])


def test_settle_window_judges_only_the_end() -> None:
    """Moving at first, then still: settled by the tail, not by the whole record."""
    rng = np.random.default_rng(1)
    moving = _drifting_frames(20, 0.3, rng)
    still = np.repeat(moving[-1:], 20, axis=0)
    frames = np.concatenate([moving, still])
    times = np.arange(len(frames), dtype=float)
    whole = cs.stability(frames, 0.9)
    tail = cs.stability(frames, 0.9, times, settle_window=10.0)
    assert not whole.settled and tail.settled
    assert tail.stability_r == whole.stability_r  # all motion since the start
    assert tail.stability_r_tail == pytest.approx(1.0)
    with pytest.raises(ValueError):
        cs.stability(frames, 0.9, settle_window=10.0)  # no times


def test_history_correlation() -> None:
    rng = np.random.default_rng(2)
    a = _drifting_frames(5, 0.05, rng)
    assert cs.history_correlation(a, a) == pytest.approx((1.0, 1.0))
    b = rng.exponential(size=a.shape)
    start, end = cs.history_correlation(a, b)
    assert abs(start) < 0.3 and abs(end) < 0.3


def test_hysteresis_gap_uses_trusted_pairs_only() -> None:
    voltages = [1.0, 2.0, 3.0, 2.0, 1.0]
    approach = [1, 1, 1, -1, -1]
    locality = [0.10, 0.30, 0.40, 0.20, 0.15]
    trusted = [True, True, True, True, False]
    # only 2 Vpp has trusted points both ways: |0.30 - 0.20|
    assert cs.hysteresis_gap(voltages, approach, locality, trusted) == pytest.approx(0.10)
    assert cs.hysteresis_gap(voltages, approach, locality, [True] * 5) == pytest.approx(0.075)
    assert cs.hysteresis_gap([1.0, 2.0], [1, 1], [0.1, 0.2], [True, True]) is None
    with pytest.raises(ValueError):
        cs.hysteresis_gap([1.0], [1, -1], [0.1], [True])


def test_window_start() -> None:
    times = np.arange(0.0, 10.5, 0.5)  # 0 .. 10 s
    assert cs.window_start(times, 2.0, len(times)) == 16  # frames at 8.0 .. 10.0 s
    assert cs.window_start(times, 100.0, len(times)) == 0
    assert cs.window_start(times, 0.0, len(times)) == len(times) - 2  # at least two frames
    with pytest.raises(ValueError, match="one entry per frame"):
        cs.window_start(times, 2.0, len(times) + 1)
