"""Level 3: the lab protocol on synthetic data at lab sizes, next to our GGS 2-1.

Lab sizes (square_tm): N = M = 16, splits 768/128/192/192. Ground truth T (M, N) has unit
mean intensity per mode, plus a coherent background b (M,) in the same units. The noisy
variant goes through our 8-bit camera model and averages 27 frames per mask, as the lab
averages 3 repeats x 9 window pixels (raw_pixels.mean(axis=(1, 3))). Its default scale is
25 counts mean, where saturation is negligible; at 44 counts (the lab's 3 V point) the
brightest speckles clip at 255 and the residual flags catch them.

Both algorithms see the same train masks and intensities. Everything is compared up to the
per-output phase (rows of T in our axes): row_correlations for T, blind mean r for
predictions. The numbers for DEVLOG come from scripts/tm_protocol_report.py.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from experimental_system.scientific_core import metrics, optics, transmission
from experimental_system.scientific_core import phase_retrieval as pr
from experimental_system.scientific_core import tm_protocol as tp

N = M = 16
COUNTS = tp.SQUARE_COUNTS
SPLIT = COUNTS.slices()
QUIET_COUNTS = 25.0  # mean counts without noticeable saturation
LAB_3V_COUNTS = 44.0  # observed mean of the lab's 3 V point
FRAMES_AVERAGED = 27  # lab: 3 repeats x 9 window pixels

Array = npt.NDArray[Any]


@dataclass
class Synthetic:
    tm: Array  # (M, N), our axes
    background: Array  # (M,)
    design: Array  # (L, N + 1), lab axes
    intensity: Array  # (L, M)
    saturated: Array  # (L, M) bool: any averaged frame hit 255


@dataclass
class Outcome:
    tm_correlation: float  # mean over outputs, gauge invariant
    blind_r: float  # worst of blind_full / blind_half mean r
    joint_gate: bool  # passed on both blind sets


def _synthetic(
    background_amplitude: float, noisy: bool, mean_counts: float = QUIET_COUNTS
) -> Synthetic:
    rng = np.random.default_rng(7)
    tm = transmission.circular_gaussian((M, N), rng) / np.sqrt(N)
    background = background_amplitude * transmission.circular_gaussian((M, 1), rng)[:, 0]
    design = tp.field(tp.split_codes(np.random.default_rng(11), N, COUNTS))
    light = np.abs(design[:, :N] @ tm.T + background) ** 2
    saturated = np.zeros(light.shape, dtype=bool)
    if noisy:
        camera = optics.CameraModel()
        power = mean_counts / float(light.mean()) / camera.gain  # exposure 1 ms
        noise = np.random.default_rng(3)
        frames = np.stack(
            [camera.capture(light, power, 1.0, noise) for _ in range(FRAMES_AVERAGED)]
        )
        saturated = (frames >= optics.CAMERA_MAX_COUNTS).any(axis=0)
        light = frames.mean(axis=0, dtype=np.float64)
    return Synthetic(tm, background, design, np.asarray(light, dtype=np.float64), saturated)


def _outcome(data: Synthetic, estimate: Array, predict: Callable[[slice], Array]) -> Outcome:
    train = data.intensity[SPLIT["train"]]
    blinds = [
        tp.blind_quality(data.intensity[SPLIT[name]], predict(SPLIT[name]), train)
        for name in ("blind_full", "blind_half")
    ]
    return Outcome(
        tm_correlation=float(metrics.row_correlations(estimate, data.tm).mean()),
        blind_r=min(q.mean_r for q in blinds),
        joint_gate=all(q.joint_gate for q in blinds),
    )


def _lab(data: Synthetic) -> tuple[Outcome, Array]:
    tr, va = SPLIT["train"], SPLIT["validation"]
    result = tp.fit(
        data.design[tr], data.intensity[tr], data.design[va], data.intensity[va], seed=5
    )
    coefficients = result.coefficients
    outcome = _outcome(data, coefficients[:N].T, lambda s: tp.predict(data.design[s], coefficients))
    return outcome, coefficients


@cache
def _case(background_amplitude: float, noisy: bool) -> tuple[Synthetic, Outcome, Array]:
    """Data + lab fit, shared across tests (one fit at N = 16 takes ~0.3 s)."""
    data = _synthetic(background_amplitude, noisy)
    return (data, *_lab(data))


def _ggs(data: Synthetic) -> Outcome:
    tr = SPLIT["train"]
    probes = data.design[:, :N]
    result = pr.generalized_gs(
        probes[tr],
        np.sqrt(data.intensity[tr]),
        algorithm="ggs_2_1",
        rng=np.random.default_rng(5),
    )
    return _outcome(data, result.tm, lambda s: np.abs(probes[s] @ result.tm.T) ** 2)


@pytest.mark.parametrize("noisy", [False, True], ids=["noiseless", "camera"])
@pytest.mark.parametrize("amplitude", [0.0, 0.5, 1.0])
def test_lab_fit_recovers_t_and_b_up_to_output_phase(amplitude: float, noisy: bool) -> None:
    data, outcome, coefficients = _case(amplitude, noisy)
    floor = 0.99 if noisy else 0.9999
    assert outcome.tm_correlation > floor
    assert outcome.blind_r > (0.99 if noisy else 0.9999)
    assert outcome.joint_gate
    if amplitude > 0:
        # T and b share each output's phase: compare the augmented rows [T_m, b_m].
        truth = np.column_stack([data.tm, data.background])
        assert metrics.row_correlations(coefficients.T, truth).mean() > floor


@pytest.mark.parametrize("noisy", [False, True], ids=["noiseless", "camera"])
def test_ggs_matches_lab_fit_without_background(noisy: bool) -> None:
    data, lab, _ = _case(0.0, noisy)
    ggs = _ggs(data)
    assert ggs.tm_correlation == pytest.approx(lab.tm_correlation, abs=1e-3)
    assert ggs.blind_r == pytest.approx(lab.blind_r, abs=1e-3)


def test_ggs_degrades_with_background_and_lab_fit_does_not() -> None:
    """GGS has no b term: with |b| ~ |T x| it cannot fit the data; the lab model can."""
    data, lab, _ = _case(1.0, True)
    ggs = _ggs(data)
    assert lab.joint_gate
    assert not ggs.joint_gate
    assert ggs.blind_r < lab.blind_r - 0.2
    assert ggs.tm_correlation < lab.tm_correlation - 0.1


def test_flags_catch_saturation_that_correlation_misses() -> None:
    """At the lab's 3 V brightness the brightest speckles clip at 255: r stays ~1, but the
    large-residual flags fire exactly on clipped samples, and the joint gate fails."""
    data = _synthetic(0.0, noisy=True, mean_counts=LAB_3V_COUNTS)
    tr, va = SPLIT["train"], SPLIT["validation"]
    coefficients = tp.fit(
        data.design[tr], data.intensity[tr], data.design[va], data.intensity[va], seed=5
    ).coefficients
    blinds = [SPLIT["blind_full"], SPLIT["blind_half"]]
    quality = [
        tp.blind_quality(
            data.intensity[s], tp.predict(data.design[s], coefficients), data.intensity[tr]
        )
        for s in blinds
    ]
    assert all(q.correlation_gate for q in quality)
    assert not all(q.joint_gate for q in quality)
    for q, s in zip(quality, blinds, strict=True):
        assert not (q.flags & ~data.saturated[s]).any()  # no flag without saturation
    assert sum(int(q.flags.sum()) for q in quality) > 0
