"""Signal level and SNR from repeated frames."""

import math
from pathlib import Path

import numpy as np
import pytest

from experimental_system.backends.simulation import SimulationBackend, SimulationWorld
from experimental_system.devices import YamlDeviceRegistry
from experimental_system.scientific_core.evaluation import compute_values
from experimental_system.scientific_core.signal import QUANTIZATION_VARIANCE, signal_quality
from experimental_system.storage import RunStore
from simhelpers import cmd


def test_noise_free_frames_use_quantization_floor() -> None:
    frames = np.full((4, 3), 51, dtype=np.uint8)
    q = signal_quality(frames, [0, 2])
    assert q.signal_counts == 51.0 and q.signal_level == pytest.approx(0.2)
    assert q.noise_counts == pytest.approx(math.sqrt(QUANTIZATION_VARIANCE))
    assert math.isfinite(q.snr) and q.snr == pytest.approx(51 / math.sqrt(1 / 12))


def test_known_gaussian_noise() -> None:
    rng = np.random.default_rng(0)
    frames = np.clip(np.round(100 + 5 * rng.standard_normal((4000, 2))), 0, 255)
    q = signal_quality(frames, [0, 1])
    assert q.signal_counts == pytest.approx(100, abs=0.5)
    assert q.noise_counts == pytest.approx(math.sqrt(25 + 1 / 12 + 1 / 12), rel=0.05)
    assert q.snr == pytest.approx(20, rel=0.05)


def test_only_selected_modes_count() -> None:
    frames = np.array([[200, 0], [200, 0]], dtype=np.uint8)
    assert signal_quality(frames, [0]).signal_level == pytest.approx(200 / 255)
    assert signal_quality(frames, [1]).signal_counts == 0.0


@pytest.mark.parametrize("bad", [np.zeros((1, 4)), np.zeros(4)])
def test_needs_repeated_frames(bad: np.typing.NDArray[np.float64]) -> None:
    with pytest.raises(ValueError, match="at least 2"):
        signal_quality(bad, [0])


def test_more_light_gives_higher_signal_and_snr(
    sim_registry: YamlDeviceRegistry, tmp_path: Path
) -> None:
    """Dim light (0.5 mW) vs normal light (10 mW) in the simulated Ising procedure."""
    values = {}
    for power in (0.5, 10.0):
        store = RunStore(tmp_path, f"p{power}")
        backend = SimulationBackend(sim_registry, SimulationWorld(), store)
        result = backend.execute(
            [
                cmd("sim_laser", "set_power", power=(power, "mW")),
                cmd("sim_laser", "set_emission", enabled=True),
                cmd(
                    "procedures", "run_ising_optimization", algorithm="batch_flip", n_iterations=50
                ),
            ]
        )
        values[power] = compute_values(result, store.load_array)
    dim, bright = values[0.5], values[10.0]
    assert dim["signal_level"] < 0.2 < bright["signal_level"]
    assert dim["snr"] < 10 < bright["snr"]
