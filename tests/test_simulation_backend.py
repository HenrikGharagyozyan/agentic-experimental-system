"""Simulation backend: devices, procedures, errors, defense in depth (small N)."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from experimental_system.backends import ExecutionBackend
from experimental_system.backends.simulation import SimulationBackend, SimulationWorld
from experimental_system.devices import YamlDeviceRegistry
from experimental_system.schemas import ExecutionStatus
from experimental_system.scientific_core import optics
from experimental_system.scientific_core.evaluation import compute_values
from experimental_system.storage import RunStore
from simhelpers import LASER_ON, cmd


def _backend(
    registry: YamlDeviceRegistry, tmp_path: Path, **world: object
) -> tuple[SimulationBackend, RunStore]:
    store = RunStore(tmp_path, "exp")
    return SimulationBackend(registry, SimulationWorld.model_validate(world), store), store


def test_satisfies_protocol(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    backend, _ = _backend(sim_registry, tmp_path)
    assert isinstance(backend, ExecutionBackend)
    assert backend.name == "simulation"


def test_device_state_and_status(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    backend, _ = _backend(sim_registry, tmp_path, offline_devices=["sim_generator"])
    result = backend.execute([*LASER_ON, cmd("sim_slm", "configure", grid_side=5)])
    assert result.status is ExecutionStatus.SUCCESS
    assert backend.laser_on and backend.laser_power == 10.0 and backend.grid_side == 5
    statuses = {s.device_id: s for s in backend.device_status()}
    assert statuses["sim_generator"].state == "offline"
    assert statuses["sim_laser"].message is not None and "on" in statuses["sim_laser"].message
    assert backend.device_status(["nope"])[0].state == "offline"


def test_backend_revalidates_commands(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    backend, _ = _backend(sim_registry, tmp_path)
    result = backend.execute([cmd("sim_laser", "set_power", power=(500.0, "mW"))])
    assert result.status is ExecutionStatus.FAILED
    assert "safety validator" in result.errors[0].message
    assert backend.laser_power == 0.0  # never applied, never clamped


def test_offline_device_fails(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    backend, _ = _backend(sim_registry, tmp_path, offline_devices=["sim_laser"])
    result = backend.execute(LASER_ON)
    assert result.status is ExecutionStatus.FAILED
    assert "offline" in result.errors[0].message


def test_laser_off_gives_no_signal_error(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    backend, _ = _backend(sim_registry, tmp_path)
    result = backend.execute(
        [
            cmd("sim_camera", "set_exposure", exposure=(1.0, "ms")),
            cmd("procedures", "run_ising_optimization", algorithm="batch_flip", n_iterations=10),
            cmd("sim_camera", "capture"),
        ]
    )
    assert result.status is ExecutionStatus.PARTIAL  # first command ran, then stop
    assert len(result.errors) == 1 and "no optical signal" in result.errors[0].message


def test_focus_requires_calibration(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    backend, _ = _backend(sim_registry, tmp_path)
    result = backend.execute([*LASER_ON, cmd("procedures", "focus")])
    assert result.status is ExecutionStatus.PARTIAL
    assert "requires calibrate_transmission_matrix" in result.errors[0].message


def test_capture(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    backend, store = _backend(sim_registry, tmp_path)
    result = backend.execute([*LASER_ON, cmd("sim_camera", "capture")])
    by_name = {m.name: m for m in result.measurements}
    assert by_name["frame"].data_ref is not None
    frame = store.load_array(by_name["frame"].data_ref)
    assert frame.dtype == np.uint8 and frame.shape == (64,)
    assert by_name["mean_counts"].value > 0
    assert all(m.command_index == 2 for m in result.measurements)


def test_ising_weak_vs_strong(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    values = []
    for n_iterations, replicas in ((10, 1), (200, 4)):
        backend, store = _backend(sim_registry, tmp_path / str(n_iterations))
        result = backend.execute(
            [
                *LASER_ON,
                cmd(
                    "procedures",
                    "run_ising_optimization",
                    algorithm="batch_flip",
                    n_iterations=n_iterations,
                    n_replicas=replicas,
                ),
            ]
        )
        assert result.status is ExecutionStatus.SUCCESS
        values.append(compute_values(result, store.load_array))
    weak, strong = values
    assert weak["energy_gap"] > 0.1
    assert strong["energy_gap"] < 1e-9
    assert strong["n_measurements"] == 4 * 201 + 8  # + noise_repeats frames of the best state
    assert "replica_overlap" in strong and "replica_overlap" not in weak


def test_calibration_and_focusing(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    backend, store = _backend(sim_registry, tmp_path)
    result = backend.execute(
        [
            *LASER_ON,
            cmd("sim_slm", "configure", grid_side=6),
            cmd("procedures", "calibrate_transmission_matrix", gamma=4.0),
            cmd("procedures", "focus"),
        ]
    )
    assert result.status is ExecutionStatus.SUCCESS, result.errors
    values = compute_values(result, store.load_array)
    assert values["tm_correlation"] > 0.85
    assert values["enhancement_ratio"] > 0.7
    assert values["saturation_fraction"] < 0.01


def test_changing_grid_invalidates_calibration(
    sim_registry: YamlDeviceRegistry, tmp_path: Path
) -> None:
    backend, _ = _backend(sim_registry, tmp_path)
    result = backend.execute(
        [
            *LASER_ON,
            cmd("procedures", "calibrate_transmission_matrix", gamma=2.0, max_iterations=50),
            cmd("sim_slm", "configure", grid_side=5),
            cmd("procedures", "focus"),
        ]
    )
    assert result.status is ExecutionStatus.PARTIAL


def test_generator_controls_thin_medium(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    backend, _ = _backend(sim_registry, tmp_path, medium="thin")
    assert backend.interaction_length == pytest.approx(0.6)
    backend.execute(
        [
            cmd("sim_generator", "configure", amplitude=(5.0, "Vpp")),
            cmd("sim_generator", "set_output", enabled=True),
        ]
    )
    assert backend.interaction_length == pytest.approx(0.6 + 2.4 * 0.5)
    utc, _ = _backend(sim_registry, tmp_path / "utc")
    assert utc.interaction_length is None


def test_two_foci_overlap_grows_with_coupling(
    sim_registry: YamlDeviceRegistry, tmp_path: Path
) -> None:
    """Scenario-3 physics: with the TM bias, stronger coupling -> correlated regions."""
    commands = [*LASER_ON, cmd("sim_slm", "configure", grid_side=6)]
    for k, amplitude in enumerate((1.7, 10.0)):
        step = f"v{k}"
        commands += [
            cmd("sim_generator", "configure", step=step, amplitude=(amplitude, "Vpp")),
            cmd("sim_generator", "set_output", step=step, enabled=True),
            cmd("procedures", "calibrate_transmission_matrix", step=step, gamma=4.0),
            cmd(
                "procedures",
                "run_ising_optimization",
                step=step,
                algorithm="batch_flip",
                n_iterations=360,
                n_targets=2,
                target_separation=(3.0, "px"),
                n_replicas=10,
                bias="calibrated_tm",
            ),
        ]
    backend, store = _backend(sim_registry, tmp_path, medium="thin")
    result = backend.execute(commands)
    assert result.status is ExecutionStatus.SUCCESS, result.errors
    values = compute_values(result, store.load_array)
    assert values["replica_overlap"] > 0.8
    assert values["replica_overlap_change"] > 0.2


@pytest.mark.parametrize(
    ("operation", "params", "expected_modes"),
    [
        ("run_ising_optimization", {"algorithm": "batch_flip", "n_iterations": 20}, 1),
        ("calibrate_transmission_matrix", {"gamma": 2.0, "max_iterations": 20}, 6),
    ],
)
def test_procedures_record_repeated_frames_for_noise(
    sim_registry: YamlDeviceRegistry,
    tmp_path: Path,
    operation: str,
    params: dict[str, Any],
    expected_modes: int,
) -> None:
    backend, store = _backend(sim_registry, tmp_path)
    result = backend.execute([*LASER_ON, cmd("procedures", operation, noise_repeats=5, **params)])
    assert result.status is ExecutionStatus.SUCCESS, result.errors
    by_name = {m.name: m for m in result.measurements}
    frames_ref, modes_ref = by_name["noise_frames"].data_ref, by_name["noise_modes"].data_ref
    assert frames_ref is not None and modes_ref is not None
    frames = store.load_array(frames_ref)
    assert frames.shape == (5, 64) and frames.dtype == np.uint8
    assert len(store.load_array(modes_ref)) == expected_modes  # targets / brightest 10%
    assert np.std(frames.astype(float), axis=0).max() > 0  # noise is visible across repeats


def test_coherent_background_adds_to_the_field(
    sim_registry: YamlDeviceRegistry, tmp_path: Path
) -> None:
    """Noise-free camera: frames are exactly the counts of |T x + b|^2."""
    backend, _ = _backend(
        sim_registry,
        tmp_path,
        medium="thin",
        background_amplitude=0.7,
        read_noise=0.0,
        shot_noise=0.0,
    )
    backend.execute(LASER_ON)
    b = backend.true_background()
    assert b.shape == (64,)  # default camera_grid_side 8
    phases = np.random.default_rng(5).uniform(0, 2 * np.pi, (6, 16))
    frames = backend._measure(phases, 0.5)
    shown = optics.quantize_phases(phases, 256)
    light = np.abs(optics.phase_field(shown) @ backend.true_tm().T + b) ** 2
    expected = np.clip(np.round(2.0 * 10.0 * 0.5 * light), 0, 255)
    np.testing.assert_array_equal(frames, expected)


def test_background_is_static_and_seeded(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    backend, _ = _backend(sim_registry, tmp_path / "a", medium="thin", background_amplitude=0.5)
    b0 = backend.true_background()
    backend.execute(
        [
            cmd("sim_generator", "configure", amplitude=(5.0, "Vpp")),
            cmd("sim_generator", "set_output", enabled=True),
        ]
    )
    np.testing.assert_array_equal(backend.true_background(), b0)  # generator does not touch b
    twice, _ = _backend(sim_registry, tmp_path / "b", medium="thin", background_amplitude=1.0)
    np.testing.assert_allclose(twice.true_background(), 2 * b0)
    other, _ = _backend(sim_registry, tmp_path / "c", medium_seed=1, background_amplitude=0.5)
    assert not np.allclose(other.true_background(), b0)
    default, _ = _backend(sim_registry, tmp_path / "d")
    assert not default.true_background().any()


def test_lab_multistart_calibration(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    """The lab protocol at lab sizes (N = M = 16) with a background: data_refs in both axes
    conventions, T recovered up to each row's phase, and focusing still works after it."""
    backend, store = _backend(
        sim_registry, tmp_path, medium="thin", camera_grid_side=4, background_amplitude=0.5
    )
    result = backend.execute(
        [
            *LASER_ON,
            cmd("sim_slm", "configure", grid_side=4),
            cmd("procedures", "calibrate_transmission_matrix", algorithm="lab_multistart"),
            cmd("procedures", "focus"),
        ]
    )
    assert result.status is ExecutionStatus.SUCCESS, result.errors
    by_name = {m.name: m for m in result.measurements}

    def load(name: str) -> np.ndarray:
        ref = by_name[name].data_ref
        assert ref is not None
        return store.load_array(ref)

    masks = 768 + 128 + 2 * 192  # registry defaults = the lab's square protocol
    assert load("tm_codes").shape == (masks, 16) and load("tm_codes").dtype == np.uint8
    assert load("tm_observed").shape == (masks, 16)
    coefficients = load("tm_coefficients")
    assert coefficients.shape == (17, 16)  # (N + 1, M): lab axes, background in row N
    np.testing.assert_array_equal(load("tm_estimate"), coefficients[:16].T)  # our (M, N)
    assert by_name["tm_train_masks"].value == 768
    assert by_name["tm_repeats_per_mask"].value == 3
    assert by_name["calibration_probes"].value == masks
    assert "calibration_converged_fraction" not in by_name  # GGS only
    values = compute_values(result, store.load_array)
    assert values["tm_correlation"] > 0.99
    assert values["blind_r_mean"] > 0.95 and values["correlation_gate"] == 1.0
    assert 0.0 < values["locality_d"] <= 1.0  # M == N: camera modes face the pixels
    assert values["enhancement"] > 1.5  # focus uses the lab estimate (ell_min: near-local medium)
    calibration_frames = 3 * masks + 8  # repeats per mask + noise_repeats
    assert values["n_measurements"] > calibration_frames


def test_lab_multistart_split_follows_registry_parameters(
    sim_registry: YamlDeviceRegistry, tmp_path: Path
) -> None:
    backend, store = _backend(sim_registry, tmp_path, camera_grid_side=4)
    result = backend.execute(
        [
            *LASER_ON,
            cmd(
                "procedures",
                "calibrate_transmission_matrix",
                algorithm="lab_multistart",
                train_ratio=8.0,
                n_validation=32,
                n_blind=48,
                repeats_per_mask=1,
            ),
        ]
    )
    assert result.status is ExecutionStatus.SUCCESS, result.errors
    by_name = {m.name: m for m in result.measurements}
    assert by_name["tm_train_masks"].value == 8 * 16
    assert by_name["calibration_probes"].value == 8 * 16 + 32 + 2 * 48
    assert by_name["n_frames"].value == 8 * 16 + 32 + 2 * 48 + 8


def test_virtual_clock_advances_with_frames(
    sim_registry: YamlDeviceRegistry, tmp_path: Path
) -> None:
    backend, _ = _backend(sim_registry, tmp_path, frame_period_s=0.5)
    assert backend.clock_s == 0.0
    backend.execute([*LASER_ON, cmd("sim_camera", "capture")])
    assert backend.clock_s == pytest.approx(0.5)
    backend.advance(3600.0)  # an hour of dwell, instantly
    assert backend.clock_s == pytest.approx(3600.5)
    with pytest.raises(ValueError):
        backend.advance(-1.0)
    frames_before = backend.frames
    backend.execute([cmd("procedures", "calibrate_transmission_matrix", gamma=2.0)])
    expected = (backend.frames - frames_before) * 0.5
    assert backend.clock_s == pytest.approx(3600.5 + expected)


def test_set_voltage_switches_on_and_waits(
    sim_registry: YamlDeviceRegistry, tmp_path: Path
) -> None:
    backend, _ = _backend(sim_registry, tmp_path)
    result = backend.execute([cmd("sim_generator", "set_voltage", amplitude=(3.0, "Vpp"))])
    assert result.status is ExecutionStatus.SUCCESS, result.errors
    assert backend.generator_on and backend.generator_amplitude == 3.0
    assert backend.clock_s == pytest.approx(120.0)  # registry default dwell (the lab: 2 min)
    backend.execute([cmd("sim_generator", "set_output", enabled=False, dwell=(300.0, "s"))])
    assert not backend.generator_on
    assert backend.clock_s == pytest.approx(420.0)


@pytest.mark.parametrize(("amplitude", "unit"), [(12.5, "Vpp"), (0.05, "Vpp"), (3.0, "V")], ids=str)
def test_generator_range_is_the_lab_history(
    sim_registry: YamlDeviceRegistry, tmp_path: Path, amplitude: float, unit: str
) -> None:
    backend, _ = _backend(sim_registry, tmp_path)
    result = backend.execute([cmd("sim_generator", "set_voltage", amplitude=(amplitude, unit))])
    assert result.status is ExecutionStatus.FAILED
    assert "rejected by safety validator" in result.errors[0].message
