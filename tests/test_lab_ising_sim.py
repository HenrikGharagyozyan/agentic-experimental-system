"""run_lab_ising in the simulation: the lab's mask path, zone numbering, ground-state metrics.

Exact checks use a quiet twin (no camera noise, no cell drift): there the optimiser and the
lab_multistart fit can be exact, so a failure is a bug, not physics. With the fitted noise
and drift the same procedure runs; its metrics are reported, not asserted.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from experimental_system.backends.simulation import (
    SimulationBackend,
    SimulationWorld,
    load_lcc_params,
)
from experimental_system.devices import YamlDeviceRegistry
from experimental_system.schemas import DeviceCommand, ExecutionResult, ExecutionStatus, Measurement
from experimental_system.scientific_core import ising, slm_masks
from experimental_system.scientific_core.evaluation import compute_values
from experimental_system.storage import RunStore
from simhelpers import LASER_ON, cmd

REPO = Path(__file__).resolve().parents[1]
PARAMS = load_lcc_params(REPO / "configs" / "worlds" / "lcc_twin.yaml")
QUIET: dict[str, Any] = {"read_noise": 0.0, "shot_noise": 0.0}
PREPARE = [
    *LASER_ON,
    cmd("sim_slm", "configure", step="s0", grid_side=4),
    cmd("procedures", "reset_cell", step="s0", target=(3.0, "Vpp")),
]
CALIBRATE = cmd(
    "procedures", "calibrate_transmission_matrix", step="cal", algorithm="lab_multistart"
)


def _backend(
    registry: YamlDeviceRegistry, tmp_path: Path, drift: bool = True, **world: Any
) -> tuple[SimulationBackend, RunStore]:
    params = PARAMS if drift else PARAMS.model_copy(update={"drift_rate": 0.0})
    data = {"medium": "lcc", "lcc": params, "camera_grid_side": 4, "medium_seed": 4, **world}
    store = RunStore(tmp_path, "exp")
    return SimulationBackend(registry, SimulationWorld.model_validate(data), store), store


def _ising(**params: Any) -> DeviceCommand:
    defaults: dict[str, Any] = {"algorithm": "batch_flip", "n_iterations": 200, "n_replicas": 4}
    return cmd("procedures", "run_lab_ising", step="ising", **{**defaults, **params})


def _run(backend: SimulationBackend, *commands: DeviceCommand) -> ExecutionResult:
    result = backend.execute([*PREPARE, *commands])
    assert result.status is ExecutionStatus.SUCCESS, result.errors
    return result


def _step(result: ExecutionResult) -> dict[str, Measurement]:
    return {m.name: m for m in result.measurements if m.step_id == "ising"}


def test_needs_the_lab_grid_and_a_camera_window(
    sim_registry: YamlDeviceRegistry, tmp_path: Path
) -> None:
    backend, _ = _backend(sim_registry, tmp_path)
    result = backend.execute([*LASER_ON, cmd("sim_slm", "configure", grid_side=5), _ising()])
    assert result.status is ExecutionStatus.PARTIAL
    assert "grid_side to 4" in result.errors[0].message
    result = backend.execute([cmd("sim_slm", "configure", grid_side=4), _ising(target_window=16)])
    assert "outside the 16 camera windows" in result.errors[0].message


def test_every_evaluation_goes_through_the_full_mask(
    sim_registry: YamlDeviceRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, store = _backend(sim_registry, tmp_path, **QUIET)
    shown: list[Any] = []
    decode = slm_masks.decode_codes

    def spy(mask: Any) -> Any:
        shown.append(mask)  # what the simulated SLM is given: the full raster
        return decode(mask)

    monkeypatch.setattr(slm_masks, "decode_codes", spy)
    result = _run(backend, _ising(n_iterations=20, n_replicas=2, noise_repeats=5))
    assert len(shown) == 2 * (20 + 1) + 1  # every evaluation + the best for the noise frames
    assert all(m.shape == (1152, 1920) and m.dtype == np.uint8 for m in shown)
    step = _step(result)
    replicas = store.load_array(step["ising_replicas"].data_ref or "")
    best = slm_masks.codes_to_spins(decode(shown[-1]))
    assert any(np.array_equal(best, r) for r in replicas)


def test_lab_multistart_numbers_its_inputs_like_the_mask_zones(
    sim_registry: YamlDeviceRegistry, tmp_path: Path
) -> None:
    """Column k of T^ (the lab's fit) is zone k: |T^| columns match |T_cal| columns on the
    diagonal only. With the zone k = input k path of run_lab_ising, the Ising spins and the
    calibration address the same zones."""
    backend, store = _backend(sim_registry, tmp_path, drift=False, **QUIET)
    result = _run(backend, CALIBRATE, _ising(n_iterations=10, n_replicas=1))
    step = _step(result)
    estimate = store.load_array(step["ising_tm_estimate"].data_ref or "")
    truth = store.load_array(step["ising_tm_calibration"].data_ref or "")
    a, b = np.abs(estimate), np.abs(truth)
    a, b = a / np.linalg.norm(a, axis=0), b / np.linalg.norm(b, axis=0)
    similarity = a.T @ b  # (16, 16): column k of T^ against column l of T
    assert np.array_equal(similarity.argmax(axis=1), np.arange(16))
    assert np.diag(similarity).min() > 0.99


def test_quiet_twin_finds_the_exact_minimum(
    sim_registry: YamlDeviceRegistry, tmp_path: Path
) -> None:
    backend, store = _backend(sim_registry, tmp_path, drift=False, **QUIET)
    result = _run(backend, CALIBRATE, _ising())
    values = compute_values(result, store.load_array)
    assert values["energy_gap"] == pytest.approx(0.0, abs=1e-12)
    assert values["replicas_at_minimum_fraction"] > 0
    assert 0 <= values["steps_to_minimum"] <= 200
    assert values["fit_ground_same"] == 1.0 and values["fit_ground_gap"] == pytest.approx(0.0)
    assert values["drift_ground_same"] == 1.0 and values["drift_ground_overlap"] == 1.0
    # both computed; they need not agree: a gap below the fit's error is not resolved by T^
    assert values["level_gap"] > 0 and values["level_gap_estimate"] > 0
    step = _step(result)
    assert step["calibration_stale"].value == 0.0
    weights = store.load_array(step["ising_weights"].data_ref or "")
    targets = store.load_array(step["ising_targets"].data_ref or "")
    assert weights.tolist() == [1.0] and targets.tolist() == [5]  # default window 5


def test_without_calibration_no_fit_or_drift_metrics(
    sim_registry: YamlDeviceRegistry, tmp_path: Path
) -> None:
    backend, store = _backend(sim_registry, tmp_path)
    result = _run(backend, _ising(n_iterations=30, n_replicas=2, target_window=9))
    values = compute_values(result, store.load_array)
    assert "replicas_at_minimum_fraction" in values and "energy_gap" in values
    assert not {k for k in values if k.startswith(("fit_", "drift_"))}


def test_fitted_noise_and_drift_run_and_report(
    sim_registry: YamlDeviceRegistry, tmp_path: Path
) -> None:
    backend, store = _backend(sim_registry, tmp_path)
    result = _run(backend, CALIBRATE, _ising(n_iterations=40))
    values = compute_values(result, store.load_array)
    for name in ("fit", "drift"):
        assert values[f"{name}_ground_same"] in (0.0, 1.0)
        assert 0.0 <= values[f"{name}_ground_overlap"] <= 1.0
        assert values[f"{name}_ground_gap"] >= -1e-12


def test_steps_count_the_first_time_the_best_so_far_was_the_ground_state() -> None:
    from experimental_system.scientific_core.evaluation import _replicas_at_minimum

    ground = np.array([1, -1, 1, 1], dtype=np.int8)
    other = np.array([1, 1, 1, 1], dtype=np.int8)
    replicas = np.stack([ground, -ground, other]).astype(np.int8)
    rows = [
        [0, 0, *other],
        [0, 7, *ground],  # replica 0 reaches the minimum at evaluation 7
        [1, 0, *other],
        [1, 3, *(-ground)],  # replica 1 at evaluation 3, as -sigma
        [1, 9, *(-ground)],
        [2, 0, *other],
    ]
    values = _replicas_at_minimum(replicas, ground, np.array(rows, dtype=np.int64))
    assert values["replicas_at_minimum_fraction"] == pytest.approx(2 / 3)
    assert values["steps_to_minimum"] == 5.0  # median of 7 and 3
    none = _replicas_at_minimum(other[None, :], ground, np.array([[0, 0, *other]]))
    assert none == {"replicas_at_minimum_fraction": 0.0}
    assert ising.same_up_to_flip(-ground, ground)
