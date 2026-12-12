"""Simulation medium "lcc": the digital twin of the lab's cell inside the backend.

Uses the committed fitted parameters (configs/worlds/lcc_twin.yaml), so the numbers here are
the twin's, not physics; see scientific_core/lcc_twin.py.
"""

from pathlib import Path

import numpy as np
import pytest

from experimental_system.backends.simulation import (
    SimulationBackend,
    SimulationWorld,
    load_lcc_params,
)
from experimental_system.devices import YamlDeviceRegistry
from experimental_system.schemas import ExecutionStatus
from experimental_system.scientific_core import lcc_twin as lt
from experimental_system.scientific_core.evaluation import compute_values
from experimental_system.storage import RunStore
from simhelpers import LASER_ON, cmd

REPO = Path(__file__).resolve().parents[1]
PARAMS = load_lcc_params(REPO / "configs" / "worlds" / "lcc_twin.yaml")


def _backend(
    registry: YamlDeviceRegistry, tmp_path: Path, **world: object
) -> tuple[SimulationBackend, RunStore]:
    store = RunStore(tmp_path, "exp")
    data: dict[str, object] = {"medium": "lcc", "lcc": PARAMS, **world}
    return SimulationBackend(registry, SimulationWorld.model_validate(data), store), store


def _set(backend: SimulationBackend, vpp: float, dwell: float) -> None:
    result = backend.execute(
        [cmd("sim_generator", "set_voltage", amplitude=(vpp, "Vpp"), dwell=(dwell, "s"))]
    )
    assert result.status is ExecutionStatus.SUCCESS, result.errors


def _speckle_r(t1: np.ndarray, t2: np.ndarray, n_masks: int = 32) -> float:
    """Pearson r of the intensity patterns of the same random masks through two T."""
    rng = np.random.default_rng(5)
    x = np.exp(1j * rng.uniform(0, 2 * np.pi, (t1.shape[1], n_masks)))
    a, b = np.abs(t1 @ x) ** 2, np.abs(t2 @ x) ** 2
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def test_world_reads_the_fitted_config(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    store = RunStore(tmp_path, "exp")
    world = SimulationWorld(medium="lcc", lcc_params_path=REPO / "configs/worlds/lcc_twin.yaml")
    backend = SimulationBackend(sim_registry, world, store)
    assert backend.locality == pytest.approx(PARAMS.off_d)  # a settled OFF cell
    with pytest.raises(FileNotFoundError):
        SimulationBackend(
            sim_registry, SimulationWorld(medium="lcc", lcc_params_path=tmp_path / "x"), store
        )


def test_off_is_not_the_lowest_voltage(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    backend, _ = _backend(sim_registry, tmp_path)
    off = backend.locality
    _set(backend, 0.1, 3600.0)
    low = backend.locality
    assert off is not None and low is not None
    assert off == pytest.approx(PARAMS.off_d)
    assert low == pytest.approx(lt.equilibrium(PARAMS, 0.1, "up")[1], abs=1e-3)
    assert abs(off - low) > 0.05  # 0.166 vs 0.075 in the lab's tables


def test_short_dwell_gives_poor_repeatability(
    sim_registry: YamlDeviceRegistry, tmp_path: Path
) -> None:
    """Frames 10 s apart: the speckle still moves after a 1 s dwell, not after 10 min."""
    backend, _ = _backend(sim_registry, tmp_path, camera_grid_side=8)
    _set(backend, 2.0, 1.0)
    early = backend.true_tm()
    backend.advance(10.0)
    r_early = _speckle_r(early, backend.true_tm())
    backend.advance(600.0)
    late = backend.true_tm()
    backend.advance(10.0)
    r_late = _speckle_r(late, backend.true_tm())
    assert r_late > 0.95
    assert r_early < r_late - 0.05


def test_hysteresis_two_approaches_to_one_voltage(
    sim_registry: YamlDeviceRegistry, tmp_path: Path
) -> None:
    from_below, _ = _backend(sim_registry, tmp_path / "a")
    _set(from_below, 2.0, 600.0)
    from_above, _ = _backend(sim_registry, tmp_path / "b")
    _set(from_above, 12.0, 600.0)
    _set(from_above, 2.0, 600.0)
    below, above = from_below.locality, from_above.locality
    assert below is not None and above is not None
    assert below == pytest.approx(lt.equilibrium(PARAMS, 2.0, "up")[1], abs=0.01)
    assert above == pytest.approx(lt.equilibrium(PARAMS, 2.0, "down")[1], abs=0.01)
    assert below - above > 0.1  # the lab: ~0.33 on the way up, ~0.2 after 12 Vpp


def _calibrate(backend: SimulationBackend, step: str = "cal") -> dict[str, float]:
    result = backend.execute(
        [cmd("procedures", "calibrate_transmission_matrix", step=step, algorithm="lab_multistart")]
    )
    assert result.status is ExecutionStatus.SUCCESS, result.errors
    store = backend._store  # noqa: SLF001 - the test reads back the arrays it produced
    values = compute_values(result, store.load_array)
    values.update(
        {m.name: m.value for m in result.measurements if m.name == "outside_validated_range"}
    )
    return values


def test_tm_measured_before_settling_is_worse(
    sim_registry: YamlDeviceRegistry, tmp_path: Path
) -> None:
    """The lab protocol takes minutes of virtual time; the cell relaxes meanwhile."""
    values = {}
    for dwell in (0.0, 600.0):
        backend, _ = _backend(sim_registry, tmp_path / str(dwell), camera_grid_side=4)
        backend.execute(LASER_ON)
        _set(backend, 2.0, dwell)
        values[dwell] = _calibrate(backend)
    # 0.79 vs 0.90 with these seeds
    assert values[600.0]["blind_r_mean"] > values[0.0]["blind_r_mean"] + 0.05


def test_outside_validated_range_flag(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    flags = {}
    for vpp in (5.0, 11.0):
        backend, _ = _backend(sim_registry, tmp_path / str(vpp), camera_grid_side=4)
        backend.execute(LASER_ON)
        _set(backend, vpp, 600.0)
        flags[vpp] = _calibrate(backend)["outside_validated_range"]
    assert flags == {5.0: 0.0, 11.0: 1.0}


def test_new_setpoint_makes_the_calibration_stale(
    sim_registry: YamlDeviceRegistry, tmp_path: Path
) -> None:
    """Even coming back to the same voltage: the history changed the cell."""
    backend, _ = _backend(sim_registry, tmp_path, camera_grid_side=4)
    backend.execute(LASER_ON)
    _set(backend, 2.0, 600.0)
    _calibrate(backend)
    fresh = backend.execute([cmd("procedures", "focus", step="f1")])
    _set(backend, 3.0, 60.0)
    _set(backend, 2.0, 600.0)
    stale = backend.execute([cmd("procedures", "focus", step="f2")])
    flag = {
        r.measurements[0].step_id: next(
            m.value for m in r.measurements if m.name == "calibration_stale"
        )
        for r in (fresh, stale)
    }
    assert flag == {"f1": 0.0, "f2": 1.0}
