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
from experimental_system.schemas import (
    CommandParam,
    DeviceCommand,
    ExecutionStatus,
    Metrics,
    RegistryDocument,
    ScalarValue,
)
from experimental_system.scientific_core import lcc_twin as lt
from experimental_system.scientific_core.evaluation import compute_metrics, compute_values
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
    # 0.72 vs 0.88 with these seeds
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


# --- LC cell procedures --------------------------------------------------------------------

SMALL_TM: dict[str, ScalarValue] = {  # a short lab protocol: seconds of virtual time/point
    "train_ratio": 16.0,
    "n_validation": 32,
    "n_blind": 48,
    "repeats_per_mask": 1,
}


def _small(command: DeviceCommand) -> DeviceCommand:
    """The command with the short TM protocol (unitless parameters)."""
    extra = {k: CommandParam(value=v) for k, v in SMALL_TM.items()}
    return command.model_copy(update={"parameters": {**command.parameters, **extra}})


def _run(backend: SimulationBackend, store: RunStore, *commands: DeviceCommand) -> Metrics:
    result = backend.execute([*LASER_ON, *commands])
    assert result.status is ExecutionStatus.SUCCESS, result.errors
    return compute_metrics(result, store.load_array, [])


def test_qualify_cell_tells_a_moving_cell(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    settled = {}
    for dwell in (2.0, 600.0):
        backend, store = _backend(sim_registry, tmp_path / str(dwell), camera_grid_side=8)
        metrics = _run(
            backend,
            store,
            cmd("sim_generator", "set_voltage", amplitude=(3.0, "Vpp"), dwell=(dwell, "s")),
            cmd("procedures", "qualify_cell", duration=(60.0, "s")),
        )
        v = metrics.values
        assert v["stability_r_previous"] > 0.95  # frame-to-frame the camera is fine
        settled[dwell] = (v["settled"], v["stability_r"])
        assert backend.clock_s == pytest.approx(dwell + 60.0, abs=2.0)  # + auto exposure
    assert settled[2.0][0] == 0.0 and settled[600.0][0] == 1.0
    assert settled[600.0][1] > settled[2.0][1] + 0.1


def test_sweep_up_down_shows_hysteresis(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    backend, store = _backend(sim_registry, tmp_path, camera_grid_side=4)
    sweep = _small(
        cmd(
            "procedures",
            "tm_voltage_sweep",
            v_min=(1.0, "Vpp"),
            v_max=(12.0, "Vpp"),
            n_points=5,
            direction="up_down",
        )
    )
    metrics = _run(backend, store, sweep)
    labels = [p.label for p in metrics.points]
    assert labels == [
        "up 1 Vpp",
        "up 3.75 Vpp",
        "up 6.5 Vpp",
        "up 9.25 Vpp",
        "up 12 Vpp",
        "down 9.25 Vpp",
        "down 6.5 Vpp",
        "down 3.75 Vpp",
        "down 1 Vpp",
    ]
    outside = [p.values["outside_validated_range"] for p in metrics.points]
    assert outside == [0, 0, 0, 0, 1, 0, 0, 0, 0]  # 12 > validated_max_vpp = 10
    v = metrics.values
    assert v["series_points"] == 9 and v["outside_validated_range"] == 1.0
    assert v["series_trusted_points"] <= v["series_correlation_passed"] <= 9
    assert v["series_joint_passed"] <= v["series_correlation_passed"]
    assert v["hysteresis_gap"] > 0.05  # lab: ~0.38 up vs ~0.2 down at 3-6 Vpp
    assert v["series_locality_d_span"] > 0.1
    assert backend.generator_amplitude == 1.0  # the sweep ends at its last point


def test_sweep_down_starts_at_the_top(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    backend, store = _backend(sim_registry, tmp_path, camera_grid_side=4)
    sweep = _small(
        cmd(
            "procedures",
            "tm_voltage_sweep",
            v_min=(2.0, "Vpp"),
            v_max=(4.0, "Vpp"),
            n_points=3,
            direction="down",
            dwell=(30.0, "s"),
            first_dwell=(300.0, "s"),
        )
    )
    metrics = _run(backend, store, sweep)
    assert [p.label for p in metrics.points] == ["down 4 Vpp", "down 3 Vpp", "down 2 Vpp"]
    assert "hysteresis_gap" not in metrics.values  # one direction only


def test_sweep_errors(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    backend, _ = _backend(sim_registry, tmp_path, camera_grid_side=4)
    inverted = cmd(
        "procedures", "tm_voltage_sweep", v_min=(5.0, "Vpp"), v_max=(2.0, "Vpp"), n_points=3
    )
    result = backend.execute([*LASER_ON, inverted])
    assert "v_min" in result.errors[0].message
    too_high = cmd(
        "procedures", "tm_voltage_sweep", v_min=(1.0, "Vpp"), v_max=(12.5, "Vpp"), n_points=3
    )
    result = backend.execute([too_high])
    assert "safety validator" in result.errors[0].message


def test_procedure_moves_are_validated_against_the_generator(tmp_path: Path) -> None:
    """Defense in depth: a procedure cannot take the generator beyond ITS range, even if
    the procedure's own parameter range were wider."""
    document = YamlDeviceRegistry.from_file(REPO / "configs/devices/simulation.yaml").document
    data = document.model_dump(mode="json")
    for device in data["devices"]:
        if device["device_id"] == "sim_generator":
            for op in device["operations"]:
                for spec in op["parameters"]:
                    if spec["name"] == "amplitude":
                        spec["maximum"] = 5.0
    registry = YamlDeviceRegistry(RegistryDocument.model_validate(data))
    backend, _ = _backend(registry, tmp_path, camera_grid_side=4)
    sweep = _small(
        cmd("procedures", "tm_voltage_sweep", v_min=(1.0, "Vpp"), v_max=(8.0, "Vpp"), n_points=2)
    )
    result = backend.execute([*LASER_ON, sweep])
    assert result.status is ExecutionStatus.PARTIAL
    assert "generator command rejected by safety validator" in result.errors[0].message
    assert backend.generator_amplitude <= 5.0


def _reset(target: float) -> DeviceCommand:
    return cmd("procedures", "reset_cell", target=(target, "Vpp"))


def test_reset_cell_clears_the_history(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    """The lab's reset (OFF 2 min -> V -> 2 min) brings the cell to V from OFF, i.e. on the
    ascending branch, whatever voltage it was at before."""
    up_d = lt.equilibrium(PARAMS, 3.0, "up")[1]
    down_d = lt.equilibrium(PARAMS, 3.0, "down")[1]
    assert up_d - down_d > 0.1  # the twin's hysteresis at 3 Vpp

    descended, _ = _backend(sim_registry, tmp_path / "a")
    _set(descended, 8.0, 3600.0)
    _set(descended, 3.0, 120.0)
    assert descended.locality == pytest.approx(down_d, abs=0.03)

    reset, _ = _backend(sim_registry, tmp_path / "b")
    _set(reset, 8.0, 3600.0)
    start = reset.clock_s
    result = reset.execute([_reset(3.0)])
    assert result.status is ExecutionStatus.SUCCESS, result.errors
    assert reset.clock_s - start == pytest.approx(240.0)  # registry defaults: 120 s + 120 s
    duration = next(m.value for m in result.measurements if m.name == "reset_duration")
    assert duration == pytest.approx(240.0)
    assert reset.generator_on and reset.generator_amplitude == pytest.approx(3.0)
    # Residual relaxation after 2 min is a few per cent of the jump (tau_slow ~ 64 s).
    assert reset.locality == pytest.approx(up_d, abs=0.03)


def test_reset_cell_is_validated(tmp_path: Path, sim_registry: YamlDeviceRegistry) -> None:
    backend, _ = _backend(sim_registry, tmp_path / "a")
    result = backend.execute([_reset(12.5)])
    assert result.status is not ExecutionStatus.SUCCESS
    assert "safety validator" in result.errors[0].message

    document = YamlDeviceRegistry.from_file(REPO / "configs/devices/simulation.yaml").document
    data = document.model_dump(mode="json")
    for device in data["devices"]:
        if device["device_id"] == "sim_generator":
            for op in device["operations"]:
                for spec in op["parameters"]:
                    if spec["name"] == "amplitude":
                        spec["maximum"] = 5.0
    registry = YamlDeviceRegistry(RegistryDocument.model_validate(data))
    narrow, _ = _backend(registry, tmp_path / "b")
    result = narrow.execute([_reset(8.0)])
    assert "generator command rejected by safety validator" in result.errors[0].message
    assert narrow.generator_amplitude <= 5.0


def test_voltage_history_two_approaches(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    backend, store = _backend(sim_registry, tmp_path, camera_grid_side=4)
    history = _small(cmd("procedures", "voltage_history", target=(3.0, "Vpp")))
    metrics = _run(backend, store, history)
    assert [p.label for p in metrics.points] == ["from below 3 Vpp", "from above 3 Vpp"]
    below, above = (p.values for p in metrics.points)
    assert below["approach"] == 1 and above["approach"] == -1
    # after 12 Vpp the cell sits on the descending branch: lower locality (lab: ~0.38 vs ~0.21)
    assert below["locality_d"] > above["locality_d"]
    v = metrics.values
    assert v["hysteresis_gap"] == pytest.approx(abs(below["locality_d"] - above["locality_d"]))
    assert v["settled"] == 1.0 and v["stability_r_tail"] > 0.9  # 5 min is enough at the end
    assert v["stability_r"] < 0.9  # ...but the speckle moved a lot since the change
    assert -1.0 <= v["history_r_start"] <= 1.0 and -1.0 <= v["history_r_end"] <= 1.0
    assert v["outside_validated_range"] == 0.0


def test_voltage_history_without_tm(sim_registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    backend, store = _backend(sim_registry, tmp_path, camera_grid_side=8)
    history = cmd(
        "procedures",
        "voltage_history",
        target=(1.5, "Vpp"),
        low=(1.0, "Vpp"),
        high=(2.0, "Vpp"),
        measure_tm=False,
    )
    metrics = _run(backend, store, history)
    assert "locality_d" not in metrics.points[0].values
    assert "series_points" not in metrics.values and "hysteresis_gap" not in metrics.values
    assert {"history_r_start", "history_r_end", "settled"} <= set(metrics.values)
    bad = cmd("procedures", "voltage_history", target=(1.5, "Vpp"), low=(2.0, "Vpp"))
    assert "low < target < high" in backend.execute([bad]).errors[0].message
