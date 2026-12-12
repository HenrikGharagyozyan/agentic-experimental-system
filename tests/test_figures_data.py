"""Figure data agrees with the run's Metrics: one source of numbers for figures and tables."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from experimental_system.backends.simulation import SimulationBackend, SimulationWorld
from experimental_system.devices import YamlDeviceRegistry
from experimental_system.figures.data import (
    _step_names,
    criteria_data,
    iteration_data,
    registration_data,
)
from experimental_system.schemas import ExecutionResult, ExecutionStatus, Measurement
from experimental_system.schemas.task import SuccessCriterion
from experimental_system.scientific_core import ising
from experimental_system.scientific_core.evaluation import group_by_command
from experimental_system.storage.run_store import RunStore
from scenario_runs import ScenarioRunner
from simhelpers import LASER_ON, cmd

SIM_REGISTRY_PATH = Path(__file__).resolve().parents[1] / "configs/devices/simulation.yaml"


def _values(run: ScenarioRunner, name: str, iteration: int) -> dict[str, float]:
    metrics = run(name).state.history[iteration].metrics
    assert metrics is not None
    return metrics.values


def test_lab_tm_matches_metrics(scenario_run: ScenarioRunner) -> None:
    r = scenario_run("tm_single_point_lab_protocol")
    record = r.state.history[-1]
    data = iteration_data(record, r.store.load_array)
    values = _values(scenario_run, "tm_single_point_lab_protocol", -1)
    [(name, tm)] = data.tm
    assert name == "s3"
    assert tm.locality_d == pytest.approx(values["locality_d"])
    assert min(float(tm.r[b].mean()) for b in tm.r) == pytest.approx(values["blind_r_mean"])
    assert tm.power.shape == (16, 16)
    assert np.allclose(tm.power.sum(axis=1), 1.0)
    assert tm.min_r[tm.worst] == tm.min_r.min() and tm.min_r[tm.best] == tm.min_r.max()
    assert tm.passing("blind_full") == 16 and tm.unit == "counts"
    assert tm.observed["blind_full"].shape == tm.predicted["blind_full"].shape
    assert data.tm_correlation == []  # lab-protocol steps are judged by the blind sets


def test_tm_correlation_matches_metrics(scenario_run: ScenarioRunner) -> None:
    r = scenario_run("tm_calibration_focusing")
    data = iteration_data(r.state.history[0], r.store.load_array)
    [(_, corr)] = data.tm_correlation
    values = _values(scenario_run, "tm_calibration_focusing", 0)
    assert corr.mean == pytest.approx(values["tm_correlation"])


def test_series_matches_metrics(scenario_run: ScenarioRunner) -> None:
    r = scenario_run("tm_voltage_sweep_hysteresis")
    data = iteration_data(r.state.history[0], r.store.load_array)
    values = _values(scenario_run, "tm_voltage_sweep_hysteresis", 0)
    [(_, series)] = data.series
    assert series.trusted == values["series_trusted_points"]
    assert series.hysteresis_gap == pytest.approx(values["hysteresis_gap"])
    assert all(not p.trusted for p in series.points if p.outside)
    assert {p.up for p in series.points} == {True, False}


def test_cell_stability_traces(scenario_run: ScenarioRunner) -> None:
    r = scenario_run("lc_cell_qualification_dwell")
    for record, settled in zip(r.state.history, (False, True), strict=True):
        [(_, st)] = iteration_data(record, r.store.load_array).stability
        [trace] = st.traces
        assert trace.settled is settled
        assert trace.r_first[0] == pytest.approx(1.0)
        assert trace.r_tail == pytest.approx(trace.r_first[-1])
        assert st.settle_window is None
        assert record.metrics is not None
        assert trace.r_tail == pytest.approx(record.metrics.values["stability_r"])


def test_voltage_history_has_two_approaches(scenario_run: ScenarioRunner) -> None:
    r = scenario_run("voltage_history_stability")
    data = iteration_data(r.state.history[0], r.store.load_array)
    [(_, st)] = data.stability
    assert [t.label for t in st.traces] == ["from below", "from above"]
    assert st.settle_window is not None
    values = _values(scenario_run, "voltage_history_stability", 0)
    assert all(t.settled for t in st.traces) == bool(values["settled"])


def test_ising_energies_and_ground_state(scenario_run: ScenarioRunner) -> None:
    r = scenario_run("ising_ground_state")
    values = _values(scenario_run, "ising_ground_state", 1)
    [(_, d)] = iteration_data(r.state.history[1], r.store.load_array).ising
    assert d.energies[d.best] == pytest.approx(values["energy"])
    assert d.energy_min == pytest.approx(values["energy_min_exact"])
    assert d.energy_gap == pytest.approx(values["energy_gap"])
    assert d.at_minimum >= 1 and d.grid_side == 4
    assert d.ground_spins is not None and d.overlap == pytest.approx(1.0)
    assert ising.overlap(d.best_spins, d.ground_spins) > 0  # aligned by the global flip
    assert d.trajectories.shape[0] == d.energies.size
    assert d.signal_unit == "counts/ms"


def test_ising_without_exact_solution(scenario_run: ScenarioRunner) -> None:
    r = scenario_run("two_foci_coupling")
    data = iteration_data(r.state.history[0], r.store.load_array)
    assert [name for name, _ in data.ising] == ["s5", "s8"]
    for _, d in data.ising:
        assert d.n_spins > ising.MAX_EXACT_SPINS
        assert d.energy_min is None and d.ground_spins is None and d.energy_gap is None


def test_signal_rows_and_thresholds(scenario_run: ScenarioRunner) -> None:
    r = scenario_run("tm_calibration_focusing")
    record = r.state.history[0]
    data = iteration_data(record, r.store.load_array)
    assert data.signal is not None
    assert [row.label for row in data.signal.rows] == ["s3 calibrate", "s4 focus"]
    assert min(row.snr for row in data.signal.rows) == pytest.approx(
        _values(scenario_run, "tm_calibration_focusing", 0)["snr"]
    )
    assert data.signal.thresholds == {}
    spec = record.specification.model_copy(
        update={"success_criteria": [SuccessCriterion(metric="snr", op=">=", target=10.0)]}
    )
    with_snr = iteration_data(record.model_copy(update={"specification": spec}), r.store.load_array)
    assert with_snr.signal is not None and set(with_snr.signal.thresholds) == {"snr"}


def test_criteria_across_iterations(scenario_run: ScenarioRunner) -> None:
    data = criteria_data(scenario_run("lc_cell_qualification_dwell").state)
    assert data is not None
    assert data.iterations == (0, 1)
    settled = next(s for s in data.series if s.criterion.metric == "settled")
    assert settled.observed == (0.0, 1.0) and settled.passed == (False, True)
    assert data.first_all_met == 1


def test_no_execution_gives_empty_data(scenario_run: ScenarioRunner) -> None:
    record = (
        scenario_run("ising_ground_state").state.history[0].model_copy(update={"execution": None})
    )
    data = iteration_data(record, lambda ref: np.zeros(1))
    assert data.tm == [] and data.ising == [] and data.signal is None


def test_repeated_step_ids_get_unique_names() -> None:
    now = datetime.now(UTC)
    execution = ExecutionResult(
        backend="simulation",
        status=ExecutionStatus.SUCCESS,
        measurements=[
            Measurement(name="n_frames", value=1.0, step_id="s4", command_index=0),
            Measurement(name="n_frames", value=1.0, step_id="s4", command_index=1),
            Measurement(name="n_frames", value=1.0, step_id="s5", command_index=2),
        ],
        started_at=now,
        finished_at=now,
    )
    names = _step_names(group_by_command(execution))
    assert list(names.values()) == ["s4", "s4_2", "s5"]


def test_history_window_curve_decides(scenario_run: ScenarioRunner) -> None:
    r = scenario_run("voltage_history_stability")
    [(_, st)] = iteration_data(r.state.history[0], r.store.load_array).stability
    for trace in st.traces:
        assert trace.r_window is not None
        assert trace.r_window[0] == pytest.approx(1.0)
        assert trace.r_window[-1] == pytest.approx(trace.r_tail)  # the value that decides
        assert st.settle_window is not None
        assert trace.times[-1] - trace.times[trace.window_start] <= st.settle_window + 1e-9


def test_registration_windows() -> None:
    image = np.zeros((10, 20))
    image[4:7, 9:12] = 100.0  # the 3 x 3 window around (x, y) = (10, 5)
    image[0, 0] = 255.0
    reg = registration_data(
        image, [[10, 5], [0, 0], [19, 9], [25, 5]], half_window=1.5, unit="DN", clip_level=254
    )
    assert reg.n_windows == 4
    assert reg.inside.tolist() == [True, False, False, False]  # edges and beyond the frame
    assert reg.window_means[0] == pytest.approx(100.0)
    assert np.isnan(reg.window_means[3])
    assert reg.clipped_pixels == 1  # (0, 0) lies in the clipped corner window
    with pytest.raises(ValueError, match="2-D"):
        registration_data(np.zeros(5), [[0, 0]], half_window=0.5, unit="counts")
    with pytest.raises(ValueError, match="centres"):
        registration_data(image, [0, 0], half_window=0.5, unit="counts")


def test_registration_from_simulated_capture(scenario_run: ScenarioRunner, tmp_path: Path) -> None:
    store = RunStore(tmp_path, "capture")
    backend = SimulationBackend(
        YamlDeviceRegistry.from_file(SIM_REGISTRY_PATH), SimulationWorld(), store
    )
    result = backend.execute([*LASER_ON, cmd("sim_camera", "capture", step="s1")])
    record = (
        scenario_run("ising_ground_state").state.history[0].model_copy(update={"execution": result})
    )
    [(name, reg)] = iteration_data(record, store.load_array).registration
    assert name == "s1" and reg.simulated
    side = SimulationWorld().camera_grid_side
    assert reg.image.shape == (side, side) and reg.n_windows == side * side
    assert reg.inside.all()
    assert reg.window_means == pytest.approx(reg.image.ravel())  # one window = one mode
