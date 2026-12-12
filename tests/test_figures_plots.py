"""Every figure renders to a non-empty PNG from real scenario data (and edge cases)."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from experimental_system.figures import captions, plots
from experimental_system.figures.data import (
    CriteriaData,
    CriterionSeries,
    IterationData,
    SeriesData,
    TmData,
    criteria_data,
    iteration_data,
    registration_data,
)
from experimental_system.schemas.task import SuccessCriterion
from scenario_runs import ScenarioRunner

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def assert_png(path: Path) -> None:
    data = path.read_bytes()
    assert data.startswith(PNG_SIGNATURE)
    assert len(data) > 10_000  # a drawn figure, not an empty canvas


def _data(run: ScenarioRunner, name: str, iteration: int = -1) -> IterationData:
    r = run(name)
    return iteration_data(r.state.history[iteration], r.store.load_array)


# --- transmission matrix ---------------------------------------------------------------------


def test_tm_figures(scenario_run: ScenarioRunner, tmp_path: Path) -> None:
    [(_, tm)] = _data(scenario_run, "tm_single_point_lab_protocol").tm
    assert_png(plots.tm_power(tm, captions.tm_power(tm).title, tmp_path / "power.png"))
    assert_png(plots.tm_blind_r(tm, captions.tm_blind_r(tm).title, tmp_path / "r.png"))
    assert_png(plots.tm_scatter(tm, captions.tm_scatter(tm).title, tmp_path / "scatter.png"))


def test_tm_figures_with_lab_reference_and_rectangular_tm(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    m, n, l_blind = 6, 4, 20
    r = {"blind_full": rng.uniform(0.2, 1.0, m), "blind_half": rng.uniform(0.2, 1.0, m)}
    obs = rng.uniform(0, 200, (l_blind, m))
    power = rng.uniform(0, 1, (m, n))
    tm = TmData(
        power=power / power.sum(axis=1, keepdims=True),
        local=None,
        r=r,
        flagged={k: rng.uniform(size=m) < 0.3 for k in r},
        observed={k: obs for k in r},
        predicted={k: obs + rng.normal(0, 10, obs.shape) for k in r},
        unit="DN",
        reference_r={k: v + 1e-7 for k, v in r.items()},
    )
    assert_png(plots.tm_power(tm, captions.tm_power(tm).title, tmp_path / "power.png"))
    assert_png(plots.tm_blind_r(tm, captions.tm_blind_r(tm).title, tmp_path / "r.png"))
    assert_png(plots.tm_scatter(tm, captions.tm_scatter(tm).title, tmp_path / "scatter.png"))


def test_tm_correlation_figure(scenario_run: ScenarioRunner, tmp_path: Path) -> None:
    [(_, corr)] = _data(scenario_run, "tm_calibration_focusing").tm_correlation
    path = tmp_path / "corr.png"
    assert_png(plots.tm_correlation(corr, captions.tm_correlation(corr).title, path))


# --- voltage series --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["tm_voltage_sweep_hysteresis", "voltage_history_stability"])
def test_series_figures(scenario_run: ScenarioRunner, tmp_path: Path, name: str) -> None:
    [(_, series)] = _data(scenario_run, name).series
    loc = plots.series_locality(series, captions.series_locality(series).title, tmp_path / "d.png")
    assert_png(loc)
    gates = plots.series_gates(series, captions.series_gates(series).title, tmp_path / "g.png")
    assert_png(gates)


def test_series_one_direction_only(scenario_run: ScenarioRunner, tmp_path: Path) -> None:
    [(_, series)] = _data(scenario_run, "tm_voltage_sweep_hysteresis").series
    up_only = SeriesData(tuple(p for p in series.points if p.up), None)
    assert_png(plots.series_locality(up_only, "up only", tmp_path / "d.png"))
    assert_png(plots.series_gates(up_only, "up only", tmp_path / "g.png"))


# --- stability -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "iteration"),
    [
        ("lc_cell_qualification_dwell", 0),
        ("lc_cell_qualification_dwell", 1),
        ("voltage_history_stability", 0),
    ],
)
def test_stability_figure(
    scenario_run: ScenarioRunner, tmp_path: Path, name: str, iteration: int
) -> None:
    [(_, st)] = _data(scenario_run, name, iteration).stability
    assert_png(plots.stability(st, captions.stability(st).title, tmp_path / "st.png"))


# --- Ising -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "iteration"),
    [("ising_ground_state", 0), ("low_signal_diagnostics", 0), ("two_foci_coupling", 0)],
)
def test_ising_figures(
    scenario_run: ScenarioRunner, tmp_path: Path, name: str, iteration: int
) -> None:
    for step, d in _data(scenario_run, name, iteration).ising:
        for kind in ("ising_signal", "ising_energy", "ising_spins"):
            title = getattr(captions, kind)(d).title
            assert_png(getattr(plots, kind)(d, title, tmp_path / f"{step}_{kind}.png"))


def test_ising_spins_not_square(scenario_run: ScenarioRunner, tmp_path: Path) -> None:
    [(_, d)] = _data(scenario_run, "ising_ground_state").ising
    row = dataclasses.replace(
        d, best_spins=d.best_spins[:15], ground_spins=None, overlap=None, energy_min=None
    )
    assert row.grid_side is None
    assert_png(plots.ising_spins(row, captions.ising_spins(row).title, tmp_path / "s.png"))


# --- signal ----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["low_signal_diagnostics", "two_foci_coupling"])
def test_signal_figure(scenario_run: ScenarioRunner, tmp_path: Path, name: str) -> None:
    signal = _data(scenario_run, name, 0).signal
    assert signal is not None
    assert_png(plots.signal(signal, captions.signal(signal).title, tmp_path / "signal.png"))


def test_signal_figure_with_thresholds(scenario_run: ScenarioRunner, tmp_path: Path) -> None:
    signal = _data(scenario_run, "tm_calibration_focusing", 0).signal
    assert signal is not None
    thresholds = {
        "snr": SuccessCriterion(metric="snr", op=">=", target=10.0),
        "saturation_fraction": SuccessCriterion(metric="saturation_fraction", op="<=", target=0.01),
    }
    with_thr = dataclasses.replace(signal, thresholds=thresholds)
    text = captions.signal(with_thr)
    assert "`snr` >= 10" in text.caption
    assert_png(plots.signal(with_thr, text.title, tmp_path / "signal.png"))


# --- criteria across iterations --------------------------------------------------------------


@pytest.mark.parametrize("name", ["lc_cell_qualification_dwell", "runner_out_of_range"])
def test_criteria_figure(scenario_run: ScenarioRunner, tmp_path: Path, name: str) -> None:
    data = criteria_data(scenario_run(name).state)
    assert data is not None
    assert_png(plots.criteria(data, captions.criteria(data).title, tmp_path / "c.png"))


def test_criteria_figure_wraps_and_skips_missing(tmp_path: Path) -> None:
    series = tuple(
        CriterionSeries(
            SuccessCriterion(metric=f"metric_{k}", op="<=", target=0.5),
            (0.9, None, 0.4),
            (False, None, True),
        )
        for k in range(4)
    )
    data = CriteriaData((0, 1, 2), series)
    assert_png(plots.criteria(data, captions.criteria(data).title, tmp_path / "c.png"))


# --- registration ----------------------------------------------------------------------------


def test_registration_figures(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 256, (120, 260)).astype(np.float64)
    centres = [[30 + 60 * (k % 4), 20 + 30 * (k // 4)] for k in range(16)]
    lab_like = registration_data(
        frame, centres, half_window=1.5, unit="DN", clip_level=254, crop_half=8
    )
    text = captions.registration(lab_like)
    assert "16 detector windows" in text.title
    assert_png(plots.registration(lab_like, text.title, tmp_path / "lab.png"))
    side = 8
    modes = np.arange(side * side)
    sim = registration_data(
        rng.uniform(0, 80, (side, side)),
        np.stack([modes % side, modes // side], axis=1),
        half_window=0.5,
        unit="counts",
        simulated=True,
    )
    text = captions.registration(sim)
    assert "одна мода" in text.caption
    assert_png(plots.registration(sim, text.title, tmp_path / "sim.png"))
