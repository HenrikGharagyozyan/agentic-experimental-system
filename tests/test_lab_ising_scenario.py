"""Scenario lab_ising_twin: the agents' story, its findings, and its two new figures."""

from pathlib import Path

import numpy as np
import pytest

from experimental_system.figures import captions, plots
from experimental_system.figures.data import LabIsingData, iteration_data
from experimental_system.schemas import Decision, ExperimentStatus
from experimental_system.scientific_core import ising
from scenario_runs import ScenarioRunner
from test_figures_captions import _check
from test_figures_plots import assert_png

NAME = "lab_ising_twin"
FINDINGS = (
    "replicas_at_minimum_fraction",
    "level_gap",
    "level_gap_estimate",
    "fit_ground_same",
    "fit_ground_gap",
    "drift_ground_same",
    "drift_ground_gap",
)


def _lab(run: ScenarioRunner, iteration: int) -> LabIsingData:
    r = run(NAME)
    [(_, d)] = iteration_data(r.state.history[iteration], r.store.load_array).lab_ising
    return d


def test_short_run_replans_then_the_gap_criterion_passes(scenario_run: ScenarioRunner) -> None:
    state = scenario_run(NAME).state
    assert state.status is ExperimentStatus.DONE, state.errors
    first, second = state.history
    assert first.analysis is not None and first.analysis.decision is Decision.REPLAN
    assert first.metrics is not None and not first.metrics.all_criteria_met
    assert second.metrics is not None and second.metrics.all_criteria_met
    assert [c.criterion.metric for c in second.metrics.criteria] == ["energy_gap"]
    assert second.metrics.values["energy_gap"] <= 0.02
    for name in FINDINGS:  # reported, not criteria
        assert name in second.metrics.values


def test_lab_data_matches_the_metrics(scenario_run: ScenarioRunner) -> None:
    d = _lab(scenario_run, 1)
    values = scenario_run(NAME).state.history[1].metrics.values  # type: ignore[union-attr]
    assert d.target_window == 5 and d.best_spins.shape == d.ground_spins.shape == (16,)
    assert ising.overlap(d.best_spins, d.ground_spins) >= 0  # aligned by +-sigma
    assert d.replicas_found / d.n_replicas == values["replicas_at_minimum_fraction"]
    assert d.level_gap == pytest.approx(values["level_gap"])
    assert d.level_gap_estimate == pytest.approx(values["level_gap_estimate"])
    assert d.fit is not None and float(d.fit.same) == values["fit_ground_same"]
    assert d.drift is not None and d.drift.gap == pytest.approx(values["drift_ground_gap"])
    assert 0 < d.frame_noise < 1
    for j in (d.coupling_opt, d.coupling_cal, d.coupling_estimate):
        assert j is not None and j.shape == (16, 16) and np.allclose(j, j.T)


def test_figures_draw_and_caption(scenario_run: ScenarioRunner, tmp_path: Path) -> None:
    d = _lab(scenario_run, 1)
    for caption, plot in (
        (captions.lab_ising_mask, plots.lab_ising_mask),
        (captions.lab_ising_couplings, plots.lab_ising_couplings),
    ):
        text = caption(d)
        _check(text)
        assert_png(plot(d, text.title, tmp_path / f"{plot.__name__}.png"))
    mask = captions.lab_ising_mask(d).caption
    assert f"{d.level_gap:.2%}" in mask and "1/SNR" in mask
    couplings = captions.lab_ising_couplings(d).caption
    assert f"разрыв {d.fit.gap:.1%}" in couplings  # type: ignore[union-attr]


def test_couplings_figure_needs_a_calibration(scenario_run: ScenarioRunner, tmp_path: Path) -> None:
    import dataclasses

    d = dataclasses.replace(_lab(scenario_run, 1), coupling_estimate=None, fit=None)
    with pytest.raises(ValueError):
        plots.lab_ising_couplings(d, "t", tmp_path / "x.png")
    with pytest.raises(ValueError):
        captions.lab_ising_couplings(d)


def test_report_has_the_lab_figures_instead_of_the_spin_grid(
    scenario_run: ScenarioRunner,
) -> None:
    stems = {p.stem for p in (scenario_run(NAME).store.dir / "figures").glob("*.png")}
    for it, step in (("it00", "s5"), ("it01", "s3")):
        assert {f"{it}_{step}_lab_ising_mask", f"{it}_{step}_lab_ising_couplings"} <= stems
        assert f"{it}_{step}_ising_energy" in stems
        assert f"{it}_{step}_ising_spins" not in stems  # zone 0 is bottom left on the mask
