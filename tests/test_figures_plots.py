"""Every figure renders to a non-empty PNG from real scenario data (and edge cases)."""

from pathlib import Path

import numpy as np

from experimental_system.figures import captions, plots
from experimental_system.figures.data import IterationData, TmData, iteration_data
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
