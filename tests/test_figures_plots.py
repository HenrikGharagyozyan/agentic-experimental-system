"""Figure edge cases. Every figure of every scenario is rendered by test_report_figures."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

from experimental_system.figures import captions, plots, style
from experimental_system.figures.data import (
    CriteriaData,
    CriterionSeries,
    IterationData,
    SeriesData,
    TmData,
    iteration_data,
    registration_data,
)
from experimental_system.schemas.task import SuccessCriterion
from scenario_runs import ScenarioRunner

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def drawn(monkeypatch: pytest.MonkeyPatch) -> list[Figure]:
    """Figures passed to style.save, kept for inspection after the PNG is written."""
    figures: list[Figure] = []
    save = style.save

    def keep(fig: Figure, path: Path, title: str) -> Path:
        figures.append(fig)
        return save(fig, path, title)

    monkeypatch.setattr(style, "save", keep)
    return figures


def assert_png(path: Path) -> None:
    data = path.read_bytes()
    assert data.startswith(PNG_SIGNATURE)
    assert len(data) > 10_000  # a drawn figure, not an empty canvas


def _data(run: ScenarioRunner, name: str, iteration: int = -1) -> IterationData:
    r = run(name)
    return iteration_data(r.state.history[iteration], r.store.load_array)


# --- transmission matrix ---------------------------------------------------------------------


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


def _square_tm(trusted: bool) -> TmData:
    rng = np.random.default_rng(2)
    m, l_blind = 4, 12
    power = rng.uniform(0, 1, (m, m))
    power /= power.sum(axis=1, keepdims=True)
    obs = rng.uniform(0, 100, (l_blind, m))
    r = {"blind_full": np.full(m, 0.95), "blind_half": np.full(m, 0.95)}
    return TmData(
        power=power,
        local=np.diag(power).copy(),
        r=r,
        flagged={k: np.zeros(m, bool) for k in r},
        observed={k: obs for k in r},
        predicted={k: obs for k in r},
        unit="DN",
        correlation_gate={k: trusted for k in r},
    )


def _texts(fig: Figure) -> list[str]:
    return [t.get_text() for ax in fig.axes for t in ax.texts]


def test_rejected_tm_power_is_grey_and_labelled(drawn: list[Figure], tmp_path: Path) -> None:
    for trusted in (True, False):
        tm = _square_tm(trusted)
        assert_png(plots.tm_power(tm, captions.tm_power(tm).title, tmp_path / f"{trusted}.png"))
    ok, rejected = drawn
    assert ok.axes[0].images[0].get_cmap() is style.SEQUENTIAL
    assert not any("rejected" in t for t in _texts(ok))
    assert rejected.axes[0].images[0].get_cmap() is style.REJECTED
    assert any(t.startswith("TM rejected") for t in _texts(rejected))


# --- voltage series --------------------------------------------------------------------------


def test_series_one_direction_only(scenario_run: ScenarioRunner, tmp_path: Path) -> None:
    [(_, series)] = _data(scenario_run, "tm_voltage_sweep_hysteresis").series
    up_only = SeriesData(tuple(p for p in series.points if p.up), None)
    assert_png(plots.series_locality(up_only, "up only", tmp_path / "d.png"))
    assert_png(plots.series_gates(up_only, "up only", tmp_path / "g.png"))


# --- Ising -----------------------------------------------------------------------------------


def test_ising_spins_not_square(scenario_run: ScenarioRunner, tmp_path: Path) -> None:
    [(_, d)] = _data(scenario_run, "ising_ground_state").ising
    row = dataclasses.replace(
        d, best_spins=d.best_spins[:15], ground_spins=None, overlap=None, energy_min=None
    )
    assert row.grid_side is None
    assert_png(plots.ising_spins(row, captions.ising_spins(row).title, tmp_path / "s.png"))


# --- signal ----------------------------------------------------------------------------------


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


def test_registration_crops_share_the_frame_scale(drawn: list[Figure], tmp_path: Path) -> None:
    frame = np.zeros((60, 100))
    frame[10:13, 10:13] = 200.0  # bright window 0
    frame[40:43, 70:73] = 2.0  # dark window 1
    frame[0, 99] = 250.0  # brightest pixel: top of the shared scale, outside both windows
    reg = registration_data(
        frame, [[11, 11], [71, 41]], half_window=1.5, unit="DN", clip_level=254, crop_half=6
    )
    assert reg.display_max == 250.0
    text = captions.registration(reg)
    assert "от 2 DN (окно 1) до 200 DN (окно 0)" in text.caption
    assert "одной шкале яркости 0…250 DN" in text.caption
    plots.registration(reg, text.title, tmp_path / "reg.png")
    [fig] = drawn
    images = [im for ax in fig.axes for im in ax.images]
    assert len(images) == 3  # the frame and two crops
    assert {im.get_clim() for im in images} == {(0.0, 250.0)}
    titles = [ax.get_title() for ax in fig.axes if ax.images and ax.get_title()]
    assert titles == ["0: 200 DN", "1: 2 DN"]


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


def test_tm_scatter_axes_share_limits_and_ticks(drawn: list[Figure], tmp_path: Path) -> None:
    tm = _square_tm(trusted=True)
    skewed = {k: v * 1.7 + 30 for k, v in tm.observed.items()}  # prediction range != measured
    tm = dataclasses.replace(tm, predicted=skewed)
    plots.tm_scatter(tm, captions.tm_scatter(tm).title, tmp_path / "scatter.png")
    [fig] = drawn
    for ax in fig.axes:
        assert ax.get_xlim() == ax.get_ylim()
        assert list(ax.get_xticks()) == list(ax.get_yticks())
        assert ax.get_aspect() == 1.0
