"""Titles (English) and captions (Russian) carry the numbers of the figure data."""

import dataclasses
import re

import numpy as np
import pytest

from experimental_system.figures import captions
from experimental_system.figures.captions import FigureText
from experimental_system.figures.data import IterationData, TmData, criteria_data, iteration_data
from scenario_runs import ScenarioRunner

CYRILLIC = re.compile("[а-яА-ЯёЁ]")


def _check(text: FigureText) -> None:
    assert text.title and not CYRILLIC.search(text.title)  # axis-language title
    for part in ("**Что показано.**", "**Как читать.**", "**Вывод.**"):
        assert part in text.caption
    assert CYRILLIC.search(text.caption)


def _data(run: ScenarioRunner, name: str, iteration: int = -1) -> IterationData:
    r = run(name)
    return iteration_data(r.state.history[iteration], r.store.load_array)


def test_num() -> None:
    assert captions.num(0) == "0"
    assert captions.num(0.97664) == "0.977"
    assert captions.num(12345.6) == "1.23e+04"
    assert captions.num(2.5e-5) == "2.5e-05"


@pytest.mark.parametrize(
    ("n", "form"),
    [(1, "точка"), (3, "точки"), (5, "точек"), (11, "точек"), (21, "точка"), (14, "точек")],
)
def test_plural(n: int, form: str) -> None:
    assert captions.plural(n, "точка", "точки", "точек") == form


def test_conclusion_is_capitalised(scenario_run: ScenarioRunner) -> None:
    [(_, tm)] = _data(scenario_run, "tm_single_point_lab_protocol").tm
    assert "**Вывод.** Средняя" in captions.tm_power(tm).caption


def test_tm_captions(scenario_run: ScenarioRunner) -> None:
    [(_, tm)] = _data(scenario_run, "tm_single_point_lab_protocol").tm
    power = captions.tm_power(tm)
    _check(power)
    assert tm.locality_d is not None
    assert f"{tm.locality_d:.2f}" in power.title and f"{tm.locality_d:.3f}" in power.caption
    blind = captions.tm_blind_r(tm)
    _check(blind)
    assert blind.title == "All 16 detectors >= 0.90 on both blind sets"
    assert f"{tm.min_r[tm.worst]:.3f} у детектора {tm.worst}" in blind.caption
    scatter = captions.tm_scatter(tm)
    _check(scatter)
    assert (
        scatter.title == f"Even the worst detector follows the model: r = {tm.min_r[tm.worst]:.3f}"
    )


def _lab_like(r_full: float, r_half: float, reference: bool) -> TmData:
    m = 4
    r = {"blind_full": np.full(m, r_full), "blind_half": np.full(m, r_half)}
    r["blind_half"][2] = 0.5
    obs = np.ones((3, m))
    return TmData(
        power=np.full((m, m), 1 / m),
        local=np.full(m, 1 / m),
        r=r,
        flagged={
            "blind_full": np.array([False, True, False, False]),
            "blind_half": np.zeros(m, bool),
        },
        observed={"blind_full": obs, "blind_half": obs},
        predicted={"blind_full": obs, "blind_half": obs},
        unit="DN",
        reference_r={k: v + 1e-6 for k, v in r.items()} if reference else None,
    )


def test_tm_blind_r_failing_and_lab_reference() -> None:
    text = captions.tm_blind_r(_lab_like(0.95, 0.95, reference=True))
    _check(text)
    assert text.title == (
        "Detectors with r >= 0.90: 4/4 (full), 3/4 (half); detector 1 flagged (large residuals)"
    )
    assert "у 1 детектора (№ 1): он не проходит" in text.caption  # the flagged one is named
    assert "max |Δr| = 1e-06" in text.caption
    assert "Крестики" not in captions.tm_blind_r(_lab_like(0.95, 0.95, reference=False)).caption


def test_tm_correlation_caption(scenario_run: ScenarioRunner) -> None:
    [(_, corr)] = _data(scenario_run, "tm_calibration_focusing").tm_correlation
    text = captions.tm_correlation(corr)
    _check(text)
    assert f"{corr.mean:.3f}" in text.title


def test_series_captions(scenario_run: ScenarioRunner) -> None:
    [(_, series)] = _data(scenario_run, "tm_voltage_sweep_hysteresis").series
    assert series.hysteresis_gap is not None
    loc = captions.series_locality(series)
    _check(loc)
    assert f"{series.hysteresis_gap:.3f}" in loc.title
    assert "вне проверенного диапазона" in loc.caption  # 12 Vpp is flagged
    gates = captions.series_gates(series)
    _check(gates)
    assert gates.title == f"{series.trusted} of {len(series.points)} points trusted"
    down = series.counts(False)
    noun = captions.plural(down.total, "точка", "точки", "точек")
    assert f"; спуск: {down.total} {noun}" in gates.caption


def test_stability_captions(scenario_run: ScenarioRunner) -> None:
    run = "lc_cell_qualification_dwell"
    [(_, unsettled)] = _data(scenario_run, run, 0).stability
    [(_, settled)] = _data(scenario_run, run, 1).stability
    first, second = captions.stability(unsettled), captions.stability(settled)
    _check(first)
    _check(second)
    assert first.title.startswith("Not settled: r falls to 0.745")
    assert second.title.startswith("Settled: r = 0.977")
    [(_, history)] = _data(scenario_run, "voltage_history_stability").stability
    both = captions.stability(history)
    _check(both)
    assert both.title == "Settled from below and above"


def test_ising_captions(scenario_run: ScenarioRunner) -> None:
    [(_, d)] = _data(scenario_run, "ising_ground_state").ising
    for text in (captions.ising_signal(d), captions.ising_energy(d), captions.ising_spins(d)):
        _check(text)
    assert captions.ising_energy(d).title.endswith("reach the exact minimum (gap 0.0%)")
    assert "|q| = 1.00" in captions.ising_spins(d).title
    [(_, big), _] = _data(scenario_run, "two_foci_coupling").ising
    energy = captions.ising_energy(big)
    _check(energy)
    assert "no exact minimum" in energy.title
    _check(captions.ising_spins(big))


def test_signal_caption(scenario_run: ScenarioRunner) -> None:
    signal = _data(scenario_run, "tm_calibration_focusing").signal
    assert signal is not None
    text = captions.signal(signal)
    _check(text)
    worst = min(signal.rows, key=lambda r: r.snr)
    assert text.title == f"Lowest SNR {worst.snr:.1f} in {worst.label}"
    assert "Критериев на сигнал в задаче нет." in text.caption


def test_criteria_caption(scenario_run: ScenarioRunner) -> None:
    data = criteria_data(scenario_run("lc_cell_qualification_dwell").state)
    assert data is not None
    text = captions.criteria(data)
    _check(text)
    assert text.title == "All criteria met at iteration 1"
    assert "`settled` >= 1: последнее значение 1 (выполнен)" in text.caption


@pytest.mark.parametrize("passed", [(False,), (False, False)])
def test_criteria_never_met(passed: tuple[bool, ...]) -> None:
    from experimental_system.figures.data import CriteriaData, CriterionSeries
    from experimental_system.schemas.task import SuccessCriterion

    c = SuccessCriterion(metric="snr", op=">=", target=10.0)
    data = CriteriaData(
        tuple(range(len(passed))),
        (CriterionSeries(c, tuple(5.0 for _ in passed), passed),),
    )
    text = captions.criteria(data)
    assert text.title.startswith(f"Criteria not all met after {len(passed)} iteration")
    assert "(не выполнен)" in text.caption


def test_tm_power_warns_when_untrusted(scenario_run: ScenarioRunner) -> None:
    [(_, tm)] = _data(scenario_run, "tm_single_point_lab_protocol").tm
    assert tm.trusted is True and tm.correlation_gate == {"blind_full": True, "blind_half": True}
    failed = dataclasses.replace(tm, correlation_gate={"blind_full": False, "blind_half": True})
    text = captions.tm_power(failed)
    _check(text)
    assert "untrusted" in text.title and "не доверяем" in text.caption
    assert "untrusted" not in captions.tm_power(tm).title


def test_tm_power_explains_degenerate_fit() -> None:
    m = 4
    power = np.zeros((m, m))
    power[np.arange(m), [2, 1, 3, 0]] = 0.97  # one dominant cell per row, one on the diagonal
    power += 0.01
    good = _lab_like(0.95, 0.95, reference=False)
    tm = dataclasses.replace(
        good,
        power=power,
        local=np.diag(power).copy(),
        correlation_gate={"blind_full": False, "blind_half": False},
    )
    assert tm.row_max == pytest.approx(np.full(m, 0.98))
    assert tm.dominant_share == pytest.approx(0.98)
    assert tm.dominant_on_diagonal == 1
    text = captions.tm_power(tm)
    _check(text)
    assert "доля самой сильной клетки — 0.980 (минимум 0.980)" in text.caption
    assert "только у 1 из 4 детекторов" in text.caption
    assert "Подгонка вырождается" in text.caption
    # a uniform TM that fails the gate gets the numbers, not the "degenerate" verdict
    uniform = dataclasses.replace(good, correlation_gate={"blind_full": False})
    assert "Подгонка вырождается" not in captions.tm_power(uniform).caption
    not_judged = dataclasses.replace(tm, correlation_gate={})  # trusted is None
    assert "Подгонка вырождается" not in captions.tm_power(not_judged).caption


def test_tm_blind_r_title_names_flagged_detectors() -> None:
    tm = _lab_like(0.95, 0.95, reference=False)
    passing = dataclasses.replace(tm, r={k: np.full(4, 0.95) for k in tm.r})
    title = captions.tm_blind_r(passing).title
    assert title == "All 4 >= 0.90 on both blind sets; detector 1 flagged (large residuals)"
    flags = {
        "blind_full": np.array([False, True, False, False]),
        "blind_half": np.array([False, False, False, True]),
    }
    two = dataclasses.replace(passing, flagged=flags)
    assert captions.tm_blind_r(two).title.endswith("; detectors 1, 3 flagged (large residuals)")
    assert "у 2 детекторов (№ 1, 3): они не проходят" in captions.tm_blind_r(two).caption
    none = dataclasses.replace(passing, flagged={k: np.zeros(4, bool) for k in tm.r})
    assert captions.tm_blind_r(none).title == "All 4 detectors >= 0.90 on both blind sets"
