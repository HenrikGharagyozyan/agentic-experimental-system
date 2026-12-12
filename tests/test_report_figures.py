"""Figures in the final report: built for every scenario, every link points to a real file."""

import re
from pathlib import Path

import pytest

from experimental_system.figures import plots
from experimental_system.figures.build import FigureRef, FigureSet, build_figures
from experimental_system.orchestrator.report import render_report, write_final_report
from experimental_system.scenarios import list_scenarios
from experimental_system.storage.run_store import RunStore
from scenario_runs import ScenarioRunner

REPO = Path(__file__).resolve().parents[1]
SCENARIOS = [s.name for s in list_scenarios(REPO / "configs/scenarios")]
IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("name", SCENARIOS)
def test_report_links_existing_figures(scenario_run: ScenarioRunner, name: str) -> None:
    run_dir = scenario_run(name).store.dir
    report = (run_dir / "final_report.md").read_text(encoding="utf-8")
    links = [path for _, path in IMAGE.findall(report)]
    assert links, f"{name}: no figures in the report"
    for link in links:
        data = (run_dir / link).read_bytes()
        assert data.startswith(PNG_SIGNATURE) and len(data) > 10_000, link
    on_disk = {f"figures/{p.name}" for p in (run_dir / "figures").glob("*.png")}
    assert on_disk == set(links)  # no orphan or stale files
    assert "рисунок не построен" not in report
    numbers = [int(n) for n in re.findall(r"\*Рисунок (\d+)\.\*", report)]
    assert numbers == list(range(1, len(links) + 1))


def test_expected_figure_kinds(scenario_run: ScenarioRunner) -> None:
    def stems(name: str) -> set[str]:
        figs = scenario_run(name).store.dir / "figures"
        return {p.stem for p in figs.glob("*.png")}

    assert {"it00_s3_tm_power", "it00_s3_tm_blind_r", "it00_s3_tm_scatter", "run_criteria"} <= (
        stems("tm_single_point_lab_protocol")
    )
    assert {"it00_s3_series_locality", "it00_s3_series_gates"} <= stems(
        "tm_voltage_sweep_hysteresis"
    )
    assert "it01_s4_stability" in stems("lc_cell_qualification_dwell")
    assert {"it01_s3_ising_signal", "it01_s3_ising_energy", "it01_s3_ising_spins"} <= stems(
        "ising_ground_state"
    )
    assert "it00_signal" in stems("tm_calibration_focusing")


def test_render_report_numbers_figures_and_lists_errors(scenario_run: ScenarioRunner) -> None:
    state = scenario_run("lc_cell_qualification_dwell").state
    figures = FigureSet(
        figures=[
            FigureRef("figures/run_criteria.png", None, "Run title", "run caption"),
            FigureRef("figures/it00_a.png", 0, "Title A", "caption A"),
            FigureRef("figures/it01_b.png", 1, "Title B", "caption B"),
        ],
        errors=["it01_s4_stability: ValueError: boom"],
    )
    report = render_report(state, (), figures)
    assert report.index("![Title A]") < report.index("![Title B]") < report.index("![Run title]")
    assert "*Рисунок 1.* caption A" in report
    assert "*Рисунок 2.* caption B" in report
    assert "*Рисунок 3.* run caption" in report
    assert "- рисунок не построен: it01_s4_stability: ValueError: boom" in report
    assert "![" not in render_report(state)  # no figures given: plain tables as before


def test_broken_figure_does_not_break_the_others(
    scenario_run: ScenarioRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = scenario_run("tm_single_point_lab_protocol")

    def broken(*args: object) -> Path:
        raise RuntimeError("cannot draw")

    monkeypatch.setattr(plots, "tm_power", broken)
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "stale.png").write_bytes(b"old")
    result = build_figures(r.state, r.store.load_array, tmp_path)
    assert [e for e in result.errors if "tm_power" in e] == [
        "it00_s3_tm_power: RuntimeError: cannot draw",
        "it01_s3_tm_power: RuntimeError: cannot draw",
    ]
    assert any(f.path.endswith("tm_blind_r.png") for f in result.figures)
    assert not (tmp_path / "figures" / "stale.png").exists()


def test_report_without_figures(scenario_run: ScenarioRunner, tmp_path: Path) -> None:
    state = scenario_run("ising_ground_state").state
    store = RunStore(tmp_path, "no_figures")
    written = write_final_report(state, store, figures=False)
    assert written.figures is None
    assert "![" not in written.path.read_text(encoding="utf-8")
    assert not (store.dir / "figures").exists()
