"""End-to-end runs of the orchestrator with FakeLLM scenarios and failure paths."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from experimental_system.app import knowledge_pack, run_task, scenario_task
from experimental_system.config import Settings
from experimental_system.knowledge import KnowledgePack
from experimental_system.scenarios import Scenario, ScenarioError, list_scenarios, load_scenario
from experimental_system.schemas import Decision, DeviceCommand, ExperimentStatus

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings(
        _env_file=None,
        registry_path=REPO / "configs/devices/simulation.yaml",
        scenarios_dir=REPO / "configs/scenarios",
        knowledge_cards_dir=REPO / "data/knowledge/cards",
        experiment_types_path=REPO / "configs/experiment_types.yaml",
        report_figures=False,  # agent logic only; figures are tested in test_report_figures
    )


@pytest.fixture(scope="module")
def kb(settings: Settings) -> KnowledgePack:
    return knowledge_pack(settings)


def _run(
    name: str,
    settings: Settings,
    kb: KnowledgePack,
    tmp_path: Path,
    *,
    scenario: Scenario | None = None,
    **kwargs: Any,
) -> Any:
    sc = scenario or load_scenario(settings.scenarios_dir, name)
    return run_task(
        scenario_task(sc),
        settings=settings,
        llm_kind="fake",
        knowledge=kb,
        scenario=sc,
        runs_dir=tmp_path,
        experiment_id="exp",
        **kwargs,
    )


def _modified(settings: Settings, name: str, **llm: list[dict[str, Any]]) -> Scenario:
    sc = load_scenario(settings.scenarios_dir, name)
    data = sc.model_dump(mode="json")
    data["llm"].update(llm)
    return Scenario.model_validate(data)


def test_all_scenarios_load(settings: Settings) -> None:
    names = {s.name for s in list_scenarios(settings.scenarios_dir)}
    assert {
        "ising_ground_state",
        "tm_calibration_focusing",
        "two_foci_coupling",
        "runner_out_of_range",
        "low_signal_diagnostics",
        "tm_single_point_lab_protocol",
        "lc_cell_qualification_dwell",
        "tm_voltage_sweep_hysteresis",
        "voltage_history_stability",
        "lab_ising_twin",
    } <= names
    with pytest.raises(ScenarioError, match="known"):
        load_scenario(settings.scenarios_dir, "nope")


def test_ising_ground_state_replan_then_done(
    settings: Settings, kb: KnowledgePack, tmp_path: Path
) -> None:
    result = _run("ising_ground_state", settings, kb, tmp_path)
    state = result.state
    assert state.status is ExperimentStatus.DONE, state.errors
    first, second = state.history
    assert first.analysis is not None and first.analysis.decision is Decision.REPLAN
    assert first.metrics is not None and not first.metrics.all_criteria_met
    assert second.metrics is not None and second.metrics.all_criteria_met
    assert second.metrics.values["energy_gap"] < 1e-9
    assert [s.parameter for s in first.analysis.parameter_suggestions] == [
        "n_iterations",
        "n_replicas",
    ]
    assert first.metrics.values["snr"] > 10  # healthy signal: the algorithm was the issue
    # persistence
    run_dir = result.store.dir
    assert (run_dir / "state.json").is_file()
    assert sorted(p.name for p in (run_dir / "iterations").iterdir()) == [
        "iter_00.json",
        "iter_01.json",
    ]
    assert any((run_dir / "arrays").glob("it01_*replicas.npy"))
    calls = [json.loads(line) for line in (run_dir / "llm_calls.jsonl").read_text().splitlines()]
    assert [c["agent"] for c in calls] == [
        "scientist",
        "experiment",
        "runner",
        "analyst",
        "experiment",
        "runner",
        "analyst",
    ]
    assert state.llm_calls == 7
    pack_text = (run_dir / "knowledge_pack.md").read_text()
    assert pack_text == kb.text  # the exact pack the Scientist saw is kept with the run
    assert state.knowledge_pack_sha256 == kb.sha256
    report = (run_dir / "final_report.md").read_text()
    assert (
        "Итерация 1" in report and "ground_state_search" in report and "knowledge_pack.md" in report
    )
    assert "energy_gap" in report and "REPLAN" in report
    assert "## Вызовы LLM" in report and "`fake/analyst`" in report
    assert "Всего: 7 вызовов" in report


def test_replan_context_contains_previous_plan_and_recommendations(
    settings: Settings, kb: KnowledgePack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Memory between iterations: on REPLAN the Experiment agent sees plan + history."""
    from experimental_system.llm import FakeLLM

    seen: list[str] = []
    original = FakeLLM.generate

    def spy(self: FakeLLM, messages: Sequence[Any], response_model: Any) -> Any:
        if self.agent == "experiment":
            seen.append(messages[1].content)
        return original(self, messages, response_model)

    monkeypatch.setattr(FakeLLM, "generate", spy)
    _run("ising_ground_state", settings, kb, tmp_path)
    assert "previous_plan" not in seen[0]
    assert "previous_plan" in seen[1] and "Increase n_iterations" in seen[1]
    assert '"history"' in seen[1] and "energy_gap" in seen[1]


def test_tm_calibration_focusing(settings: Settings, kb: KnowledgePack, tmp_path: Path) -> None:
    state = _run("tm_calibration_focusing", settings, kb, tmp_path).state
    assert state.status is ExperimentStatus.DONE, state.errors
    metrics = state.history[-1].metrics
    assert metrics is not None
    values = metrics.values
    assert values["enhancement_ratio"] >= 0.6
    assert values["tm_correlation"] > 0.9


def test_tm_single_point_lab_protocol(
    settings: Settings, kb: KnowledgePack, tmp_path: Path
) -> None:
    """The joint gate catches noise outliers that r misses; averaging more frames fixes it."""
    state = _run("tm_single_point_lab_protocol", settings, kb, tmp_path).state
    assert state.status is ExperimentStatus.DONE, state.errors
    first, second = state.history
    assert first.analysis is not None and first.analysis.decision is Decision.REPLAN
    assert first.metrics is not None and second.metrics is not None
    before, after = first.metrics.values, second.metrics.values
    assert before["correlation_gate"] == 1.0 and before["joint_gate"] == 0.0
    assert before["saturation_fraction"] == 0.0  # the flags are noise, not clipping
    assert after["joint_gate"] == 1.0 and second.metrics.all_criteria_met
    assert after["tm_correlation"] > 0.99  # simulation truth: T recovered up to row phase
    assert 0.5 < after["locality_d"] < 1.0  # thin medium, generator off: mostly local


def test_two_foci_coupling(settings: Settings, kb: KnowledgePack, tmp_path: Path) -> None:
    state = _run("two_foci_coupling", settings, kb, tmp_path).state
    assert state.status is ExperimentStatus.DONE, state.errors
    metrics = state.history[-1].metrics
    assert metrics is not None
    values = metrics.values
    assert values["replica_overlap_change"] >= 0.2


def test_runner_out_of_range_is_rejected_then_fixed(
    settings: Settings, kb: KnowledgePack, tmp_path: Path
) -> None:
    state = _run("runner_out_of_range", settings, kb, tmp_path).state
    assert state.status is ExperimentStatus.DONE, state.errors
    record = state.history[0]
    assert record.runner_corrections == 1
    assert all(v.accepted for v in record.validations)
    power = record.validations[0].command.parameters["power"].value
    assert power == 50.0  # the corrected value, never a clamped one
    assert any("500.0 mW is outside" in n for n in state.notes)


def test_runner_never_fixes_command_fails(
    settings: Settings, kb: KnowledgePack, tmp_path: Path
) -> None:
    bad = load_scenario(settings.scenarios_dir, "runner_out_of_range").llm["runner"][0]
    sc = _modified(settings, "runner_out_of_range", runner=[bad, bad, bad])
    state = _run("", settings, kb, tmp_path, scenario=sc).state
    assert state.status is ExperimentStatus.FAILED
    assert "after 2 corrections" in state.errors[-1]
    assert state.history and state.history[0].execution is None  # nothing executed


def test_iteration_limit(settings: Settings, kb: KnowledgePack, tmp_path: Path) -> None:
    state = _run("ising_ground_state", settings, kb, tmp_path, max_iterations=1).state
    assert state.status is ExperimentStatus.ITERATION_LIMIT
    assert len(state.history) == 1


def test_llm_call_budget(settings: Settings, kb: KnowledgePack, tmp_path: Path) -> None:
    tight = settings.model_copy(update={"max_llm_calls": 3})
    state = _run("ising_ground_state", tight, kb, tmp_path).state
    assert state.status is ExperimentStatus.FAILED
    assert "LLM call budget exhausted" in state.errors[-1]
    assert (tmp_path / "exp" / "final_report.md").is_file()


def test_exhausted_fake_llm_fails_with_history(
    settings: Settings, kb: KnowledgePack, tmp_path: Path
) -> None:
    sc = load_scenario(settings.scenarios_dir, "ising_ground_state")
    data = sc.model_dump(mode="json")
    data["llm"]["analyst"] = data["llm"]["analyst"][:1]  # no second analyst answer
    state = _run("", settings, kb, tmp_path, scenario=Scenario.model_validate(data)).state
    assert state.status is ExperimentStatus.FAILED
    assert "exhausted" in state.errors[-1]
    assert len(state.history) == 2  # partial second iteration kept
    assert state.history[1].execution is not None and state.history[1].analysis is None


def test_done_overridden_when_criteria_unmet(
    settings: Settings, kb: KnowledgePack, tmp_path: Path
) -> None:
    sc = load_scenario(settings.scenarios_dir, "ising_ground_state")
    data = sc.model_dump(mode="json")
    data["llm"]["analyst"][0] = {"decision": "DONE", "rationale": "looks good to me"}
    state = _run("", settings, kb, tmp_path, scenario=Scenario.model_validate(data)).state
    assert state.status is ExperimentStatus.DONE  # done only after the second iteration
    assert state.history[0].analysis is not None
    assert state.history[0].analysis.decision is Decision.REPLAN
    assert any("not all success criteria are met" in n for n in state.notes)


def test_approval_rejected_aborts(settings: Settings, kb: KnowledgePack, tmp_path: Path) -> None:
    asked: list[int] = []

    def deny(commands: Sequence[DeviceCommand]) -> bool:
        asked.append(len(commands))
        return False

    state = _run("tm_calibration_focusing", settings, kb, tmp_path, approver=deny).state
    assert state.status is ExperimentStatus.ABORTED
    assert asked == [5]
    assert state.history[0].execution is None


def test_approval_granted_runs(settings: Settings, kb: KnowledgePack, tmp_path: Path) -> None:
    state = _run("runner_out_of_range", settings, kb, tmp_path, approver=lambda c: True).state
    assert state.status is ExperimentStatus.DONE


def test_low_signal_is_diagnosed_and_fixed_by_more_light(
    settings: Settings, kb: KnowledgePack, tmp_path: Path
) -> None:
    state = _run("low_signal_diagnostics", settings, kb, tmp_path).state
    assert state.status is ExperimentStatus.DONE, state.errors
    dim, bright = state.history
    assert dim.metrics is not None and bright.metrics is not None and dim.analysis is not None
    assert dim.metrics.values["snr"] < 10 and dim.metrics.values["signal_level"] < 0.2
    assert dim.metrics.values["energy_gap"] > 0.01
    [suggestion] = dim.analysis.parameter_suggestions
    assert (suggestion.parameter, suggestion.value, suggestion.unit) == ("power", 10.0, "mW")
    assert bright.metrics.values["snr"] > 10 and bright.metrics.values["energy_gap"] < 1e-9


def test_lc_cell_qualification_dwell(settings: Settings, kb: KnowledgePack, tmp_path: Path) -> None:
    """The twin's cell is still moving after 5 s; the Analyst's longer dwell settles it."""
    state = _run("lc_cell_qualification_dwell", settings, kb, tmp_path).state
    assert state.status is ExperimentStatus.DONE, state.errors
    first, second = state.history
    assert first.analysis is not None and first.analysis.decision is Decision.REPLAN
    assert first.metrics is not None and second.metrics is not None
    before, after = first.metrics.values, second.metrics.values
    assert before["settled"] == 0.0 and before["stability_r_previous"] > 0.95
    assert after["settled"] == 1.0 and second.metrics.all_criteria_met
    assert after["stability_r"] > before["stability_r"] + 0.2


def test_tm_voltage_sweep_hysteresis(settings: Settings, kb: KnowledgePack, tmp_path: Path) -> None:
    state = _run("tm_voltage_sweep_hysteresis", settings, kb, tmp_path).state
    assert state.status is ExperimentStatus.DONE, state.errors
    metrics = state.history[0].metrics
    assert metrics is not None and metrics.all_criteria_met
    assert len(metrics.points) == 9 and metrics.values["outside_validated_range"] == 1.0
    top = next(p for p in metrics.points if p.label == "up 12 Vpp")
    assert top.values["outside_validated_range"] == 1.0
    report = (tmp_path / "exp" / "final_report.md").read_text(encoding="utf-8")
    assert "| up 12 Vpp |" in report and "`hysteresis_gap`" in report


def test_voltage_history_stability(settings: Settings, kb: KnowledgePack, tmp_path: Path) -> None:
    state = _run("voltage_history_stability", settings, kb, tmp_path).state
    assert state.status is ExperimentStatus.DONE, state.errors
    metrics = state.history[0].metrics
    assert metrics is not None and metrics.all_criteria_met
    assert [p.label for p in metrics.points] == ["from below 1.5 Vpp", "from above 1.5 Vpp"]
    assert {"history_r_start", "history_r_end", "hysteresis_gap"} <= set(metrics.values)
