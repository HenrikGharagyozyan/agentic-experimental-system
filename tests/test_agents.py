"""Agents with FakeLLM: code checks, feedback retries, DONE override, memory."""

from typing import Any

import pytest

from conftest import SIM_REGISTRY_PATH
from experimental_system.agents import (
    AgentError,
    AnalystInput,
    ExperimentInput,
    ScientistInput,
    device_overview,
    run_analyst,
    run_experiment,
    run_runner,
    run_scientist,
    scientist_system_prompt,
)
from experimental_system.agents.common import load_prompt
from experimental_system.devices import YamlDeviceRegistry
from experimental_system.knowledge import build_knowledge_pack
from experimental_system.llm import FakeLLM
from experimental_system.schemas import (
    CriterionResult,
    Decision,
    DeviceCommand,
    DeviceStatus,
    KnowledgeCard,
    Metrics,
    PointMetrics,
    SuccessCriterion,
    TaskRequest,
)
from experimental_system.schemas.experiment_types import ExperimentTypeCatalog
from factories import make_execution, make_plan, make_report, make_spec

PACK = build_knowledge_pack(
    [
        KnowledgeCard(card_id="ising", title="Optical Ising", source="Delloye", body="H = -I"),
        KnowledgeCard(card_id="ggs", title="GGS", source="Huang", body="X_f = (P^+ E_f)^T"),
    ]
)
REGISTRY = YamlDeviceRegistry.from_file(SIM_REGISTRY_PATH)
TASK = TaskRequest(description="Find the optical ising ground state")
TYPES = ExperimentTypeCatalog.model_validate(
    {
        "types": [
            {
                "type_id": "ising_ground_state",
                "title": "Ising ground state",
                "goal": "Minimise H",
                "status": "implemented",
                "inputs": ["n_spins"],
                "sources": ["local/path.md"],
                "success_criteria": [{"metric": "energy_gap", "op": "<=", "target": 0.01}],
            },
            {
                "type_id": "tm_single_point",
                "title": "Lab TM point",
                "goal": "Retrieve T and b",
                "status": "planned",
                "lab_acceptance": "mean blind r >= 0.90",
            },
            {
                "type_id": "optical_reservoir_computing",
                "title": "Optical RC",
                "goal": "Forecast chaos",
                "status": "out_of_scope",
            },
        ]
    }
)


def _spec(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "objective": "Minimise H",
        "task_type": "ising_ground_state",
        "math_model": {"description": "H = -I", "equations": ["H = -sum I_m"]},
        "success_criteria": [{"metric": "energy_gap", "op": "<=", "target": 0.01}],
        "citations": [{"card_id": "ising"}],
    }
    data.update(overrides)
    return data


def test_prompts_exist() -> None:
    for name in ("scientist", "experiment", "runner", "analyst"):
        assert "# Role" in load_prompt(name)


def test_scientist_prompt_explains_the_experiment_type_catalog() -> None:
    prompt = load_prompt("scientist")
    for word in (
        "`experiment_types`",
        "`implemented`",
        "`simulation_only`",
        "`planned`",
        "`out_of_scope`",
        "`priority`",
    ):
        assert word in prompt
    assert "lab_acceptance" in prompt and "open question that" in prompt
    assert "tagged `lab`" in prompt  # lab cards are physics, not device settings


def test_analyst_prompt_signal_diagnostics_use_catalog_names() -> None:
    from experimental_system.scientific_core.catalog import METRICS

    prompt = load_prompt("analyst")
    for metric in ("snr", "signal_level", "saturation_fraction"):
        assert f"`{metric}`" in prompt and metric in METRICS
    assert "SNR ~ sqrt(signal)" in prompt and "k^2" in prompt  # shot-noise step sizing


def test_analyst_prompt_lc_cell_rules_use_catalog_names() -> None:
    from experimental_system.scientific_core.catalog import METRICS

    prompt = load_prompt("analyst")
    for metric in ("settled", "outside_validated_range", "series_trusted_points"):
        assert f"`{metric}`" in prompt and metric in METRICS
    assert "Do NOT treat those" in prompt and "`dwell`" in prompt


def test_scientist_happy_path_pack_in_system_prompt_no_devices() -> None:
    llm = FakeLLM("scientist", [_spec()])
    spec = run_scientist(llm, PACK, ScientistInput(task=TASK), experiment_types=TYPES)
    assert spec.task_type == "ising_ground_state"
    system, user = llm.calls[0][0].content, llm.calls[0][1].content
    assert system == scientist_system_prompt(PACK)
    assert system.endswith(PACK.text) and "Card `ggs`" in system
    assert "available_metrics" in user and "# Knowledge pack" not in user
    assert "sim_laser" not in system + user and "device_id" not in system + user


def test_scientist_payload_has_compact_experiment_types() -> None:
    llm = FakeLLM("scientist", [_spec()])
    run_scientist(llm, PACK, ScientistInput(task=TASK), experiment_types=TYPES)
    user = llm.calls[0][1].content
    assert '"experiment_types"' in user
    assert "tm_single_point" in user and "mean blind r >= 0.90" in user and "planned" in user
    # inputs/outputs/sources are for humans and planning agents, not for the Scientist
    assert "local/path.md" not in user and '"inputs"' not in user


def test_scientist_unknown_card_and_metric_are_retried() -> None:
    bad = _spec(
        citations=[{"card_id": "made_up"}],
        success_criteria=[{"metric": "happiness", "op": ">", "target": 1}],
    )
    llm = FakeLLM("scientist", [bad, _spec()])
    spec = run_scientist(llm, PACK, ScientistInput(task=TASK), experiment_types=TYPES)
    assert spec.citations[0].card_id == "ising"
    feedback = llm.calls[1][-1].content
    assert "made_up" in feedback and "happiness" in feedback and "valid card ids" in feedback


def test_scientist_new_task_type_needs_an_open_question() -> None:
    new_type = _spec(task_type="speckle_memory_effect")
    with_question = _spec(
        task_type="speckle_memory_effect",
        open_questions=["speckle_memory_effect is not in the catalog: no type covers it"],
    )
    llm = FakeLLM("scientist", [new_type, with_question])
    spec = run_scientist(llm, PACK, ScientistInput(task=TASK), experiment_types=TYPES)
    assert spec.task_type == "speckle_memory_effect"  # new types stay possible (data, not enum)
    feedback = llm.calls[1][-1].content
    assert "'speckle_memory_effect' is not in the experiment type catalog" in feedback
    assert "ising_ground_state" in feedback and "tm_single_point" in feedback
    assert "optical_reservoir_computing" not in feedback  # never offered


def test_scientist_out_of_scope_type_is_rejected_even_with_an_open_question() -> None:
    rc = _spec(
        task_type="optical_reservoir_computing",
        open_questions=["optical_reservoir_computing: is it allowed?"],
    )
    llm = FakeLLM("scientist", [rc, _spec()])
    spec = run_scientist(llm, PACK, ScientistInput(task=TASK), experiment_types=TYPES)
    assert spec.task_type == "ising_ground_state"
    assert "'optical_reservoir_computing' is out of scope" in llm.calls[1][-1].content
    assert '"out_of_scope"' in llm.calls[0][1].content  # the Scientist sees the status


def test_scientist_catalog_types_need_no_open_question() -> None:
    for type_id in ("ising_ground_state", "tm_single_point"):
        llm = FakeLLM("scientist", [_spec(task_type=type_id)])
        spec = run_scientist(llm, PACK, ScientistInput(task=TASK), experiment_types=TYPES)
        assert spec.task_type == type_id and spec.open_questions == []


def test_scientist_gives_up_without_citations() -> None:
    bad = _spec(citations=[])
    with pytest.raises(AgentError, match="scientist"):
        run_scientist(
            FakeLLM("scientist", [bad, bad, bad]),
            PACK,
            ScientistInput(task=TASK),
            experiment_types=TYPES,
        )


def test_scientist_remodel_must_change_spec() -> None:
    previous = run_scientist(
        FakeLLM("scientist", [_spec()]), PACK, ScientistInput(task=TASK), experiment_types=TYPES
    )
    feedback = make_report().model_copy(
        update={"decision": Decision.REMODEL, "recommendations": ["reformulate"]}
    )
    llm = FakeLLM("scientist", [_spec(), _spec(objective="New objective")])
    inp = ScientistInput(task=TASK, previous_specification=previous, analyst_feedback=feedback)
    assert run_scientist(llm, PACK, inp, experiment_types=TYPES).objective == "New objective"
    assert "previous_specification" in llm.calls[0][1].content


def _plan(n_iterations: int = 10, devices: list[str] | None = None) -> dict[str, Any]:
    return {
        "rationale": "light on, optimise",
        "steps": [
            {
                "step_id": "s1",
                "action": "optimize",
                "description": "run optimisation",
                "devices": devices or ["sim_laser", "procedures"],
                "parameters": {"n_iterations": n_iterations},
            }
        ],
    }


def test_experiment_sees_operations_but_not_ranges(sim_registry: YamlDeviceRegistry) -> None:
    overview = str(device_overview(sim_registry))
    assert "run_ising_optimization" in overview and "maximum" not in overview
    llm = FakeLLM("experiment", [_plan(devices=["sim_laser", "laser_9000"]), _plan()])
    plan = run_experiment(llm, sim_registry, ExperimentInput(specification=make_spec()))
    assert plan.steps[0].devices == ["sim_laser", "procedures"]
    assert "laser_9000" in llm.calls[1][-1].content


def test_experiment_replan_must_change_plan(sim_registry: YamlDeviceRegistry) -> None:
    from experimental_system.schemas import ExperimentPlan

    previous = ExperimentPlan.model_validate(_plan(10))
    from experimental_system.schemas import ParameterSuggestion

    suggestion = ParameterSuggestion(
        device_id="procedures",
        operation="run_ising_optimization",
        parameter="n_iterations",
        value=200,
        reason="no plateau",
    )
    feedback = make_report().model_copy(
        update={
            "decision": Decision.REPLAN,
            "recommendations": ["more iterations"],
            "parameter_suggestions": [suggestion],
        }
    )
    llm = FakeLLM("experiment", [_plan(10), _plan(200)])
    inp = ExperimentInput(
        specification=make_spec(),
        previous_plan=previous,
        analyst_feedback=feedback,
        history=[{"iteration": 0, "decision": "REPLAN"}],
    )
    plan = run_experiment(llm, sim_registry, inp)
    assert plan.steps[0].parameters["n_iterations"] == 200
    first_context = llm.calls[0][1].content
    assert "previous_plan" in first_context and "more iterations" in first_context
    assert '"parameter_suggestions"' in first_context and '"no plateau"' in first_context
    assert "identical" in llm.calls[1][-1].content


def test_runner_gets_full_registry_and_checks_steps(sim_registry: YamlDeviceRegistry) -> None:
    from experimental_system.schemas import DeviceStatus, ExperimentPlan

    plan = ExperimentPlan.model_validate(_plan())
    wrong_step = {
        "commands": [
            {
                "step_id": "s9",
                "device_id": "sim_laser",
                "operation": "set_emission",
                "parameters": {"enabled": {"value": True}},
            }
        ]
    }
    good = {"commands": [{**wrong_step["commands"][0], "step_id": "s1"}]}
    llm = FakeLLM("runner", [wrong_step, good])
    statuses = [DeviceStatus(device_id="sim_laser", state="ok")]
    batch = run_runner(llm, sim_registry, plan, statuses)
    assert batch.commands[0].step_id == "s1"
    assert '"maximum": 50.0' in llm.calls[0][1].content  # full registry incl. ranges


def test_runner_never_sees_driver_settings(sim_registry: YamlDeviceRegistry) -> None:
    laser = sim_registry.get_device("sim_laser")
    assert laser is not None
    secret = laser.model_copy(update={"driver": {"serial_number": "XYZ123"}})
    registry = YamlDeviceRegistry(sim_registry.document.model_copy(update={"devices": [secret]}))
    good = {
        "commands": [
            {
                "step_id": "s1",
                "device_id": "sim_laser",
                "operation": "set_emission",
                "parameters": {"enabled": {"value": True}},
            }
        ]
    }
    llm = FakeLLM("runner", [good])
    run_runner(llm, registry, make_plan(), [DeviceStatus(device_id="sim_laser", state="ok")])
    prompt = llm.calls[0][1].content
    assert "set_emission" in prompt and "XYZ123" not in prompt and '"driver"' not in prompt


def _metrics(passed: bool) -> Metrics:
    criterion = SuccessCriterion(metric="objective", op="<=", target=1.0)
    observed = 0.5 if passed else 3.0
    return Metrics(
        values={"objective": observed},
        criteria=[CriterionResult(criterion=criterion, observed=observed, passed=passed)],
    )


def _analyst_input(passed: bool) -> AnalystInput:
    return AnalystInput(
        specification=make_spec(),
        plan=make_plan(),
        execution=make_execution(),
        metrics=_metrics(passed),
    )


def test_analyst_done_accepted_when_criteria_met() -> None:
    llm = FakeLLM(
        "analyst", [{"decision": "DONE", "rationale": "met", "referenced_metrics": ["objective"]}]
    )
    out = run_analyst(llm, REGISTRY, _analyst_input(True))
    assert out.report.decision is Decision.DONE and out.override_note is None


def test_analyst_done_overridden_when_criteria_not_met() -> None:
    llm = FakeLLM("analyst", [{"decision": "DONE", "rationale": "looks fine"}])
    out = run_analyst(llm, REGISTRY, _analyst_input(False))
    assert out.report.decision is Decision.REPLAN
    assert out.override_note is not None
    assert any("objective <= 1.0 (observed: 3.0)" in r for r in out.report.recommendations)


def test_analyst_unknown_referenced_metric_is_retried() -> None:
    llm = FakeLLM(
        "analyst",
        [
            {"decision": "DONE", "rationale": "x", "referenced_metrics": ["accuracy"]},
            {"decision": "DONE", "rationale": "x", "referenced_metrics": ["objective"]},
        ],
    )
    assert run_analyst(llm, REGISTRY, _analyst_input(True)).report.referenced_metrics == [
        "objective"
    ]
    assert "accuracy" in llm.calls[1][-1].content


def test_analyst_sees_series_points_and_may_reference_them() -> None:
    metrics = _metrics(True).model_copy(
        update={
            "points": [
                PointMetrics(label="up 2 Vpp", values={"voltage": 2.0, "locality_d": 0.3}),
                PointMetrics(label="down 2 Vpp", values={"voltage": 2.0, "locality_d": 0.2}),
            ]
        }
    )
    inp = AnalystInput(
        specification=make_spec(), plan=make_plan(), execution=make_execution(), metrics=metrics
    )
    llm = FakeLLM(
        "analyst",
        [{"decision": "DONE", "rationale": "x", "referenced_metrics": ["objective", "locality_d"]}],
    )
    assert run_analyst(llm, REGISTRY, inp).report.referenced_metrics[1] == "locality_d"
    user = llm.calls[0][1].content
    assert '"points"' in user and "down 2 Vpp" in user


BATCH_FLIP_RUN = DeviceCommand.model_validate(
    {
        "step_id": "s1",
        "device_id": "procedures",
        "operation": "run_ising_optimization",
        "parameters": {"algorithm": {"value": "batch_flip"}, "n_iterations": {"value": 100}},
    }
)


def _suggest(parameter: str, value: Any, unit: str | None = None, **kw: str) -> dict[str, Any]:
    return {
        "device_id": kw.get("device_id", "procedures"),
        "operation": kw.get("operation", "run_ising_optimization"),
        "parameter": parameter,
        "value": value,
        "unit": unit,
        "reason": "test",
    }


def _replan(*suggestions: dict[str, Any]) -> dict[str, Any]:
    return {
        "decision": "REPLAN",
        "rationale": "criteria not met",
        "recommendations": ["change settings"],
        "parameter_suggestions": list(suggestions),
    }


def test_analyst_gets_tunable_catalog_and_executed_commands() -> None:
    llm = FakeLLM("analyst", [_replan(_suggest("n_replicas", 4))])
    inp = _analyst_input(False)
    inp = AnalystInput(**{**inp.__dict__, "commands": [BATCH_FLIP_RUN]})
    out = run_analyst(llm, REGISTRY, inp)
    assert out.report.parameter_suggestions[0].value == 4
    context = llm.calls[0][1].content
    assert '"tunable_parameters"' in context and '"applies_to"' in context
    assert '"executed_commands"' in context and "batch_flip" in context


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (_suggest("n_replicas", 50), "outside the allowed range"),
        (_suggest("power", 10.0, "W", device_id="sim_laser", operation="set_power"), "unit"),
        (_suggest("temperature_start", 2.0), "applies only when algorithm"),
        (_suggest("warp_factor", 9), "no such device/operation/parameter"),
    ],
)
def test_invalid_suggestions_are_rejected_and_retried(bad: dict[str, Any], message: str) -> None:
    good = _replan(_suggest("n_iterations", 400))
    llm = FakeLLM("analyst", [_replan(bad), good])
    inp = AnalystInput(**{**_analyst_input(False).__dict__, "commands": [BATCH_FLIP_RUN]})
    out = run_analyst(llm, REGISTRY, inp)
    assert out.report.parameter_suggestions[0].parameter == "n_iterations"
    assert message in llm.calls[1][-1].content


def test_suggested_algorithm_switch_makes_its_parameters_applicable() -> None:
    switch = _replan(
        _suggest("algorithm", "simulated_annealing"), _suggest("temperature_start", 2.0)
    )
    inp = AnalystInput(**{**_analyst_input(False).__dict__, "commands": [BATCH_FLIP_RUN]})
    out = run_analyst(FakeLLM("analyst", [switch]), REGISTRY, inp)
    assert len(out.report.parameter_suggestions) == 2


def test_done_override_keeps_suggestions() -> None:
    done = {
        "decision": "DONE",
        "rationale": "fine",
        "parameter_suggestions": [_suggest("n_iterations", 400)],
    }
    out = run_analyst(FakeLLM("analyst", [done]), REGISTRY, _analyst_input(False))
    assert out.report.decision is Decision.REPLAN
    assert out.report.parameter_suggestions[0].value == 400
