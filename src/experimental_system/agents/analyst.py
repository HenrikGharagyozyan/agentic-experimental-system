"""Analyst agent: specification + Metrics + execution summary -> AnalysisReport.

Code rules after the LLM:
- every referenced metric must exist in Metrics.values (else retry);
- every parameter suggestion must be valid for the Device Registry: known parameter,
  type, exact unit, range, applies_to (else retry). Suggestions are only advice: commands
  built from them are still checked by the Safety Validator;
- DONE is accepted only if Metrics.all_criteria_met; otherwise it becomes REPLAN with a
  code-generated recommendation listing the failed criteria.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from experimental_system.agents.common import ask_checked, load_prompt
from experimental_system.agents.context import (
    commands_summary,
    execution_summary,
    metrics_summary,
    plan_summary,
    tunable_parameters,
)
from experimental_system.devices.registry import DeviceRegistry
from experimental_system.devices.validator import check_applicability, check_value
from experimental_system.llm.base import LLMClient
from experimental_system.schemas.analysis import (
    AnalysisReport,
    Decision,
    Metrics,
    ParameterSuggestion,
)
from experimental_system.schemas.common import ScalarValue
from experimental_system.schemas.devices import DeviceCommand
from experimental_system.schemas.execution import ExecutionResult
from experimental_system.schemas.plan import ExperimentPlan
from experimental_system.schemas.task import ScientificSpecification


@dataclass(frozen=True)
class AnalystInput:
    specification: ScientificSpecification
    plan: ExperimentPlan
    execution: ExecutionResult
    metrics: Metrics
    commands: Sequence[DeviceCommand] = ()  # what was actually executed
    history: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class AnalystOutput:
    report: AnalysisReport
    override_note: str | None = None  # set when code changed the LLM's decision


def check_suggestions(
    registry: DeviceRegistry,
    suggestions: Sequence[ParameterSuggestion],
    executed: Sequence[DeviceCommand] = (),
) -> list[str]:
    """Problems of the suggestions against the registry (empty list = all valid).

    For applies_to the condition value comes from the suggestions themselves, else from
    the last executed command of the same operation, else from the registry default.
    """
    problems = []
    for s in suggestions:
        where = f"suggestion {s.device_id}.{s.operation}.{s.parameter}"
        device = registry.get_device(s.device_id)
        op = device.operation(s.operation) if device else None
        spec = op.parameter(s.parameter) if op else None
        if device is None or op is None or spec is None:
            problems.append(f"{where}: no such device/operation/parameter in the registry")
            continue
        problems += [f"{where}: {v.message}" for v in check_value(spec, s.value, s.unit)]
        context: dict[str, ScalarValue] = {}
        for c in executed:
            if (c.device_id, c.operation) == (s.device_id, s.operation):
                context = {k: p.value for k, p in c.parameters.items()}
        for other in suggestions:
            if (other.device_id, other.operation) == (s.device_id, s.operation):
                context[other.parameter] = other.value
        problem = check_applicability(op, s.parameter, context)
        if problem is not None:
            problems.append(f"{where}: {problem.message}")
    return problems


def run_analyst(llm: LLMClient, registry: DeviceRegistry, inp: AnalystInput) -> AnalystOutput:
    payload: dict[str, Any] = {
        "specification": inp.specification,
        "plan": plan_summary(inp.plan),
        "executed_commands": commands_summary(inp.commands),
        "execution": execution_summary(inp.execution),
        "metrics": metrics_summary(inp.metrics),
        # Only to make suggestions concrete; safety is still enforced by the validator.
        "tunable_parameters": tunable_parameters(registry),
    }
    if inp.history:
        payload["history"] = inp.history
    available = set(inp.metrics.values) | {k for pt in inp.metrics.points for k in pt.values}

    def check(report: AnalysisReport) -> list[str]:
        problems = [
            f"referenced metric {name!r} was not computed; available: {sorted(available)}"
            for name in report.referenced_metrics
            if name not in available
        ]
        return problems + check_suggestions(registry, report.parameter_suggestions, inp.commands)

    report = ask_checked(
        llm,
        agent="analyst",
        system=load_prompt("analyst"),
        payload=payload,
        response_model=AnalysisReport,
        check=check,
    )
    if report.decision is Decision.DONE and not inp.metrics.all_criteria_met:
        failed = [
            f"{c.criterion.metric} {c.criterion.op} {c.criterion.target} "
            f"(observed: {'missing' if c.observed is None else c.observed})"
            for c in inp.metrics.criteria
            if not c.passed
        ] or ["no success criteria were evaluated"]
        note = "Analyst chose DONE, but not all success criteria are met -> REPLAN (code rule)."
        report = AnalysisReport(
            decision=Decision.REPLAN,
            rationale=f"{report.rationale}\n[{note}]",
            anomalies=report.anomalies,
            recommendations=[
                *report.recommendations,
                "Unmet success criteria: " + "; ".join(failed),
            ],
            referenced_metrics=report.referenced_metrics,
            parameter_suggestions=report.parameter_suggestions,
        )
        return AnalystOutput(report=report, override_note=note)
    return AnalystOutput(report=report)
