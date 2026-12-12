"""Memory between iterations: compact summaries of past cycles for the agents."""

from collections.abc import Sequence
from typing import Any

from experimental_system.devices.registry import DeviceRegistry
from experimental_system.schemas.analysis import Metrics
from experimental_system.schemas.devices import DeviceCommand
from experimental_system.schemas.execution import ExecutionResult
from experimental_system.schemas.plan import ExperimentPlan
from experimental_system.schemas.state import IterationRecord


def plan_summary(plan: ExperimentPlan) -> dict[str, Any]:
    return {
        "rationale": plan.rationale,
        "steps": [
            {
                "step_id": s.step_id,
                "action": s.action,
                "devices": s.devices,
                "parameters": s.parameters,
            }
            for s in plan.steps
        ],
    }


def metrics_summary(metrics: Metrics) -> dict[str, Any]:
    return {
        "values": metrics.values,
        "criteria": [
            {
                "metric": c.criterion.metric,
                "op": c.criterion.op,
                "target": c.criterion.target,
                "observed": c.observed,
                "passed": c.passed,
            }
            for c in metrics.criteria
        ],
        "all_criteria_met": metrics.all_criteria_met,
        **(
            {"points": [{"label": pt.label, **pt.values} for pt in metrics.points]}
            if metrics.points
            else {}
        ),
    }


def execution_summary(execution: ExecutionResult) -> dict[str, Any]:
    """Status, errors and scalar measurements - never arrays (data_refs only by name)."""
    return {
        "backend": execution.backend,
        "status": execution.status.value,
        "errors": [e.message for e in execution.errors],
        "measurements": [
            {
                "step_id": m.step_id,
                "name": m.name,
                **({"value": m.value, "unit": m.unit} if m.data_ref is None else {"array": True}),
            }
            for m in execution.measurements
        ],
    }


def iteration_summaries(history: list[IterationRecord]) -> list[dict[str, Any]]:
    out = []
    for record in history:
        entry: dict[str, Any] = {"iteration": record.iteration}
        if record.plan is not None:
            entry["plan"] = plan_summary(record.plan)
        if record.execution is not None:
            entry["execution_status"] = record.execution.status.value
            entry["execution_errors"] = [e.message for e in record.execution.errors]
        if record.metrics is not None:
            entry["metrics"] = metrics_summary(record.metrics)
        if record.analysis is not None:
            entry["decision"] = record.analysis.decision.value
            entry["analyst_rationale"] = record.analysis.rationale
            entry["recommendations"] = record.analysis.recommendations
            entry["parameter_suggestions"] = [
                s.model_dump(mode="json") for s in record.analysis.parameter_suggestions
            ]
        out.append(entry)
    return out


def commands_summary(commands: Sequence[DeviceCommand]) -> list[dict[str, Any]]:
    """The executed commands with their actual parameter values (what really ran)."""
    return [
        {
            "step_id": c.step_id,
            "device_id": c.device_id,
            "operation": c.operation,
            "parameters": {k: {"value": p.value, "unit": p.unit} for k, p in c.parameters.items()},
        }
        for c in commands
    ]


def tunable_parameters(registry: DeviceRegistry) -> list[dict[str, Any]]:
    """Every settable parameter with unit, range, choices, default and applies_to."""
    out = []
    for device in registry.list_devices():
        for op in device.operations:
            for p in op.parameters:
                entry: dict[str, Any] = {
                    "device_id": device.device_id,
                    "operation": op.name,
                    "parameter": p.name,
                    "kind": p.kind,
                    "unit": p.unit,
                }
                if p.minimum is not None or p.maximum is not None:
                    entry["range"] = [p.minimum, p.maximum]
                if p.choices:
                    entry["choices"] = p.choices
                if p.default is not None:
                    entry["default"] = p.default
                if p.applies_to:
                    entry["applies_to"] = p.applies_to
                out.append(entry)
    return out
