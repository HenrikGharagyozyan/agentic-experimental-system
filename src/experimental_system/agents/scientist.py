"""Scientist agent: task + knowledge pack (in the system prompt) -> ScientificSpecification.

Does not see devices. Must cite knowledge cards by id; criteria use catalog metrics only.
Chooses ``task_type`` from the experiment type catalog (sent in the user payload).
"""

from dataclasses import dataclass, field
from typing import Any

from experimental_system.agents.common import ask_checked, load_prompt
from experimental_system.knowledge.cards import KnowledgePack
from experimental_system.llm.base import LLMClient
from experimental_system.schemas.analysis import AnalysisReport
from experimental_system.schemas.experiment_types import ExperimentTypeCatalog
from experimental_system.schemas.task import ScientificSpecification, TaskRequest
from experimental_system.scientific_core.catalog import METRICS


@dataclass(frozen=True)
class ScientistInput:
    task: TaskRequest
    previous_specification: ScientificSpecification | None = None
    analyst_feedback: AnalysisReport | None = None  # set on REMODEL
    history: list[dict[str, Any]] = field(default_factory=list)


def scientist_system_prompt(pack: KnowledgePack) -> str:
    """The Scientist's full system prompt: role instructions + the whole knowledge pack."""
    return f"{load_prompt('scientist').rstrip()}\n\n{pack.text}"


# What the Scientist needs to choose a type; inputs/outputs/sources are for humans and the
# planning agents, and the sources point to local files the LLM cannot read.
_TYPE_FIELDS = {
    "type_id",
    "title",
    "goal",
    "status",
    "priority",
    "success_criteria",
    "lab_acceptance",
    "notes",
}


def experiment_types_payload(catalog: ExperimentTypeCatalog) -> list[dict[str, Any]]:
    """Compact view of the experiment type catalog for the Scientist's payload."""
    return [
        t.model_dump(mode="json", include=_TYPE_FIELDS, exclude_none=True) for t in catalog.types
    ]


def run_scientist(
    llm: LLMClient,
    pack: KnowledgePack,
    inp: ScientistInput,
    *,
    experiment_types: ExperimentTypeCatalog,
) -> ScientificSpecification:
    payload: dict[str, Any] = {
        "task": inp.task,
        "available_metrics": {name: info.description for name, info in METRICS.items()},
        "experiment_types": experiment_types_payload(experiment_types),
    }
    if inp.previous_specification is not None:
        payload["previous_specification"] = inp.previous_specification
    if inp.analyst_feedback is not None:
        payload["analyst_feedback"] = {
            "decision": inp.analyst_feedback.decision.value,
            "rationale": inp.analyst_feedback.rationale,
            "recommendations": inp.analyst_feedback.recommendations,
        }
    if inp.history:
        payload["history"] = inp.history
    known = pack.card_ids

    def check(spec: ScientificSpecification) -> list[str]:
        problems = []
        for c in spec.citations:
            if c.card_id not in known:
                problems.append(
                    f"citation {c.card_id!r} is not a card of the knowledge pack; "
                    f"valid card ids: {sorted(known)}"
                )
        if not spec.citations:
            problems.append("cite at least one knowledge card you rely on (by card_id)")
        for criterion in spec.success_criteria:
            if criterion.metric not in METRICS:
                problems.append(
                    f"success criterion uses unknown metric {criterion.metric!r}; "
                    f"use only: {sorted(METRICS)}"
                )
        in_scope = sorted(t.type_id for t in experiment_types.types if t.status != "out_of_scope")
        chosen = experiment_types.get(spec.task_type)
        if chosen is not None and chosen.status == "out_of_scope":
            problems.append(
                f"task_type {spec.task_type!r} is out of scope: the lab decided not to do this "
                "experiment in this system. Choose an in-scope type and state in "
                "open_questions that the requested experiment is out of scope"
            )
        if spec.task_type not in experiment_types.ids and not any(
            spec.task_type in question for question in spec.open_questions
        ):
            problems.append(
                f"task_type {spec.task_type!r} is not in the experiment type catalog; choose "
                f"one of {in_scope}, or keep the new type and add an "
                f"open question that names {spec.task_type!r} and says why no catalog type fits"
            )
        if (
            inp.analyst_feedback is not None
            and inp.previous_specification is not None
            and spec == inp.previous_specification
        ):
            problems.append("REMODEL requires a changed specification; do not repeat it unchanged")
        return problems

    return ask_checked(
        llm,
        agent="scientist",
        system=scientist_system_prompt(pack),
        payload=payload,
        response_model=ScientificSpecification,
        check=check,
    )
