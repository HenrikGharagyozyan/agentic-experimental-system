"""Metrics (computed in code) and the Analyst's report (produced by an LLM)."""

from enum import StrEnum
from typing import Self

from pydantic import Field, FiniteFloat, computed_field, field_validator, model_validator

from experimental_system.schemas.common import Contract, Identifier, NonEmptyStr, ScalarValue
from experimental_system.schemas.task import SuccessCriterion


class CriterionResult(Contract):
    """Deterministic evaluation of one success criterion."""

    criterion: SuccessCriterion
    observed: float | None  # None: the metric was not produced -> criterion fails
    passed: bool


class PointMetrics(Contract):
    """Numbers of one point of a series procedure (e.g. one voltage of a sweep)."""

    label: NonEmptyStr  # e.g. "up 2 Vpp"
    values: dict[Identifier, FiniteFloat] = Field(default_factory=dict)


class Metrics(Contract):
    """Numbers computed by scientific_core. Never produced by an LLM.

    ``values`` are the flat metrics that success criteria refer to; ``points`` is the
    per-point table of series procedures (voltage sweep, voltage history), for reading.
    """

    values: dict[Identifier, FiniteFloat] = Field(default_factory=dict)
    criteria: list[CriterionResult] = Field(default_factory=list)
    points: list[PointMetrics] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def all_criteria_met(self) -> bool:
        """True only if there is at least one criterion and every criterion passed."""
        return bool(self.criteria) and all(c.passed for c in self.criteria)


class Decision(StrEnum):
    DONE = "DONE"  # success criteria met, finish
    REPLAN = "REPLAN"  # adjust the experiment plan -> Experiment agent
    REMODEL = "REMODEL"  # rethink the scientific model -> Scientist agent
    ABORT = "ABORT"  # stop with an error


class ParameterSuggestion(Contract):
    """A concrete device/procedure setting the Analyst proposes for the next iteration.

    Only advice for the Experiment/Runner agents: it is checked against the registry when
    the Analyst produces it, and every resulting command still goes through the Safety
    Validator.
    """

    device_id: Identifier
    operation: Identifier
    parameter: Identifier
    value: ScalarValue
    unit: str | None = None
    reason: NonEmptyStr

    @field_validator("unit", mode="before")
    @classmethod
    def _blank_unit_is_none(cls, unit: object) -> object:
        return None if isinstance(unit, str) and not unit.strip() else unit


class AnalysisReport(Contract):
    """Output of the Analyst agent: interpretation and routing decision."""

    decision: Decision
    rationale: NonEmptyStr
    anomalies: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    referenced_metrics: list[Identifier] = Field(default_factory=list)
    parameter_suggestions: list[ParameterSuggestion] = Field(default_factory=list)
    # TODO(later, orchestrator): check that every referenced_metrics name exists in
    # Metrics.values; this needs Metrics, so it cannot be validated inside this schema.
    # TODO(later, orchestrator): decide what to do when decision == DONE but
    # Metrics.all_criteria_met is False (never finish as DONE in that case).

    @model_validator(mode="after")
    def _check_recommendations(self) -> Self:
        if self.decision in (Decision.REPLAN, Decision.REMODEL) and not self.recommendations:
            raise ValueError(f"decision {self.decision} requires at least one recommendation")
        return self
