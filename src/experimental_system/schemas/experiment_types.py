"""Catalog of experiment (task) types: data the Scientist chooses ``task_type`` from.

The catalog is data (``configs/experiment_types.yaml``), not a closed enum: a new type can
be added without code changes, and the Scientist may still propose a type that is not in
the catalog (it must then raise an open question).
"""

from collections import Counter
from typing import Literal

from pydantic import Field, model_validator

from experimental_system.schemas.common import Contract, Identifier, NonEmptyStr
from experimental_system.schemas.task import SuccessCriterion

# - implemented:     runs end-to-end in our system now (today: on the simulation backend);
#                    its success criteria are computable from measurements alone.
# - simulation_only: runs end-to-end, but only the simulator can judge success
#                    (a criterion needs a ground truth such as the true transmission matrix).
# - planned:         described (goal, inputs, outputs, lab acceptance), not runnable yet.
# - out_of_scope:    the lab decided not to do it in this system; kept for the record, the
#                    Scientist must not choose it (enforced in code).
ExperimentTypeStatus = Literal["implemented", "simulation_only", "planned", "out_of_scope"]
RUNNABLE_STATUSES = frozenset({"implemented", "simulation_only"})

# - main: part of the lab's main cycle (registration -> TM -> Ising);
# - low:  runs, but only outside the main cycle, when a task asks for it explicitly.
ExperimentTypePriority = Literal["main", "low"]


class ExperimentType(Contract):
    """One kind of experiment: what it is for, what goes in and out, how success is judged."""

    type_id: Identifier
    title: NonEmptyStr
    goal: NonEmptyStr
    status: ExperimentTypeStatus
    priority: ExperimentTypePriority = "main"
    inputs: list[NonEmptyStr] = Field(default_factory=list)
    outputs: list[NonEmptyStr] = Field(default_factory=list)
    # Typical machine-checkable criteria. Metric names must exist in the scientific core's
    # metric catalog (checked by the loader, which knows that catalog).
    success_criteria: list[SuccessCriterion] = Field(default_factory=list)
    # The lab's own acceptance rule, as text. Not checked in code: our scientific core may
    # not compute it yet (e.g. blind Pearson r of a TM fit).
    lab_acceptance: str | None = None
    sources: list[NonEmptyStr] = Field(default_factory=list)  # paths / papers it is based on
    notes: list[NonEmptyStr] = Field(default_factory=list)

    @model_validator(mode="after")
    def _runnable_types_have_criteria(self) -> "ExperimentType":
        if self.status in RUNNABLE_STATUSES and not self.success_criteria:
            raise ValueError(
                f"{self.type_id}: a runnable type ({self.status}) needs success_criteria"
            )
        return self


class ExperimentTypeCatalog(Contract):
    """All known experiment types; ids are unique."""

    types: list[ExperimentType] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> "ExperimentTypeCatalog":
        counts = Counter(t.type_id for t in self.types)
        duplicates = sorted(type_id for type_id, n in counts.items() if n > 1)
        if duplicates:
            raise ValueError(f"duplicate experiment type ids: {duplicates}")
        return self

    @property
    def ids(self) -> frozenset[str]:
        return frozenset(t.type_id for t in self.types)

    def get(self, type_id: str) -> ExperimentType | None:
        return next((t for t in self.types if t.type_id == type_id), None)
