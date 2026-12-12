"""Plan / result contract v1 with the lab executor (``lab_executor/``), as Pydantic models.

The lab executor runs on the lab PC under Python 3.9 without Pydantic; it reads and writes
the same JSON with its own strict loader (``lab_executor/src/lab_executor/plan.py`` and
``result.py``). Both sides are tested against ``lab_executor/examples``: a change of the
format must change both, and ``format_version`` with it.

A plan folder::

    plan.json            LabPlan
    detectors.npy        (K, 2) window centres (x, y), if the plan captures frames
    masks/0002.npy       2-D uint8 SLM masks, referenced by steps
    result.json          LabResult, written by the executor (always, also on errors)
    windows.npy, captures.jsonl, frames/full_<step>.npy, commands.jsonl  (executor data)
"""

from typing import Annotated, Any, Final, Literal, Self

from pydantic import AwareDatetime, Field, StringConstraints, model_validator

from experimental_system.schemas.common import Contract, Identifier, NonEmptyStr

PLAN_FORMAT: Final = "expsys.lab_plan"
RESULT_FORMAT: Final = "expsys.lab_result"
FORMAT_VERSION: Final = 1
PLAN_FILE = "plan.json"
RESULT_FILE = "result.json"

# run and batch ids double as folder names on Windows
Name = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")]
# a .npy file inside the plan folder, "/"-separated
_SEGMENT = r"[A-Za-z0-9_-][A-Za-z0-9_.-]*"  # never "", "." or ".."
RelativeNpy = Annotated[str, StringConstraints(pattern=rf"^{_SEGMENT}(/{_SEGMENT})*\.npy$")]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Value = bool | int | float | str

ResultStatus = Literal["SUCCESS", "PARTIAL", "FAILED", "REJECTED", "DECLINED", "DRY_RUN"]
StepStatus = Literal["done", "failed", "skipped", "dry_run"]


class LabParam(Contract):
    value: Value
    unit: str | None = None


class LabStep(Contract):
    index: int = Field(ge=0)
    step_id: Identifier
    device_id: Identifier
    operation: Identifier
    parameters: dict[Identifier, LabParam] = Field(default_factory=dict)
    arrays: dict[Identifier, RelativeNpy] = Field(default_factory=dict)


class LabDetectors(Contract):
    centres: RelativeNpy
    half_window_px: float = Field(gt=0, le=64)  # 1.5 = the lab's 3 x 3 pixel windows


class LabPlan(Contract):
    format: Literal["expsys.lab_plan"] = PLAN_FORMAT
    format_version: Literal[1] = FORMAT_VERSION
    run_id: Name
    batch_id: Name
    created_at: AwareDatetime
    registry_sha256: Sha256
    detectors: LabDetectors | None = None
    steps: list[LabStep] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_order(self) -> Self:
        if [s.index for s in self.steps] != list(range(len(self.steps))):
            raise ValueError("step indices must be 0, 1, 2, ... in order")
        return self


class LabMeasurement(Contract):
    name: Identifier
    value: float
    unit: str | None = None


class LabStepResult(Contract):
    index: int = Field(ge=0)
    step_id: Identifier
    device_id: Identifier
    operation: Identifier
    status: StepStatus
    started_at: AwareDatetime | None = None
    finished_at: AwareDatetime | None = None
    measurements: list[LabMeasurement] = Field(default_factory=list)
    error: str | None = None


class LabExecutorInfo(Contract):
    version: NonEmptyStr
    python: NonEmptyStr
    devices: Literal["real", "fake"]
    dry_run: bool


class LabOperator(Contract):
    asked: bool
    answer: str | None = None
    answered_at: AwareDatetime | None = None


class LabData(Contract):
    windows: RelativeNpy | None = None
    captures: str | None = None
    full_frame: RelativeNpy | None = None


class LabShutdown(Contract):
    reason: NonEmptyStr
    at: AwareDatetime
    actions: dict[str, str]
    operator_notice: str | None = None


class LabResult(Contract):
    format: Literal["expsys.lab_result"]
    format_version: Literal[1]
    run_id: str  # not Name: a plan that failed to load is reported under its folder name
    batch_id: str
    executor: LabExecutorInfo
    status: ResultStatus
    operator: LabOperator
    started_at: AwareDatetime
    finished_at: AwareDatetime
    steps: list[LabStepResult] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    data: LabData
    shutdown: LabShutdown | None = None


def dump_plan(plan: LabPlan) -> dict[str, Any]:
    """JSON of plan.json (times with offset, as the executor writes them)."""
    data: dict[str, Any] = plan.model_dump(mode="json")
    return data
