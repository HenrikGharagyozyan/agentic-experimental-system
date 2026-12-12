"""result.json, contract version 1, and the timestamps the executor records.

The executor writes result.json into the plan folder once, atomically, when the plan is
finished (or rejected / declined); a reader never sees half a file. The experimental
system's LabBackend reads it with its own (Pydantic) model of the same contract.
"""

import platform
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from lab_executor import FORMAT_VERSION, __version__
from lab_executor.fsutil import write_json_atomic

RESULT_FORMAT = "expsys.lab_result"
RESULT_FILE = "result.json"

# run status
SUCCESS = "SUCCESS"  # every step done
PARTIAL = "PARTIAL"  # some steps done, then a step failed (later steps skipped)
FAILED = "FAILED"  # the first step to touch a device failed, or the session broke
REJECTED = "REJECTED"  # the plan failed its checks: no device was touched
DECLINED = "DECLINED"  # the operator did not answer "yes": no device was touched
DRY_RUN = "DRY_RUN"  # --dry-run: commands printed, no device was touched

# step status
DONE = "done"
STEP_FAILED = "failed"
SKIPPED = "skipped"
STEP_DRY_RUN = "dry_run"


def now_iso() -> str:
    """Wall-clock time with offset, millisecond precision (lab logs are in Asia/Yerevan)."""
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


def monotonic() -> float:
    return time.monotonic()


@dataclass
class Measurement:
    name: str
    value: float
    unit: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "value": self.value, "unit": self.unit}


@dataclass
class StepResult:
    index: int
    step_id: str
    device_id: str
    operation: str
    status: str = SKIPPED
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    measurements: list[Measurement] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "step_id": self.step_id,
            "device_id": self.device_id,
            "operation": self.operation,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "measurements": [m.to_dict() for m in self.measurements],
            "error": self.error,
        }


@dataclass
class Result:
    run_id: str
    batch_id: str
    devices: str  # "real" | "fake"
    dry_run: bool
    started_at: str
    status: str = FAILED
    finished_at: Optional[str] = None
    operator_asked: bool = False
    operator_answer: Optional[str] = None
    operator_answered_at: Optional[str] = None
    steps: list[StepResult] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)  # plan-level: rejection reasons, aborts
    # batch data files relative to the plan folder (None: not produced)
    windows: Optional[str] = None  # .npy (captures, K): mean of every detector window
    captures: Optional[str] = None  # .jsonl: one line per capture (step, time, counter)
    full_frame: Optional[str] = None  # .npy: the batch's first full camera frame
    # filled when devices were closed during this plan (end of session or an emergency)
    shutdown: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": RESULT_FORMAT,
            "format_version": FORMAT_VERSION,
            "run_id": self.run_id,
            "batch_id": self.batch_id,
            "executor": {
                "version": __version__,
                "python": platform.python_version(),
                "devices": self.devices,
                "dry_run": self.dry_run,
            },
            "status": self.status,
            "operator": {
                "asked": self.operator_asked,
                "answer": self.operator_answer,
                "answered_at": self.operator_answered_at,
            },
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "steps": [s.to_dict() for s in self.steps],
            "errors": list(self.errors),
            "data": {
                "windows": self.windows,
                "captures": self.captures,
                "full_frame": self.full_frame,
            },
            "shutdown": self.shutdown,
        }

    def write(self, directory: Path) -> Path:
        if self.finished_at is None:
            self.finished_at = now_iso()
        path = directory / RESULT_FILE
        write_json_atomic(path, self.to_dict())
        return path
