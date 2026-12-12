"""plan.json, contract version 1: read strictly, reject anything unexpected.

A plan is one batch of device steps written by the experimental system's LabBackend into
its own folder (plan.json plus the .npy files it references). Nothing here touches a
device: a plan that fails here is rejected before any device is opened.

    {
      "format": "expsys.lab_plan", "format_version": 1,
      "run_id": "...", "batch_id": "...", "created_at": "2026-12-13T10:15:00+04:00",
      "registry_sha256": "<sha256 of registry/lab.json>",
      "detectors": {"centres": "detectors.npy", "half_window_px": 1.5} | null,
      "steps": [{"index": 0, "step_id": "s1", "device_id": "lab_generator",
                 "operation": "set_voltage",
                 "parameters": {"amplitude": {"value": 3.0, "unit": "Vpp"}},
                 "arrays": {}}, ...]
    }
"""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

from lab_executor import FORMAT_VERSION

PLAN_FORMAT = "expsys.lab_plan"
PLAN_FILE = "plan.json"

Value = Union[bool, int, float, str]

_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_]*$")  # device, operation, parameter, step ids
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")  # run and batch ids (folder names)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class PlanError(ValueError):
    """The plan does not follow the contract; nothing was executed."""


@dataclass(frozen=True)
class Param:
    value: Value
    unit: Optional[str]


@dataclass(frozen=True)
class Step:
    index: int
    step_id: str
    device_id: str
    operation: str
    parameters: dict[str, Param]
    arrays: dict[str, str]  # name -> .npy path relative to the plan folder

    def describe(self) -> str:
        params = ", ".join(
            f"{k}={p.value}{' ' + p.unit if p.unit else ''}" for k, p in self.parameters.items()
        )
        files = ", ".join(f"{k}={v}" for k, v in self.arrays.items())
        inside = ", ".join(x for x in (params, files) if x)
        return f"#{self.index} [{self.step_id}] {self.device_id}.{self.operation}({inside})"


@dataclass(frozen=True)
class Detectors:
    """Camera windows whose means are stored per capture (experiment geometry, not devices)."""

    centres: str  # .npy, shape (K, 2): window centres (x, y) in camera pixels
    half_window_px: float  # 1.5 = the lab's 3 x 3 pixel windows


@dataclass(frozen=True)
class Plan:
    directory: Path
    run_id: str
    batch_id: str
    created_at: str
    registry_sha256: str
    detectors: Optional[Detectors]
    steps: tuple[Step, ...]

    def array(self, ref: str) -> "np.ndarray[Any, Any]":
        """Load an attached .npy (never pickles)."""
        loaded: np.ndarray[Any, Any] = np.load(self.directory / ref, allow_pickle=False)
        return loaded


def _reject_constant(name: str) -> None:
    raise PlanError(f"{name} is not a number allowed in a plan")


def _keys(obj: Any, where: str, required: set[str], optional: frozenset[str] = frozenset()) -> None:
    if not isinstance(obj, dict):
        raise PlanError(f"{where}: expected an object")
    missing = sorted(required - obj.keys())
    unknown = sorted(obj.keys() - required - optional)
    if missing:
        raise PlanError(f"{where}: missing {', '.join(missing)}")
    if unknown:
        raise PlanError(f"{where}: unknown {', '.join(unknown)}")


def _text(value: Any, where: str, pattern: "Optional[re.Pattern[str]]" = None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PlanError(f"{where}: expected a non-empty string")
    if pattern is not None and not pattern.match(value):
        raise PlanError(f"{where}: {value!r} has an invalid form")
    return value


def _relative_file(directory: Path, ref: Any, where: str) -> str:
    """A .npy file inside the plan folder: no absolute paths, no '..', no backslashes."""
    path = _text(ref, where)
    parts = path.split("/")
    if (
        "\\" in path
        or ":" in path
        or path.startswith("/")
        or any(p in ("", ".", "..") for p in parts)
        or not path.endswith(".npy")
    ):
        raise PlanError(f"{where}: {path!r} must be a relative .npy path inside the plan folder")
    if not (directory / path).is_file():
        raise PlanError(f"{where}: {path!r} does not exist")
    return path


def _param(obj: Any, where: str) -> Param:
    _keys(obj, where, {"value"}, frozenset({"unit"}))
    value = obj["value"]
    if not isinstance(value, (bool, int, float, str)):
        raise PlanError(f"{where}: value must be a number, a boolean or a string")
    if isinstance(value, float) and not math.isfinite(value):
        raise PlanError(f"{where}: value must be finite")
    unit = obj.get("unit")
    if unit is not None and not isinstance(unit, str):
        raise PlanError(f"{where}: unit must be a string or null")
    return Param(value, unit if unit else None)


def _step(obj: Any, position: int, directory: Path) -> Step:
    where = f"steps[{position}]"
    _keys(obj, where, {"index", "step_id", "device_id", "operation", "parameters", "arrays"})
    if obj["index"] != position or isinstance(obj["index"], bool):
        raise PlanError(f"{where}: index must be {position} (steps in order, from 0)")
    params = obj["parameters"]
    arrays = obj["arrays"]
    if not isinstance(params, dict) or not isinstance(arrays, dict):
        raise PlanError(f"{where}: parameters and arrays must be objects")
    return Step(
        index=position,
        step_id=_text(obj["step_id"], f"{where}.step_id", _IDENTIFIER),
        device_id=_text(obj["device_id"], f"{where}.device_id", _IDENTIFIER),
        operation=_text(obj["operation"], f"{where}.operation", _IDENTIFIER),
        parameters={
            _text(k, f"{where}.parameters", _IDENTIFIER): _param(v, f"{where}.parameters.{k}")
            for k, v in params.items()
        },
        arrays={
            _text(k, f"{where}.arrays", _IDENTIFIER): _relative_file(
                directory, v, f"{where}.arrays.{k}"
            )
            for k, v in arrays.items()
        },
    )


def _detectors(obj: Any, directory: Path) -> Optional[Detectors]:
    if obj is None:
        return None
    _keys(obj, "detectors", {"centres", "half_window_px"})
    half = obj["half_window_px"]
    if isinstance(half, bool) or not isinstance(half, (int, float)) or not 0 < half <= 64:
        raise PlanError("detectors.half_window_px must be a number in (0, 64]")
    return Detectors(_relative_file(directory, obj["centres"], "detectors.centres"), float(half))


def load_plan(directory: Path) -> Plan:
    """Read and check ``directory/plan.json``; raise PlanError on any deviation."""
    path = directory / PLAN_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except OSError as exc:
        raise PlanError(f"cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise PlanError(f"{path} is not valid JSON: {exc}") from exc
    _keys(
        data,
        "plan",
        {
            "format",
            "format_version",
            "run_id",
            "batch_id",
            "created_at",
            "registry_sha256",
            "detectors",
            "steps",
        },
    )
    if data["format"] != PLAN_FORMAT:
        raise PlanError(f"format must be {PLAN_FORMAT!r}, got {data['format']!r}")
    if data["format_version"] != FORMAT_VERSION or isinstance(data["format_version"], bool):
        raise PlanError(
            f"format_version {data['format_version']!r} is not supported "
            f"(this executor reads version {FORMAT_VERSION})"
        )
    steps = data["steps"]
    if not isinstance(steps, list) or not steps:
        raise PlanError("steps must be a non-empty list")
    return Plan(
        directory=directory,
        run_id=_text(data["run_id"], "run_id", _NAME),
        batch_id=_text(data["batch_id"], "batch_id", _NAME),
        created_at=_text(data["created_at"], "created_at"),
        registry_sha256=_text(data["registry_sha256"], "registry_sha256", _SHA256),
        detectors=_detectors(data["detectors"], directory),
        steps=tuple(_step(s, i, directory) for i, s in enumerate(steps)),
    )
