"""Second line of defence: every plan step is checked against the lab registry here.

Independent of the experimental system's Safety Validator (which checked the same plan
before writing it): this is a separate implementation reading the executor's own copy of
the registry, ``registry/lab.json`` (exported from ``configs/devices/lab.yaml`` by
``expsys lab-registry``). Out-of-range values are rejected, never clamped; the unit must
match exactly, it is never converted. Any problem in any step rejects the whole plan.
"""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from lab_executor.plan import Plan, Step, Value

REGISTRY_FORMAT = "expsys.lab_registry"
REGISTRY_FORMAT_VERSION = 1
DEFAULT_REGISTRY = Path(__file__).resolve().parents[2] / "registry" / "lab.json"

# Array files an operation needs (name -> meaning); every other operation takes none.
ARRAY_SLOTS: dict[tuple[str, str], tuple[str, ...]] = {
    ("lab_slm", "show_mask"): ("mask",),  # uint8 phase codes, shape checked by the SLM driver
}


class RegistryFileError(ValueError):
    """registry/lab.json is missing or not an export of the expected format."""


@dataclass(frozen=True)
class ParamSpec:
    name: str
    kind: str  # float | int | bool | choice
    unit: Optional[str]
    minimum: Optional[float]
    maximum: Optional[float]
    choices: Optional[tuple[str, ...]]
    required: bool
    default: Optional[Value]
    applies_to: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class OperationSpec:
    name: str
    read_only: bool
    parameters: dict[str, ParamSpec]


@dataclass(frozen=True)
class DeviceSpec:
    device_id: str
    kind: str
    driver: dict[str, Value]
    operations: dict[str, OperationSpec]


@dataclass(frozen=True)
class Registry:
    name: str
    verified_by: Optional[str]
    devices: dict[str, DeviceSpec]
    sha256: str  # of the file's text with LF line ends (the hash plans carry)

    def operation(self, step: Step) -> Optional[OperationSpec]:
        device = self.devices.get(step.device_id)
        return None if device is None else device.operations.get(step.operation)

    def is_read_only(self, step: Step) -> bool:
        operation = self.operation(step)
        return operation is not None and operation.read_only

    def resolved(self, step: Step) -> dict[str, Value]:
        """The step's parameter values with registry defaults filled in (checked steps only)."""
        operation = self.operation(step)
        values: dict[str, Value] = {}
        for spec in operation.parameters.values() if operation is not None else ():
            given = step.parameters.get(spec.name)
            if given is not None:
                values[spec.name] = given.value
            elif spec.default is not None:
                values[spec.name] = spec.default
        for name, param in step.parameters.items():  # unknown ones, for messages only
            values.setdefault(name, param.value)
        return values


def _param(raw: dict[str, Any]) -> ParamSpec:
    choices = raw.get("choices")
    return ParamSpec(
        name=raw["name"],
        kind=raw["kind"],
        unit=raw.get("unit"),
        minimum=raw.get("minimum"),
        maximum=raw.get("maximum"),
        choices=tuple(choices) if choices is not None else None,
        required=bool(raw.get("required", True)),
        default=raw.get("default"),
        applies_to={k: tuple(v) for k, v in (raw.get("applies_to") or {}).items()},
    )


def load_registry(path: Path = DEFAULT_REGISTRY) -> Registry:
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise RegistryFileError(f"cannot read the lab registry {path}: {exc}") from exc
    # git on Windows may check the file out with CRLF: hash the LF text, like the exporter
    text = raw_bytes.decode("utf-8").replace("\r\n", "\n")
    try:
        data = json.loads(text)
        if data["format"] != REGISTRY_FORMAT or data["format_version"] != REGISTRY_FORMAT_VERSION:
            raise RegistryFileError(
                f"{path}: not an {REGISTRY_FORMAT} v{REGISTRY_FORMAT_VERSION} export"
            )
        doc = data["registry"]
        devices = {
            d["device_id"]: DeviceSpec(
                device_id=d["device_id"],
                kind=d["kind"],
                driver=dict(d.get("driver") or {}),
                operations={
                    o["name"]: OperationSpec(
                        name=o["name"],
                        read_only=bool(o.get("read_only", False)),
                        parameters={p["name"]: _param(p) for p in o.get("parameters", [])},
                    )
                    for o in d["operations"]
                },
            )
            for d in doc["devices"]
        }
        if doc.get("simulation_only", True):
            raise RegistryFileError(f"{path}: a simulation-only registry is never used here")
        return Registry(
            name=doc["name"],
            verified_by=doc.get("verified_by"),
            devices=devices,
            sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        )
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, RegistryFileError):
            raise
        raise RegistryFileError(f"{path}: malformed lab registry export: {exc!r}") from exc


def _check_value(spec: ParamSpec, value: Value, unit: Optional[str]) -> Optional[str]:
    name = spec.name
    if unit != spec.unit:
        return f"{name}: unit {unit!r} given, the registry requires {spec.unit!r}"
    if spec.kind == "bool":
        return None if isinstance(value, bool) else f"{name}: expected true/false, got {value!r}"
    if spec.kind == "choice":
        if not isinstance(value, str) or value not in (spec.choices or ()):
            return f"{name}: {value!r} is not one of {list(spec.choices or ())}"
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"{name}: expected a number, got {value!r}"
    if spec.kind == "int" and not isinstance(value, int):
        return f"{name}: expected an integer, got {value!r}"
    if not math.isfinite(float(value)):
        return f"{name}: not finite"
    low = spec.minimum if spec.minimum is not None else -math.inf
    high = spec.maximum if spec.maximum is not None else math.inf
    if not low <= value <= high:
        bounds = f"[{spec.minimum}, {spec.maximum}] {spec.unit or ''}".rstrip()
        return f"{name}: {value} is outside the allowed range {bounds} (never clamped)"
    return None


def check_step(registry: Registry, step: Step) -> list[str]:
    """Every problem of one step (empty: allowed)."""
    where = step.describe()
    device = registry.devices.get(step.device_id)
    if device is None:
        return [f"{where}: unknown device {step.device_id!r}"]
    operation = device.operations.get(step.operation)
    if operation is None:
        return [f"{where}: {step.device_id} has no operation {step.operation!r}"]
    problems = []
    for name in step.parameters:
        if name not in operation.parameters:
            problems.append(f"{where}: unknown parameter {name!r}")
    given = registry.resolved(step)
    for spec in operation.parameters.values():
        param = step.parameters.get(spec.name)
        if param is None:
            if spec.required:
                problems.append(f"{where}: missing parameter {spec.name!r}")
            continue
        problem = _check_value(spec, param.value, param.unit)
        if problem:
            problems.append(f"{where}: {problem}")
        for condition, allowed in spec.applies_to.items():
            if given.get(condition) not in allowed:
                problems.append(
                    f"{where}: {spec.name} applies only when {condition} is one of {list(allowed)}"
                )
    expected = set(ARRAY_SLOTS.get((step.device_id, step.operation), ()))
    if set(step.arrays) != expected:
        problems.append(
            f"{where}: needs array files {sorted(expected) or 'none'}, got {sorted(step.arrays)}"
        )
    return problems


def check_plan(registry: Registry, plan: Plan) -> list[str]:
    """All problems of the plan; any one rejects the whole plan before a device is opened."""
    problems = []
    if plan.registry_sha256 != registry.sha256:
        problems.append(
            "the plan was checked against a different lab registry "
            f"(plan {plan.registry_sha256[:12]}..., executor {registry.sha256[:12]}...): "
            "re-export with `uv run expsys lab-registry` and update the executor's copy"
        )
    for step in plan.steps:
        problems.extend(check_step(registry, step))
    return problems
