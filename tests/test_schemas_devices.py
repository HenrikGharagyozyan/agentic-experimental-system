"""Device Registry content, commands and validation results."""

from typing import Any

import pytest
from pydantic import ValidationError

from experimental_system.schemas import (
    CommandBatch,
    DeviceSpec,
    ParameterSpec,
    RegistryDocument,
    ValidationResult,
    Violation,
)
from factories import make_command, make_device


def test_device_spec_round_trip() -> None:
    device = make_device()
    assert DeviceSpec.model_validate_json(device.model_dump_json()) == device


def test_device_requires_operations() -> None:
    with pytest.raises(ValidationError):
        DeviceSpec(device_id="test_source", kind="source", operations=[])


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"name": "p", "kind": "float", "minimum": 10, "maximum": 1}, "minimum > maximum"),
        ({"name": "p", "kind": "choice"}, "requires choices"),
        ({"name": "p", "kind": "bool", "maximum": 1}, "range is only allowed"),
        ({"name": "p", "kind": "float", "choices": ["a"]}, "choices are only allowed"),
    ],
)
def test_parameter_spec_rejects_inconsistent_definitions(
    spec: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        ParameterSpec.model_validate(spec)


def test_parameter_spec_accepts_equal_bounds() -> None:
    assert ParameterSpec(name="p", kind="int", minimum=3, maximum=3).maximum == 3


def test_command_keeps_explicit_units() -> None:
    assert make_command().parameters["level"].unit == "mV"


def test_command_batch_requires_commands() -> None:
    with pytest.raises(ValidationError):
        CommandBatch(commands=[])


def test_validation_result_accepted_without_violations() -> None:
    assert ValidationResult(command=make_command()).accepted is True


def test_validation_result_rejected_with_violations() -> None:
    result = ValidationResult(
        command=make_command(),
        violations=[Violation(code="wrong_unit", parameter="level", message="expected mV")],
    )
    assert result.accepted is False


def test_violation_rejects_unknown_code() -> None:
    with pytest.raises(ValidationError):
        Violation.model_validate({"code": "looks_fine", "message": "x"})


def _operation_with(applies_to: dict[str, list[str]], kind: str = "choice") -> dict[str, object]:
    algorithm: dict[str, object] = {"name": "algorithm", "kind": kind}
    if kind == "choice":
        algorithm["choices"] = ["a", "b"]
    return {
        "name": "run",
        "parameters": [
            algorithm,
            {"name": "temp", "kind": "float", "required": False, "applies_to": applies_to},
        ],
    }


def test_applies_to_valid() -> None:
    from experimental_system.schemas import OperationSpec

    op = OperationSpec.model_validate(_operation_with({"algorithm": ["b"]}))
    temp = op.parameter("temp")
    assert temp is not None and temp.applies_to == {"algorithm": ["b"]}


@pytest.mark.parametrize(
    ("applies_to", "kind"),
    [
        ({"missing": ["a"]}, "choice"),  # unknown parameter
        ({"temp": ["a"]}, "choice"),  # self reference
        ({"algorithm": ["c"]}, "choice"),  # value not among choices
        ({"algorithm": []}, "choice"),  # empty condition
        ({"algorithm": ["a"]}, "int"),  # condition parameter is not a choice
    ],
)
def test_applies_to_invalid(applies_to: dict[str, list[str]], kind: str) -> None:
    from experimental_system.schemas import OperationSpec

    with pytest.raises(ValidationError, match="applies_to"):
        OperationSpec.model_validate(_operation_with(applies_to, kind))


# --- read_only and verified_by ---------------------------------------------------------------


def test_operation_changes_state_unless_marked_read_only() -> None:
    [operation] = make_device().operations
    assert operation.read_only is False  # the safe default
    query = operation.model_copy(update={"name": "read_status", "read_only": True})
    assert query.read_only is True


def test_verified_by_only_for_real_hardware_registries() -> None:
    device = make_device().model_dump()
    real = RegistryDocument.model_validate(
        {
            "name": "lab",
            "simulation_only": False,
            "verified_by": "A. Lab, 2026-12-20",
            "devices": [device],
        }
    )
    assert real.verified_by == "A. Lab, 2026-12-20"
    draft = RegistryDocument.model_validate(
        {"name": "lab", "simulation_only": False, "devices": [device]}
    )
    assert draft.verified_by is None
    with pytest.raises(ValidationError, match="no real device to verify"):
        RegistryDocument.model_validate(
            {"name": "sim", "simulation_only": True, "verified_by": "someone", "devices": [device]}
        )
    with pytest.raises(ValidationError):  # blank is not a name
        RegistryDocument.model_validate(
            {"name": "lab", "simulation_only": False, "verified_by": "  ", "devices": [device]}
        )
