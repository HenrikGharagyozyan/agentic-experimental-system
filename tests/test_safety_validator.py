"""Safety Validator: every violation code, strict types, no clamping."""

import math

import pytest

from experimental_system.devices import (
    SafetyValidator,
    YamlDeviceRegistry,
    all_accepted,
    check_value,
)
from experimental_system.schemas import CommandParam, DeviceCommand, RegistryDocument, ScalarValue


def _cmd(device: str, op: str, **params: tuple[ScalarValue, str | None]) -> DeviceCommand:
    return DeviceCommand(
        step_id="s1",
        device_id=device,
        operation=op,
        parameters={k: CommandParam(value=v, unit=u) for k, (v, u) in params.items()},
    )


@pytest.fixture
def validator(sim_registry: YamlDeviceRegistry) -> SafetyValidator:
    return SafetyValidator(sim_registry)


def _codes(validator: SafetyValidator, command: DeviceCommand) -> list[str]:
    return [v.code for v in validator.validate(command).violations]


def test_valid_command_accepted(validator: SafetyValidator) -> None:
    result = validator.validate(_cmd("sim_laser", "set_power", power=(10.0, "mW")))
    assert result.accepted


def test_int_accepted_for_float(validator: SafetyValidator) -> None:
    assert validator.validate(_cmd("sim_laser", "set_power", power=(10, "mW"))).accepted


def test_boundaries_inclusive(validator: SafetyValidator) -> None:
    assert validator.validate(_cmd("sim_laser", "set_power", power=(50.0, "mW"))).accepted
    assert validator.validate(_cmd("sim_laser", "set_power", power=(0.0, "mW"))).accepted


def test_out_of_range_rejected_not_clamped(validator: SafetyValidator) -> None:
    command = _cmd("sim_laser", "set_power", power=(500.0, "mW"))
    result = validator.validate(command)
    assert not result.accepted
    assert [v.code for v in result.violations] == ["out_of_range"]
    assert result.command.parameters["power"].value == 500.0  # unchanged


def test_unknown_device(validator: SafetyValidator) -> None:
    assert _codes(validator, _cmd("laser_x", "set_power")) == ["unknown_device"]


def test_unknown_operation(validator: SafetyValidator) -> None:
    assert _codes(validator, _cmd("sim_laser", "explode")) == ["unknown_operation"]


def test_unknown_and_missing_parameter(validator: SafetyValidator) -> None:
    codes = _codes(validator, _cmd("sim_laser", "set_power", watts=(1.0, "mW")))
    assert sorted(codes) == ["missing_parameter", "unknown_parameter"]


def test_wrong_unit(validator: SafetyValidator) -> None:
    assert _codes(validator, _cmd("sim_laser", "set_power", power=(0.01, "W"))) == ["wrong_unit"]


def test_missing_unit(validator: SafetyValidator) -> None:
    assert _codes(validator, _cmd("sim_laser", "set_power", power=(1.0, None))) == ["wrong_unit"]


@pytest.mark.parametrize("value", [True, "10", None])
def test_wrong_type_for_float(validator: SafetyValidator, value: ScalarValue) -> None:
    command = DeviceCommand.model_validate(
        {
            "step_id": "s1",
            "device_id": "sim_laser",
            "operation": "set_power",
            "parameters": {"power": {"value": value, "unit": "mW"}} if value is not None else {},
        }
    )
    expected = ["missing_parameter"] if value is None else ["wrong_type"]
    assert _codes(validator, command) == expected


def test_float_not_accepted_for_int(validator: SafetyValidator) -> None:
    assert _codes(validator, _cmd("sim_slm", "configure", grid_side=(4.0, None))) == ["wrong_type"]


def test_int_parameter_range(validator: SafetyValidator) -> None:
    assert validator.validate(_cmd("sim_slm", "configure", grid_side=(16, None))).accepted
    assert _codes(validator, _cmd("sim_slm", "configure", grid_side=(17, None))) == ["out_of_range"]


def test_non_finite_rejected(validator: SafetyValidator) -> None:
    for value in (math.nan, math.inf):
        assert _codes(validator, _cmd("sim_laser", "set_power", power=(value, "mW"))) == [
            "out_of_range"
        ]


def test_bool_parameter(validator: SafetyValidator) -> None:
    assert validator.validate(_cmd("sim_laser", "set_emission", enabled=(True, None))).accepted
    assert _codes(validator, _cmd("sim_laser", "set_emission", enabled=(1, None))) == ["wrong_type"]


def test_choice_parameter(validator: SafetyValidator) -> None:
    ok = _cmd(
        "procedures",
        "calibrate_transmission_matrix",
        gamma=(4.0, None),
        algorithm=("ggs_1", None),
    )
    assert validator.validate(ok).accepted
    bad = _cmd(
        "procedures", "calibrate_transmission_matrix", gamma=(4.0, None), algorithm=("ggs_9", None)
    )
    assert _codes(validator, bad) == ["out_of_range"]


def test_optional_parameters_may_be_omitted(validator: SafetyValidator) -> None:
    command = _cmd("procedures", "calibrate_transmission_matrix", gamma=(4.0, None))
    assert validator.validate(command).accepted


def test_procedure_parameter_out_of_range(validator: SafetyValidator) -> None:
    command = _cmd(
        "procedures",
        "run_ising_optimization",
        algorithm=("batch_flip", None),
        n_iterations=(10**7, None),
    )
    assert _codes(validator, command) == ["out_of_range"]


def test_batch_reports_each_command(validator: SafetyValidator) -> None:
    results = validator.validate_batch(
        [
            _cmd("sim_laser", "set_power", power=(1.0, "mW")),
            _cmd("sim_laser", "set_power", power=(99.0, "mW")),
        ]
    )
    assert [r.accepted for r in results] == [True, False]
    assert not all_accepted(results)
    assert all_accepted(results[:1])
    assert not all_accepted([])


def test_blank_unit_means_no_unit(validator: SafetyValidator) -> None:
    command = _cmd("sim_slm", "configure", grid_side=(4, ""))
    assert command.parameters["grid_side"].unit is None
    assert validator.validate(command).accepted


def _ising(**params: tuple[ScalarValue, str | None]) -> DeviceCommand:
    return _cmd("procedures", "run_ising_optimization", n_iterations=(100, None), **params)


def test_parameter_of_other_algorithm_is_not_applicable(validator: SafetyValidator) -> None:
    result = validator.validate(
        _ising(algorithm=("batch_flip", None), temperature_start=(2.0, None))
    )
    assert [v.code for v in result.violations] == ["not_applicable"]
    assert "simulated_annealing" in result.violations[0].message


def test_parameter_of_chosen_algorithm_is_accepted(validator: SafetyValidator) -> None:
    sa = _ising(algorithm=("simulated_annealing", None), temperature_start=(2.0, None))
    bf = _ising(algorithm=("batch_flip", None), initial_batch_fraction=(0.3, None))
    assert validator.validate(sa).accepted and validator.validate(bf).accepted
    wrong = _ising(algorithm=("simulated_annealing", None), initial_batch_fraction=(0.3, None))
    assert [v.code for v in validator.validate(wrong).violations] == ["not_applicable"]


def test_registry_declares_applicability(sim_registry: YamlDeviceRegistry) -> None:
    device = sim_registry.get_device("procedures")
    assert device is not None
    op = device.operation("run_ising_optimization")
    assert op is not None
    temperature = op.parameter("temperature_start")
    assert temperature is not None
    assert temperature.applies_to == {"algorithm": ["simulated_annealing"]}


@pytest.mark.parametrize(
    "operation", ["calibrate_transmission_matrix", "run_ising_optimization", "focus"]
)
def test_noise_repeats_needs_at_least_five_frames(
    validator: SafetyValidator, sim_registry: YamlDeviceRegistry, operation: str
) -> None:
    device = sim_registry.get_device("procedures")
    assert device is not None
    op = device.operation(operation)
    assert op is not None
    spec = op.parameter("noise_repeats")
    assert spec is not None and spec.minimum == 5 and spec.default == 8
    assert "diagnostic only, does not average or improve the measurement" in spec.description
    assert check_value(spec, 4, None)[0].code == "out_of_range"
    assert check_value(spec, 5, None) == []


def _two_mode_validator() -> SafetyValidator:
    """An operation with a required parameter that applies only to mode 'a'."""
    operation = {
        "name": "run",
        "parameters": [
            {
                "name": "mode",
                "kind": "choice",
                "choices": ["a", "b"],
                "required": False,
                "default": "a",
            },
            {"name": "alpha", "kind": "float", "applies_to": {"mode": ["a"]}},
        ],
    }
    device = {"device_id": "dev", "kind": "procedures", "operations": [operation]}
    document = RegistryDocument.model_validate(
        {"name": "t", "simulation_only": True, "devices": [device]}
    )
    return SafetyValidator(YamlDeviceRegistry(document))


def test_required_parameter_is_required_only_where_it_applies() -> None:
    validator = _two_mode_validator()
    assert _codes(validator, _cmd("dev", "run")) == ["missing_parameter"]  # default mode a
    assert _codes(validator, _cmd("dev", "run", mode=("a", None))) == ["missing_parameter"]
    assert validator.validate(_cmd("dev", "run", mode=("b", None))).accepted
    assert validator.validate(_cmd("dev", "run", alpha=(1.0, None))).accepted
    both = _cmd("dev", "run", mode=("b", None), alpha=(1.0, None))
    assert _codes(validator, both) == ["not_applicable"]


def test_invalid_condition_value_is_reported_once() -> None:
    """An unknown mode is out_of_range; alpha is not also blamed as not_applicable."""
    command = _cmd("dev", "run", mode=("c", None), alpha=(1.0, None))
    assert _codes(_two_mode_validator(), command) == ["out_of_range"]


def _calibrate(**params: tuple[ScalarValue, str | None]) -> DeviceCommand:
    return _cmd("procedures", "calibrate_transmission_matrix", **params)


def test_calibration_parameters_belong_to_their_algorithm(validator: SafetyValidator) -> None:
    lab = ("lab_multistart", None)
    assert validator.validate(_calibrate(algorithm=lab)).accepted  # gamma is GGS-only
    assert validator.validate(_calibrate(algorithm=lab, train_ratio=(48.0, None))).accepted
    assert _codes(validator, _calibrate(algorithm=lab, gamma=(4.0, None))) == ["not_applicable"]
    ggs = _calibrate(gamma=(4.0, None), train_ratio=(48.0, None))  # default algorithm ggs_2_1
    assert _codes(validator, ggs) == ["not_applicable"]
    assert _codes(validator, _calibrate()) == ["missing_parameter"]  # GGS still needs gamma
