"""The lab Device Registry draft: only lab-confirmed facts, real devices still unverified."""

from pathlib import Path

import pytest

from experimental_system.devices import SafetyValidator, YamlDeviceRegistry
from experimental_system.schemas import CommandParam, DeviceCommand, ScalarValue

LAB_REGISTRY_PATH = Path(__file__).resolve().parents[1] / "configs" / "devices" / "lab.yaml"


@pytest.fixture(scope="module")
def lab_registry() -> YamlDeviceRegistry:
    return YamlDeviceRegistry.from_file(LAB_REGISTRY_PATH)


def _codes(
    registry: YamlDeviceRegistry, device: str, op: str, **params: tuple[ScalarValue, str | None]
) -> list[str]:
    command = DeviceCommand(
        step_id="s1",
        device_id=device,
        operation=op,
        parameters={k: CommandParam(value=v, unit=u) for k, (v, u) in params.items()},
    )
    return [v.code for v in SafetyValidator(registry).validate(command).violations]


def test_lab_registry_is_an_unverified_real_hardware_draft(
    lab_registry: YamlDeviceRegistry,
) -> None:
    doc = lab_registry.document
    assert doc.name == "lab"
    assert not lab_registry.simulation_only
    assert doc.verified_by is None  # the executor refuses real devices until it is set
    assert {d.device_id for d in lab_registry.list_devices()} == {
        "lab_laser",
        "lab_slm",
        "lab_camera",
        "lab_generator",
    }
    assert lab_registry.get_device("procedures") is None  # primitives only on the lab backend


def test_laser_is_read_only_in_the_draft(lab_registry: YamlDeviceRegistry) -> None:
    laser = lab_registry.get_device("lab_laser")
    assert laser is not None
    assert all(op.read_only for op in laser.operations)
    assert _codes(lab_registry, "lab_laser", "set_power", power=(1.5, "W")) == ["unknown_operation"]


def test_only_status_queries_are_read_only(lab_registry: YamlDeviceRegistry) -> None:
    for device in lab_registry.list_devices():
        for op in device.operations:
            assert op.read_only == (op.name == "read_status"), f"{device.device_id}.{op.name}"


@pytest.mark.parametrize(
    ("amplitude", "unit", "codes"),
    [
        (0.0, "Vpp", []),
        (12.0, "Vpp", []),
        (12.01, "Vpp", ["out_of_range"]),
        (-0.1, "Vpp", ["out_of_range"]),
        (6.0, "V", ["wrong_unit"]),  # never converted
    ],
)
def test_generator_range_from_the_lab(
    lab_registry: YamlDeviceRegistry, amplitude: float, unit: str, codes: list[str]
) -> None:
    assert _codes(lab_registry, "lab_generator", "set_voltage", amplitude=(amplitude, unit)) == (
        codes
    )


def test_generator_frequency_is_not_settable_yet(lab_registry: YamlDeviceRegistry) -> None:
    codes = _codes(
        lab_registry,
        "lab_generator",
        "set_voltage",
        amplitude=(3.0, "Vpp"),
        frequency=(20000.0, "Hz"),
    )
    assert codes == ["unknown_parameter"]


def test_set_voltage_waits_two_minutes_by_default(lab_registry: YamlDeviceRegistry) -> None:
    assert lab_registry.defaults("lab_generator", "set_voltage") == {"dwell": 120.0}
