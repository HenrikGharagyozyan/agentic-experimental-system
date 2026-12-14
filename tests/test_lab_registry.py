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
        (0.1, "Vpp", []),
        (12.0, "Vpp", []),
        (12.01, "Vpp", ["out_of_range"]),
        (0.0, "Vpp", ["out_of_range"]),  # zero is CH1 OFF: output_off
        (0.01, "Vpp", ["out_of_range"]),  # the lowering floor is the procedure's, not a command's
        (6.0, "V", ["wrong_unit"]),  # never converted
    ],
)
def test_generator_amplitude_range(
    lab_registry: YamlDeviceRegistry, amplitude: float, unit: str, codes: list[str]
) -> None:
    assert _codes(lab_registry, "lab_generator", "go_to_voltage", amplitude=(amplitude, unit)) == (
        codes
    )


@pytest.mark.parametrize(
    ("frequency", "unit", "codes"),
    [
        (7000.0, "Hz", []),  # the lab: 7 kHz, fixed
        (6999.0, "Hz", ["out_of_range"]),
        (20000.0, "Hz", ["out_of_range"]),
        (7.0, "kHz", ["wrong_unit"]),
    ],
)
def test_generator_frequency_range(
    lab_registry: YamlDeviceRegistry, frequency: float, unit: str, codes: list[str]
) -> None:
    codes_got = _codes(
        lab_registry,
        "lab_generator",
        "go_to_voltage",
        amplitude=(3.0, "Vpp"),
        frequency=(frequency, unit),
    )
    assert codes_got == codes


def test_go_to_voltage_defaults_7_khz_and_two_minutes(lab_registry: YamlDeviceRegistry) -> None:
    assert lab_registry.defaults("lab_generator", "go_to_voltage") == {
        "frequency": 7000.0,
        "dwell": 120.0,
    }


def test_the_voltage_changes_only_by_the_lab_rule(lab_registry: YamlDeviceRegistry) -> None:
    generator = lab_registry.get_device("lab_generator")
    assert generator is not None
    assert {op.name for op in generator.operations} == {
        "read_status",
        "output_off",
        "go_to_voltage",
    }
    for removed in ("set_voltage", "set_output"):  # no path around the rule
        assert _codes(lab_registry, "lab_generator", removed) == ["unknown_operation"]
    driver = dict(generator.driver)
    assert (driver["lowering_off_s"], driver["lowering_floor_vpp"], driver["lowering_floor_s"]) == (
        60.0,
        0.01,
        30.0,
    )


def test_camera_settings_are_not_commands(lab_registry: YamlDeviceRegistry) -> None:
    camera = lab_registry.get_device("lab_camera")
    assert camera is not None
    assert {op.name for op in camera.operations} == {"read_status", "capture"}
    assert all(not op.parameters for op in camera.operations)


def test_driver_settings_from_the_audit(lab_registry: YamlDeviceRegistry) -> None:
    def driver(device_id: str) -> dict[str, object]:
        device = lab_registry.get_device(device_id)
        assert device is not None
        return dict(device.driver)

    slm = driver("lab_slm")
    assert str(slm["lut_file"]).endswith("/slm5855_at532_PCIe.LUT")
    assert len(str(slm["lut_sha256"])) == 64
    assert (slm["width_px"], slm["height_px"], slm["bit_depth"]) == (1920, 1152, 8)
    assert (slm["wait_for_trigger"], slm["flip"], slm["refresh"]) == (0, 0, 0)
    assert slm["open_timeout_s"] == 60.0
    generator = driver("lab_generator")
    assert generator["serial_number"] == "DG8A265103083"
    assert str(generator["visa_resource"]).endswith("::DG8A265103083::INSTR")
    assert generator["load"] == "INF"  # a string, not YAML's float infinity
    assert generator["readback_tolerance_offset_v"] == 0.001
    assert generator["load_hiz_readback_ohm"] == 9.9e37
    assert str(generator["modulation_modes"]).split(",")[0] == "BURS"
    camera = driver("lab_camera")
    assert (camera["camera_index"], camera["poll_interval_ms"], camera["rearm_pause_ms"]) == (
        0,
        1,
        120,
    )
    assert (camera["min_trigger_interval_ms"], camera["trigger_interval_margin_ms"]) == (38, 5)
    assert (camera["trigger"], camera["trigger_delay"], camera["burst_length"]) == (
        "software",
        0,
        1,
    )
    assert driver("lab_camera")["serial_number"] == "A0805E3B"
    laser = driver("lab_laser")
    assert (laser["port"], laser["baud_rate"], laser["line_ending"]) == ("COM1", 19200, "\r\n")
    assert laser["prompt_line"] == "Viper V-5>"
    # unknown in the audits, so not in the registry
    assert "serial_number" not in slm and "serial_number" not in laser


def test_slm_open_check_needs_no_mask_and_is_confirmed(lab_registry: YamlDeviceRegistry) -> None:
    slm = lab_registry.get_device("lab_slm")
    assert slm is not None
    ops = {op.name: op for op in slm.operations}
    assert set(ops) == {"show_mask", "open_check"}
    assert not ops["open_check"].parameters
    assert not ops["open_check"].read_only  # Create_SDK and the LUT load act on the SLM
