"""doctor: every check on fake vendor modules; no instrument and no port is ever opened."""

import dataclasses
import hashlib
import io
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from lab_executor import cli, doctor
from lab_executor.doctor import Check, run_checks
from lab_executor.limits import Registry, load_registry
from lab_executor.lock import LOCK_FILE
from lab_executor.session import SLM_FLAG

RESOURCE = "USB0::0x1AB1::0x0643::DG8A265103083::INSTR"


class Vendors:
    """Fake alkusb3, pyvisa and serial (+ serial.tools.list_ports); opening is forbidden."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.resources = [RESOURCE, "ASRL1::INSTR"]
        self.ports = ["COM1", "COM3"]
        self.manager_closed = False
        vendors = self

        class ResourceManager:
            def list_resources(self) -> tuple[str, ...]:
                return tuple(vendors.resources)

            def open_resource(self, name: str) -> None:
                raise AssertionError("doctor must not open an instrument")

            def close(self) -> None:
                vendors.manager_closed = True

        def serial_open(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("doctor must not open a serial port")

        pyvisa = types.ModuleType("pyvisa")
        pyvisa.ResourceManager = ResourceManager  # type: ignore[attr-defined]
        pyvisa.__version__ = "1.14.1"  # type: ignore[attr-defined]
        serial = types.ModuleType("serial")
        serial.Serial = serial_open  # type: ignore[attr-defined]
        serial.__version__ = "3.5"  # type: ignore[attr-defined]
        tools = types.ModuleType("serial.tools")
        list_ports = types.ModuleType("serial.tools.list_ports")
        list_ports.comports = lambda: [types.SimpleNamespace(device=p) for p in vendors.ports]  # type: ignore[attr-defined]
        alkusb3 = types.ModuleType("alkusb3")
        for name, module in (
            ("pyvisa", pyvisa),
            ("serial", serial),
            ("serial.tools", tools),
            ("serial.tools.list_ports", list_ports),
            ("alkusb3", alkusb3),
        ):
            monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setattr(doctor, "_env_name", lambda: "myenv")
        monkeypatch.setattr(doctor, "_is_admin", lambda: True)


@pytest.fixture
def vendors(monkeypatch: pytest.MonkeyPatch) -> Vendors:
    return Vendors(monkeypatch)


def _registry(tmp_path: Path, verified_by: str = "Lab head, 15 Dec 2026") -> Registry:
    """The real registry with the SDK and LUT paths moved into tmp_path."""
    sdk = tmp_path / "SDK"
    sdk.mkdir()
    (sdk / "Blink_C_wrapper.dll").write_bytes(b"MZ")
    lut = tmp_path / "slm.LUT"
    lut.write_bytes(b"LUT 0 0\n")
    registry = load_registry()
    slm = registry.devices["lab_slm"]
    driver = {
        **slm.driver,
        "sdk_dir": str(sdk),
        "lut_file": str(lut),
        "lut_sha256": hashlib.sha256(b"LUT 0 0\n").hexdigest(),
    }
    devices = {**registry.devices, "lab_slm": dataclasses.replace(slm, driver=driver)}
    return dataclasses.replace(registry, devices=devices, verified_by=verified_by)


def _by_name(results: list[Check]) -> dict[str, Check]:
    return {r.name: r for r in results}


def test_a_ready_pc_passes_every_check(tmp_path: Path, vendors: Vendors) -> None:
    results = run_checks(_registry(tmp_path), None, tmp_path / "state")
    failed = [r for r in results if not r.ok]  # the tests run on 3.9 + numpy 1.26.4 too
    assert failed == [], failed
    names = [r.name for r in results]
    assert names[:3] == ["Python 3.9", "окружение myenv", "права администратора"]
    assert "генератор виден в VISA" in names and "порт лазера в системе" in names
    assert vendors.manager_closed


def test_each_problem_is_reported_and_the_rest_still_run(tmp_path: Path, vendors: Vendors) -> None:
    registry = _registry(tmp_path, verified_by="")
    (tmp_path / "slm.LUT").write_bytes(b"changed")
    (tmp_path / "SDK" / "Blink_C_wrapper.dll").unlink()
    vendors.resources, vendors.ports = [], ["COM3"]
    state = tmp_path / "state"
    state.mkdir()
    (state / SLM_FLAG).write_text("{}")
    (state / LOCK_FILE).write_text("{}")
    checks = _by_name(run_checks(registry, None, state))
    assert "черновик" in checks["реестр проверен (verified_by)"].detail
    assert "sha256" in checks["файл LUT"].detail and not checks["файл LUT"].ok
    assert "не найден" in checks["DLL Blink"].detail
    assert "(пусто)" in checks["генератор виден в VISA"].detail
    assert "COM1 нет среди ['COM3']" in checks["порт лазера в системе"].detail
    assert not checks["нет флага slm_needs_reboot"].ok
    assert not checks["нет блокировки executor"].ok
    assert checks["import pyvisa"].ok  # unaffected


def test_missing_vendor_packages_fail_their_checks_only(
    tmp_path: Path, vendors: Vendors, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "alkusb3", None)
    monkeypatch.setitem(sys.modules, "pyvisa", None)
    checks = _by_name(run_checks(_registry(tmp_path), None, tmp_path / "state"))
    assert not checks["import alkusb3"].ok and not checks["import pyvisa"].ok
    assert not checks["генератор виден в VISA"].ok
    assert checks["import serial"].ok and checks["порт лазера в системе"].ok


def test_environment_and_admin_rights(
    tmp_path: Path, vendors: Vendors, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(doctor, "_env_name", lambda: "base")
    monkeypatch.setattr(doctor, "_is_admin", lambda: False)
    checks = _by_name(run_checks(_registry(tmp_path), None, tmp_path / "state"))
    assert not checks["окружение myenv"].ok
    assert "от имени администратора" in checks["права администратора"].detail


def test_an_unreadable_registry_is_one_failed_line(tmp_path: Path, vendors: Vendors) -> None:
    checks = _by_name(run_checks(None, "cannot read the lab registry", tmp_path / "state"))
    assert checks["реестр lab.json"].detail == "cannot read the lab registry"
    assert "DLL Blink" not in checks


def test_the_command_prints_a_table_and_sets_the_exit_code(
    tmp_path: Path, vendors: Vendors, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = io.StringIO()
    draft = _registry(tmp_path, verified_by="")
    monkeypatch.setattr(cli, "load_registry", lambda path: draft)
    code = cli.main(["doctor", "--state-dir", str(tmp_path / "state")], out=out)
    text = out.getvalue()
    assert "приборы не открываются" in text
    assert "  ok    import pyvisa" in text
    assert "FAIL  реестр проверен (verified_by)" in text
    assert code == cli.EXIT_DOCTOR_FAILED
    assert not (tmp_path / "state").exists() or not any((tmp_path / "state").iterdir())


def test_the_command_runs_without_a_registry(tmp_path: Path, vendors: Vendors) -> None:
    out = io.StringIO()
    code = cli.main(
        ["doctor", "--registry", str(tmp_path / "none.json"), "--state-dir", str(tmp_path)], out=out
    )
    assert code == cli.EXIT_DOCTOR_FAILED and "FAIL  реестр lab.json" in out.getvalue()
