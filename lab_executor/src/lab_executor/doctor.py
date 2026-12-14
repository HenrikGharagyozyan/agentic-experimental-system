"""``python -m lab_executor doctor``: is this PC ready? Checks only, no device is opened.

What it does and does not do:
- imports the vendor packages (alkusb3, pyvisa, serial): importing opens nothing;
- asks VISA for its resource list and pyserial for its port list: no instrument and no
  port is opened (no open_resource, no serial.Serial);
- checks that the Blink DLL and the LUT file exist and the LUT hash matches; the DLL is
  not loaded;
- reads the registry, the state folder and properties of this process.
Every check catches its own errors: one failure never hides the others.
"""

import ctypes
import hashlib
import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, TextIO

from lab_executor.limits import Registry
from lab_executor.lock import LOCK_FILE
from lab_executor.session import SLM_FLAG

EXPECTED_PYTHON = (3, 9)  # the lab's myenv: CPython 3.9.19
EXPECTED_NUMPY = "1.26.4"
EXPECTED_ENV = "myenv"


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def _env_name() -> str:
    """Name of the active environment folder (conda env or venv)."""
    return Path(sys.prefix).name


def _is_admin() -> Optional[bool]:
    """Windows: does this process run as administrator? None elsewhere."""
    windll: Any = getattr(ctypes, "windll", None)
    if windll is None:
        return None
    return bool(windll.shell32.IsUserAnAdmin())


def _version(module: Any) -> str:
    return str(getattr(module, "__version__", "версия не указана"))


def _python() -> Check:
    version = ".".join(str(x) for x in sys.version_info[:3])
    ok = tuple(sys.version_info[:2]) == EXPECTED_PYTHON
    return Check("Python 3.9", ok, f"{version}, {sys.executable}")


def _environment() -> Check:
    name = _env_name()
    return Check(
        "окружение myenv",
        name == EXPECTED_ENV,
        f"{sys.prefix}" + ("" if name == EXPECTED_ENV else " (ожидается ...\\envs\\myenv)"),
    )


def _admin() -> Check:
    admin = _is_admin()
    if admin is None:
        return Check("права администратора", False, "не Windows: проверка невозможна")
    detail = "да" if admin else "нет: откройте консоль Anaconda «от имени администратора»"
    return Check("права администратора", admin, detail)


def _numpy() -> Check:
    numpy = importlib.import_module("numpy")
    version = _version(numpy)
    return Check(
        "numpy 1.26.4",
        version == EXPECTED_NUMPY,
        version + ("" if version == EXPECTED_NUMPY else f", ожидается {EXPECTED_NUMPY}"),
    )


def _imports(name: str) -> Callable[[], Check]:
    def check() -> Check:
        return Check(f"import {name}", True, _version(importlib.import_module(name)))

    return check


def _registry(registry: Registry) -> Check:
    return Check(
        "реестр lab.json",
        True,
        f"{len(registry.devices)} приборов, sha256 {registry.sha256[:12]}...",
    )


def _verified(registry: Registry) -> Check:
    if registry.verified_by:
        return Check("реестр проверен (verified_by)", True, registry.verified_by)
    return Check(
        "реестр проверен (verified_by)",
        False,
        "черновик: на реальных приборах только read_status",
    )


def _blink_dll(registry: Registry) -> Check:
    driver = registry.devices["lab_slm"].driver
    path = Path(str(driver["sdk_dir"])) / str(driver["wrapper_dll"])
    return Check("DLL Blink", path.is_file(), f"{path}" + ("" if path.is_file() else " не найден"))


def _lut(registry: Registry) -> Check:
    driver = registry.devices["lab_slm"].driver
    path = Path(str(driver["lut_file"]))
    if not path.is_file():
        return Check("файл LUT", False, f"{path} не найден")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = str(driver["lut_sha256"]).lower()
    if digest != expected:
        return Check(
            "файл LUT", False, f"{path}: sha256 {digest[:12]}..., в реестре {expected[:12]}..."
        )
    return Check("файл LUT", True, f"{path}, sha256 совпадает")


def _visa(registry: Registry) -> Check:
    resource = str(registry.devices["lab_generator"].driver["visa_resource"])
    pyvisa = importlib.import_module("pyvisa")
    manager = pyvisa.ResourceManager()
    try:
        found = [str(r) for r in manager.list_resources()]  # lists, opens nothing
    finally:
        manager.close()
    ok = resource in found
    return Check(
        "генератор виден в VISA",
        ok,
        resource if ok else f"{resource} нет в списке {found or '(пусто)'}",
    )


def _com_port(registry: Registry) -> Check:
    port = str(registry.devices["lab_laser"].driver["port"])
    list_ports = importlib.import_module("serial.tools.list_ports")
    found = [str(p.device) for p in list_ports.comports()]  # lists, opens nothing
    ok = port in found
    return Check(
        "порт лазера в системе", ok, port if ok else f"{port} нет среди {found or '(пусто)'}"
    )


def _state(state_dir: Path) -> list[Check]:
    flag, lock = state_dir / SLM_FLAG, state_dir / LOCK_FILE
    return [
        Check(
            "нет флага slm_needs_reboot",
            not flag.exists(),
            "нет" if not flag.exists() else f"{flag}: перезагрузите ПК и удалите файл",
        ),
        Check(
            "нет блокировки executor",
            not lock.exists(),
            "нет" if not lock.exists() else f"{lock}: executor уже работает или упал",
        ),
    ]


def run_checks(
    registry: Optional[Registry], registry_error: Optional[str], state_dir: Path
) -> list[Check]:
    """All checks; ``registry`` is None when registry/lab.json could not be read."""
    checks: list[tuple[str, Callable[[], Check]]] = [
        ("Python 3.9", _python),
        ("окружение myenv", _environment),
        ("права администратора", _admin),
        ("numpy 1.26.4", _numpy),
        ("import alkusb3", _imports("alkusb3")),
        ("import pyvisa", _imports("pyvisa")),
        ("import serial", _imports("serial")),
    ]
    if registry is not None:
        checks += [
            ("реестр lab.json", lambda: _registry(registry)),
            ("реестр проверен (verified_by)", lambda: _verified(registry)),
            ("DLL Blink", lambda: _blink_dll(registry)),
            ("файл LUT", lambda: _lut(registry)),
            ("генератор виден в VISA", lambda: _visa(registry)),
            ("порт лазера в системе", lambda: _com_port(registry)),
        ]
    results = []
    for name, check in checks:
        try:
            results.append(check())
        except Exception as exc:  # one failing check never hides the rest
            results.append(Check(name, False, f"{type(exc).__name__}: {exc}"))
    if registry is None:
        results.append(Check("реестр lab.json", False, registry_error or "не прочитан"))
    results.extend(_state(state_dir))
    return results


def print_table(results: list[Check], out: TextIO) -> None:
    width = max(len(r.name) for r in results)
    out.write("Проверка лабораторного ПК (приборы не открываются):\n")
    for r in results:
        out.write(f"  {'ok  ' if r.ok else 'FAIL'}  {r.name:<{width}}  {r.detail}\n")
    failed = sum(1 for r in results if not r.ok)
    out.write("Всё в порядке.\n" if not failed else f"Не пройдено проверок: {failed}.\n")
    out.flush()
