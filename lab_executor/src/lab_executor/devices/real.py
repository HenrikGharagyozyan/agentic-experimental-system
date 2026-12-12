"""Real drivers: stubs until the driver step (see docs/lab/driver_interfaces.md).

Each driver takes its fixed settings from the registry (``driver`` of the device in
registry/lab.json). Vendor packages already in the lab's myenv (ctypes + Blink SDK,
alkusb3, pyvisa, pyserial) will be imported inside the methods, never at module import:
the executor and its tests run without them.

Already real, because they need no device: the LUT file check and the *IDN? check.
"""

import hashlib
from pathlib import Path
from typing import Any

from lab_executor.devices.base import DeviceFactories, Frame, Status
from lab_executor.limits import Registry

DOC = "docs/lab/driver_interfaces.md"


class DriverError(RuntimeError):
    """A device answered unexpectedly or failed a check; its state is unknown."""


def _todo(what: str) -> NotImplementedError:
    return NotImplementedError(f"{what}: real driver not written yet, see {DOC}")


def check_lut_file(path: str, sha256: str) -> Path:
    """The one LUT the SLM may load: it must exist and be byte-identical to the registry's."""
    lut = Path(path)
    try:
        digest = hashlib.sha256(lut.read_bytes()).hexdigest()
    except OSError as exc:
        raise DriverError(f"SLM LUT file {lut} cannot be read: {exc}") from exc
    if digest != sha256.lower():
        raise DriverError(
            f"SLM LUT file {lut} differs from the registry (sha256 {digest[:12]}..., "
            f"expected {sha256[:12]}...): the LUT is never changed, refusing to load it"
        )
    return lut


def check_idn(idn: str, model: str, serial_number: str) -> None:
    """*IDN? = 'maker,model,serial,firmware': model and serial must be the registry's."""
    parts = [p.strip() for p in idn.strip().split(",")]
    if len(parts) < 3:
        raise DriverError(f"unexpected *IDN? reply {idn!r}")
    if parts[1] != model or parts[2] != serial_number:
        raise DriverError(
            f"*IDN? says {parts[1]} {parts[2]}, the registry expects {model} {serial_number}: "
            "wrong instrument, refusing to control it"
        )


class RealSlm:
    def __init__(self, driver: dict[str, Any]) -> None:
        self.driver = driver

    def open(self) -> None:
        check_lut_file(str(self.driver["lut_file"]), str(self.driver["lut_sha256"]))
        raise _todo("SLM open (Create_SDK, geometry, Load_LUT_file)")

    def shape(self) -> tuple[int, int]:
        raise _todo("SLM geometry (Get_image_height / Get_image_width)")

    def show(self, mask: Any) -> None:
        raise _todo("SLM show (Write_image, ImageWriteComplete)")

    def close(self) -> None:
        raise _todo("SLM close (Delete_SDK)")


class RealCamera:
    def __init__(self, driver: dict[str, Any]) -> None:
        self.driver = driver

    def open(self) -> None:
        raise _todo("camera open (alkusb3, serial number check)")

    def status(self) -> Status:
        raise _todo("camera status")

    def capture(self) -> Frame:
        raise _todo("camera capture (software trigger)")

    def close(self) -> None:
        raise _todo("camera close")


class RealGenerator:
    def __init__(self, driver: dict[str, Any]) -> None:
        self.driver = driver

    def open(self) -> None:
        raise _todo("generator open (VISA, *IDN? check)")

    def status(self) -> Status:
        raise _todo("generator status")

    def set_output(self, enabled: bool) -> None:
        raise _todo("generator set_output")

    def set_voltage(self, amplitude_vpp: float, frequency_hz: float) -> None:
        raise _todo("generator set_voltage")

    def outputs_off(self) -> Status:
        raise _todo("generator outputs_off (CH1 and CH2 OFF, readback)")

    def close(self) -> None:
        raise _todo("generator close")


class RealLaser:
    def __init__(self, driver: dict[str, Any]) -> None:
        self.driver = driver

    def open(self) -> None:
        raise _todo("laser open (COM1)")

    def status(self) -> Status:
        raise _todo("laser status (?S, ?L, ?P)")

    def close(self) -> None:
        raise _todo("laser close")


def real_factories(registry: Registry) -> DeviceFactories:
    def driver(device_id: str) -> dict[str, Any]:
        return dict(registry.devices[device_id].driver)

    return DeviceFactories(
        slm=lambda: RealSlm(driver("lab_slm")),
        camera=lambda: RealCamera(driver("lab_camera")),
        generator=lambda: RealGenerator(driver("lab_generator")),
        laser=lambda: RealLaser(driver("lab_laser")),
    )
