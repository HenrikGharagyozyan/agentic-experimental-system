"""Real drivers, written strictly from the two audits of the lab PC.

Sources: docs/lab/driver_interfaces.md ("audit", 12 Dec 2026) and
docs/lab/driver_interfaces_2.md ("audit2", 14 Dec 2026), local files, not in git.

Each driver takes its fixed settings from the registry (``driver`` of the device in
registry/lab.json). Vendor packages already in the lab's myenv (ctypes + Blink SDK,
alkusb3, pyvisa, pyserial) are imported inside the methods through ``_vendor``, never at
module import: the executor and its tests run without them, and tests put fake modules
into ``sys.modules``. Every unexpected reply is a DriverError, never a guess.
"""

import hashlib
import importlib
import re
from pathlib import Path
from typing import Any

from lab_executor.devices.base import DeviceFactories, Frame, Status
from lab_executor.limits import Registry

DOC = "docs/lab/driver_interfaces.md"


class DriverError(RuntimeError):
    """A device answered unexpectedly or failed a check; its state is unknown."""


def _vendor(name: str) -> Any:
    """Import a vendor package of myenv (pyvisa, serial, alkusb3) when it is first needed."""
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise DriverError(
            f"vendor package {name!r} cannot be imported: {exc}. Run the executor from the "
            "Anaconda console with myenv (see the README)"
        ) from exc


_NUMBER = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")  # 1.252, 2.000000E+01


def parse_number(text: str, what: str) -> float:
    """A plain or scientific number, nothing else (no units, no spaces inside)."""
    if not _NUMBER.match(text):
        raise DriverError(f"{what}: expected a number, got {text!r}")
    return float(text)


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
    """Viper V-5 on COM1: queries ?S, ?L, ?P only; the executor never sets the laser.

    [audit] §1.4: the port is opened for one command at a time (serial.Serial(COM1, 19200,
    8N1, timeout 3 s, write timeout 3 s)), the input buffer is cleared, the command goes out
    with CRLF and the reply is read up to the prompt ">". [audit2] §3: a reply is exactly
    "<value>\\r\\nViper V-5>" with no echo; "error" in a reply is an error.
    """

    QUERIES = {"?S": "shutter_open", "?L": "emission_on", "?P": "power_w"}

    def __init__(self, driver: dict[str, Any]) -> None:
        self.driver = driver

    def open(self) -> None:
        """Identity: the controller answers ?S with the Viper prompt. Sends nothing else."""
        self._query("?S")

    def status(self) -> Status:
        """Shutter, emission (0/1) and the controller's power telemetry (W), plus the raw
        reply of every query. ?P is the controller's value, not the power at the SLM."""
        values: Status = {}
        for command, name in self.QUERIES.items():
            value = self._query(command)
            values[f"raw_{command[1]}"] = value
            if command == "?P":
                values[name] = parse_number(value, f"laser {command}")
            elif value in ("0", "1"):
                values[name] = value == "1"
            else:
                raise DriverError(f"laser {command}: expected 0 or 1, got {value!r}")
        return values

    def close(self) -> None:
        """Nothing stays open: the port is released after every command."""

    def _query(self, command: str) -> str:
        if command not in self.QUERIES:  # the laser is read-only in this executor
            raise DriverError(f"laser command {command!r} is not allowed: queries only")
        serial = _vendor("serial")
        d = self.driver
        timeout = float(d["timeout_s"])
        try:
            with serial.Serial(
                port=str(d["port"]),
                baudrate=int(d["baud_rate"]),
                bytesize=int(d["data_bits"]),
                parity=str(d["parity"]),
                stopbits=int(d["stop_bits"]),
                timeout=timeout,
                write_timeout=timeout,
            ) as port:
                port.reset_input_buffer()
                port.write((command + str(d["line_ending"])).encode("ascii"))
                raw = bytes(port.read_until(str(d["prompt"]).encode("ascii")))
        except OSError as exc:  # SerialException is an OSError: port busy, missing, timeout
            raise DriverError(
                f"laser {command}: serial port {d['port']} failed: {exc}. Is another "
                "program (LabGate, viper_mcp) holding it?"
            ) from exc
        return self._value(command, raw)

    def _value(self, command: str, raw: bytes) -> str:
        prompt = str(self.driver["prompt"])
        prompt_line = str(self.driver["prompt_line"])
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError as exc:
            raise DriverError(f"laser {command}: reply is not ASCII: {raw!r}") from exc
        if not text.endswith(prompt):
            raise DriverError(
                f"laser {command}: no prompt {prompt!r} within {self.driver['timeout_s']} s "
                f"(got {text!r})"
            )
        if "error" in text.lower():
            raise DriverError(f"laser {command}: the controller reports an error: {text!r}")
        text = text.strip()  # the lab's helper strips surrounding whitespace
        body = text[: -len(prompt_line)] if text.endswith(prompt_line) else None
        if body is None or not body.endswith("\r\n"):
            raise DriverError(
                f"laser {command}: expected '<value>\\r\\n{prompt_line}', got {text!r}"
            )
        value = body[:-2]
        if not value or value != value.strip() or "\r" in value or "\n" in value:
            raise DriverError(f"laser {command}: expected one value line, got {text!r}")
        return value


def real_factories(registry: Registry) -> DeviceFactories:
    def driver(device_id: str) -> dict[str, Any]:
        return dict(registry.devices[device_id].driver)

    return DeviceFactories(
        slm=lambda: RealSlm(driver("lab_slm")),
        camera=lambda: RealCamera(driver("lab_camera")),
        generator=lambda: RealGenerator(driver("lab_generator")),
        laser=lambda: RealLaser(driver("lab_laser")),
    )
