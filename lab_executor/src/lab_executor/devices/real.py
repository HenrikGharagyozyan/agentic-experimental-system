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
from typing import Any, Optional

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
    """RIGOL DG812 over VISA (USBTMC): CH1 drives the cell, CH2 is only ever switched off.

    [audit] §1.3 and [audit2] §2, §7:
    - open: ResourceManager, open_resource (timeout from the registry), *IDN? with model and
      serial number compared; open and status never write anything;
    - :SYST:CHAN:CUR CH1 (as the lab's adapter does) is the first write of the session,
      right before the first set_output / set_voltage / outputs_off, and only once;
    - every write is followed by *OPC? (must reply "1") and :SYST:ERR? (first field 0);
    - replies: ON/OFF or 1/0, numbers in plain or scientific notation (2.000000E+01),
      Hi-Z load reads 9.9E+37;
    - modulation modes are only read; a voltage is never set while one is on.

    Order rule for set_voltage: with CH1 OFF the whole profile and the amplitude are written
    first and :OUTP1 ON comes last, never the other way round (otherwise the old, possibly
    higher voltage would reach the cell for a moment). With CH1 already ON only the
    amplitude is written; the profile must already read back right.
    """

    def __init__(self, driver: dict[str, Any]) -> None:
        self.driver = driver
        self.manager: Any = None
        self.resource: Any = None
        self.idn: Optional[str] = None
        self.channel_selected = False

    # --- transport ------------------------------------------------------------------------

    @property
    def _ch(self) -> int:
        return int(self.driver["channel"])

    def _query(self, command: str) -> str:
        if self.resource is None:
            raise DriverError("generator is not open")
        try:
            reply = str(self.resource.query(command))
        except Exception as exc:  # VisaIOError (timeout, lost USB) and the like
            raise DriverError(f"generator {command}: {type(exc).__name__}: {exc}") from exc
        return reply.strip()

    def _write(self, command: str) -> None:
        """One write, then *OPC? = 1 and :SYST:ERR? = 0, as the lab's adapter does."""
        if self.resource is None:
            raise DriverError("generator is not open")
        try:
            self.resource.write(command)
        except Exception as exc:
            raise DriverError(f"generator {command}: {type(exc).__name__}: {exc}") from exc
        opc = self._query("*OPC?")
        if opc != "1":
            raise DriverError(f"generator {command}: *OPC? replied {opc!r}, expected '1'")
        error = self._query(":SYST:ERR?")
        code = error.split(",", 1)[0].strip()
        if not re.match(r"^[-+]?\d+$", code):
            raise DriverError(f"generator {command}: unexpected :SYST:ERR? reply {error!r}")
        if int(code) != 0:
            raise DriverError(f"generator {command}: the instrument reports {error!r}")

    def _on_off(self, command: str) -> bool:
        reply = self._query(command)
        if reply in ("ON", "1"):
            return True
        if reply in ("OFF", "0"):
            return False
        raise DriverError(f"generator {command}: expected ON/OFF or 1/0, got {reply!r}")

    def _number(self, command: str) -> float:
        return parse_number(self._query(command), f"generator {command}")

    # --- protocol -------------------------------------------------------------------------

    def open(self) -> None:
        pyvisa = _vendor("pyvisa")
        d = self.driver
        try:
            self.manager = pyvisa.ResourceManager()
            self.resource = self.manager.open_resource(str(d["visa_resource"]))
        except Exception as exc:
            raise DriverError(
                f"generator {d['visa_resource']} cannot be opened: {type(exc).__name__}: "
                f"{exc}. Is another program (LabGate) holding it?"
            ) from exc
        self.resource.timeout = int(d["visa_timeout_ms"])
        self.idn = self._query("*IDN?")
        check_idn(self.idn, str(d["model"]), str(d["serial_number"]))

    def _select_channel(self) -> None:
        """The session's first write: select CH1 on the instrument (once)."""
        if not self.channel_selected:
            self._write(f":SYST:CHAN:CUR CH{self._ch}")
            self.channel_selected = True

    def _modulation(self) -> dict[str, bool]:
        modes = [m.strip() for m in str(self.driver["modulation_modes"]).split(",") if m.strip()]
        return {m: self._on_off(f":SOUR{self._ch}:{m}:STAT?") for m in modes}

    def status(self) -> Status:
        ch = self._ch
        load = self._number(f":OUTP{ch}:LOAD?")
        modulation = self._modulation()
        values: Status = {
            "idn": self._query("*IDN?"),
            "ch1_on": self._on_off(":OUTP1?"),
            "ch2_on": self._on_off(":OUTP2?"),
            "amplitude_vpp": self._number(f":SOUR{ch}:VOLT?"),
            "frequency_hz": self._number(f":SOUR{ch}:FREQ?"),
            "offset_v": self._number(f":SOUR{ch}:VOLT:OFFS?"),
            "load_ohm": load,
            "load_hiz": self._is_hiz(load),
            "function": self._query(f":SOUR{ch}:FUNC?"),
            "amplitude_unit": self._query(f":SOUR{ch}:VOLT:UNIT?"),
            "modulation_off": not any(modulation.values()),
        }
        for mode, on in modulation.items():
            values[f"mod_{mode.lower().replace(':', '_')}_on"] = on
        return values

    def _is_hiz(self, load_ohm: float) -> bool:
        hiz = float(self.driver["load_hiz_readback_ohm"])
        return abs(load_ohm - hiz) <= hiz * 1e-6

    def set_output(self, enabled: bool) -> None:
        ch = self._ch
        self._select_channel()
        self._write(f":OUTP{ch} {'ON' if enabled else 'OFF'}")
        if self._on_off(f":OUTP{ch}?") != enabled:
            raise DriverError(f"generator CH{ch} did not switch {'on' if enabled else 'off'}")

    def set_voltage(self, amplitude_vpp: float, frequency_hz: float) -> None:
        d, ch = self.driver, self._ch
        on_now = [m for m, on in self._modulation().items() if on]
        if on_now:
            raise DriverError(
                f"generator modulation {', '.join(on_now)} is on: the waveform is not the plain "
                "sine profile; the operator switches it off, the executor never does"
            )
        if self._on_off(f":OUTP{ch}?"):  # already ON: only the amplitude changes
            self._check_profile(frequency_hz)
            self._select_channel()
            self._write(f":SOUR{ch}:VOLT {amplitude_vpp:.9g}")
        else:  # OFF: profile and amplitude first, ON last (never the other way round)
            self._select_channel()
            self._write(f":OUTP{ch}:LOAD {d['load']}")
            self._write(f":SOUR{ch}:FUNC {d['function']}")
            self._write(f":SOUR{ch}:VOLT:UNIT {d['amplitude_unit']}")
            self._write(f":SOUR{ch}:VOLT:OFFS {float(d['offset_v']):.9g}")
            self._write(f":SOUR{ch}:FREQ {frequency_hz:.9g}")
            self._write(f":SOUR{ch}:VOLT {amplitude_vpp:.9g}")
            self._check_profile(frequency_hz)
            self._check_amplitude(amplitude_vpp)
            self._write(f":OUTP{ch} ON")
        if not self._on_off(f":OUTP{ch}?"):
            raise DriverError(f"generator CH{ch} reads OFF after switching it on")
        self._check_profile(frequency_hz)
        self._check_amplitude(amplitude_vpp)

    def _check_profile(self, frequency_hz: float) -> None:
        d, ch = self.driver, self._ch
        problems = []
        function = self._query(f":SOUR{ch}:FUNC?")
        if function != str(d["function"]):
            problems.append(f"waveform {function!r}, expected {d['function']!r}")
        unit = self._query(f":SOUR{ch}:VOLT:UNIT?")
        if unit != str(d["amplitude_unit"]):
            problems.append(f"unit {unit!r}, expected {d['amplitude_unit']!r}")
        offset = self._number(f":SOUR{ch}:VOLT:OFFS?")
        if abs(offset - float(d["offset_v"])) > float(d["readback_tolerance_offset_v"]):
            problems.append(f"offset {offset} V, expected {d['offset_v']} V")
        load = self._number(f":OUTP{ch}:LOAD?")
        if str(d["load"]) == "INF" and not self._is_hiz(load):
            problems.append(f"load {load} Ohm, expected Hi-Z")
        frequency = self._number(f":SOUR{ch}:FREQ?")
        if abs(frequency - frequency_hz) > float(d["readback_tolerance_hz"]):
            problems.append(f"frequency {frequency} Hz, expected {frequency_hz} Hz")
        if problems:
            raise DriverError("generator readback: " + "; ".join(problems))

    def _check_amplitude(self, amplitude_vpp: float) -> None:
        ch = self._ch
        amplitude = self._number(f":SOUR{ch}:VOLT?")
        if abs(amplitude - amplitude_vpp) > float(self.driver["readback_tolerance_vpp"]):
            raise DriverError(
                f"generator readback: amplitude {amplitude} Vpp, expected {amplitude_vpp} Vpp"
            )

    def outputs_off(self) -> Status:
        """CH1 and CH2 OFF, both read back. Both writes are tried even if one fails."""
        errors = []
        try:  # the OFF commands name their channel: a failed selection does not stop them
            self._select_channel()
        except DriverError as exc:
            errors.append(str(exc))
        for channel in (1, 2):
            try:
                self._write(f":OUTP{channel} OFF")
            except DriverError as exc:
                errors.append(str(exc))
        states: Status = {}
        for channel in (1, 2):
            try:
                states[f"ch{channel}_on"] = self._on_off(f":OUTP{channel}?")
            except DriverError as exc:
                errors.append(str(exc))
        if errors or any(states.values()):
            raise DriverError(f"generator outputs not confirmed OFF: {states} {errors}")
        return states

    def close(self) -> None:
        """Release the VISA resource and manager; never sends a command."""
        resource, manager = self.resource, self.manager
        self.resource = self.manager = None
        errors = []
        for name, handle in (("resource", resource), ("resource manager", manager)):
            if handle is None:
                continue
            try:
                handle.close()
            except Exception as exc:
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
        if errors:
            raise DriverError("generator close: " + "; ".join(errors))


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
