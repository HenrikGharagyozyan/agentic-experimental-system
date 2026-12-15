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
import inspect
import re
import time
from pathlib import Path
from typing import Any, Optional

from lab_executor.devices.base import DeviceFactories, Frame, SdkFailure, Status
from lab_executor.devices.camera_trace import CameraTrace
from lab_executor.limits import Registry


class DriverError(RuntimeError):
    """A device answered unexpectedly or failed a check; its state is unknown."""


class SlmSdkFailure(DriverError, SdkFailure):
    """The Blink SDK failed in Create_SDK: the PC must be rebooted (lab rule)."""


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
    """Meadowlark SLM through the Blink SDK's C wrapper (ctypes), board 1.

    [audit] §1.1 (the lab's working adapter): the wrapper DLL is loaded from the SDK folder
    after os.add_dll_directory; Create_SDK(bit depth, out board count, out constructed,
    nematic, RAM write, GPU, max transient frames, regional LUT NULL); the geometry from
    Get_image_width / Get_image_height; Load_LUT_file(board, path) == 0; Write_image(board,
    uint8 pointer, bytes, wait_for_trigger, flip, refresh, timeout ms) == 0;
    ImageWriteComplete(board, timeout ms) == 0; then the settle wait (60 ms); Delete_SDK.

    The LUT is checked (SHA-256 against the registry) before the SDK is touched, and only
    the registry's file is ever loaded. close() is safe after a failed or partial open:
    Delete_SDK is called whenever Create_SDK returned. Every call runs on the session's
    one SLM thread (session.SlmThread), which also enforces the timeouts.
    """

    def __init__(self, driver: dict[str, Any]) -> None:
        self.driver = driver
        self.dll: Any = None
        self.dll_dir: Any = None
        self.created = False
        self.geometry: Optional[tuple[int, int]] = None
        self.sleep = time.sleep

    def _load_wrapper(self) -> tuple[Any, Any]:
        """(wrapper DLL, DLL directory handle). Windows only; tests replace this method."""
        import ctypes
        import os

        sdk = str(self.driver["sdk_dir"])
        add_dll_directory = getattr(os, "add_dll_directory", None)
        if add_dll_directory is None:
            raise DriverError("the Blink SDK needs Windows (os.add_dll_directory)")
        handle = add_dll_directory(sdk)
        try:
            dll = ctypes.CDLL(str(Path(sdk) / str(self.driver["wrapper_dll"])))
        except OSError as exc:
            handle.close()
            raise DriverError(f"Blink wrapper cannot be loaded from {sdk}: {exc}") from exc
        return dll, handle

    @property
    def _board(self) -> "Any":
        import ctypes

        return ctypes.c_uint(int(self.driver["board"]))

    def open(self) -> None:
        import ctypes

        d = self.driver
        lut = check_lut_file(str(d["lut_file"]), str(d["lut_sha256"]))
        try:
            lut_path = str(lut).encode("ascii")
        except UnicodeEncodeError as exc:
            raise DriverError(f"SLM LUT path {lut} is not ASCII") from exc
        self.dll, self.dll_dir = self._load_wrapper()
        self.dll.Get_last_error_message.restype = ctypes.c_char_p
        self.dll.Create_SDK.restype = None
        self.dll.Delete_SDK.restype = None
        boards, constructed = ctypes.c_uint(0), ctypes.c_uint(0)
        try:
            self._create_sdk(boards, constructed)
        except Exception as exc:  # e.g. an access violation inside the SDK (Oct 2026)
            raise SlmSdkFailure(f"SLM Create_SDK raised {type(exc).__name__}: {exc}") from exc
        self.created = True  # Create_SDK returned: Delete_SDK is due whatever follows
        if not constructed.value:
            raise SlmSdkFailure(f"SLM Create_SDK failed: {self._last_error()}")
        self._check_geometry_and_load_lut(boards.value, lut, lut_path)

    def _create_sdk(self, boards: Any, constructed: Any) -> None:
        import ctypes

        d = self.driver
        self.dll.Create_SDK(
            ctypes.c_uint(int(d["bit_depth"])),
            ctypes.byref(boards),
            ctypes.byref(constructed),
            ctypes.c_uint(int(bool(d["nematic"]))),
            ctypes.c_uint(int(bool(d["ram_write_enable"]))),
            ctypes.c_uint(int(bool(d["use_gpu"]))),
            ctypes.c_uint(int(d["max_transient_frames"])),
            None,  # regional LUT: NULL
        )

    def _check_geometry_and_load_lut(self, boards: int, lut: Path, lut_path: bytes) -> None:
        import ctypes

        d = self.driver
        if boards < int(d["board"]):
            raise DriverError(f"SLM: {boards} board(s) found, board {d['board']} needed")
        width = int(self.dll.Get_image_width(self._board))
        height = int(self.dll.Get_image_height(self._board))
        expected = (int(d["height_px"]), int(d["width_px"]))
        if (height, width) != expected:
            raise DriverError(
                f"SLM reports {width} x {height} px, the registry expects "
                f"{expected[1]} x {expected[0]}: wrong SLM or SDK configuration"
            )
        self.geometry = (height, width)
        status = int(self.dll.Load_LUT_file(self._board, ctypes.c_char_p(lut_path)))
        if status != 0:
            raise DriverError(f"SLM Load_LUT_file({lut}) returned {status}: {self._last_error()}")

    def _last_error(self) -> str:
        try:
            message = self.dll.Get_last_error_message()
        except Exception as exc:  # the message is a courtesy; never hide the real failure
            return f"(no SDK message: {type(exc).__name__})"
        if isinstance(message, bytes):
            return message.decode("ascii", errors="replace") or "(empty SDK message)"
        return str(message)

    def shape(self) -> tuple[int, int]:
        if self.geometry is None:
            raise DriverError("SLM is not open")
        return self.geometry

    def show(self, mask: Any) -> None:
        import ctypes

        import numpy as np

        d = self.driver
        image = np.ascontiguousarray(mask)
        if image.dtype != np.uint8 or tuple(image.shape) != self.shape():
            raise DriverError(
                f"SLM mask must be uint8 {self.shape()}, got {image.dtype} {image.shape}"
            )
        status = int(
            self.dll.Write_image(
                self._board,
                image.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
                ctypes.c_uint(int(image.nbytes)),
                ctypes.c_uint(int(d["wait_for_trigger"])),
                ctypes.c_uint(int(d["flip"])),
                ctypes.c_uint(int(d["refresh"])),
                ctypes.c_uint(int(d["write_timeout_ms"])),
            )
        )
        if status != 0:
            raise DriverError(f"SLM Write_image returned {status}: {self._last_error()}")
        status = int(
            self.dll.ImageWriteComplete(
                self._board, ctypes.c_uint(int(d["write_complete_timeout_ms"]))
            )
        )
        if status != 0:
            raise DriverError(f"SLM ImageWriteComplete returned {status}: {self._last_error()}")
        self.sleep(float(d["settle_after_write_ms"]) / 1000.0)

    def close(self) -> None:
        """Delete_SDK if Create_SDK returned, then release the DLL directory."""
        try:
            if self.created:
                self.created = False
                self.dll.Delete_SDK()
        finally:
            handle, self.dll_dir = self.dll_dir, None
            if handle is not None:
                handle.close()


class RealCamera:
    """Indexed Celera camera. Opening snapshots state; only capture configures it."""

    TRIGGERS = (
        "acquisition_start_trigger", "frame_start_trigger",
        "line_start_trigger", "exposure_end_trigger",
    )

    def __init__(self, driver: dict[str, Any]) -> None:
        self.trace = CameraTrace()
        self.driver = driver
        if driver["acquisition_mode"] != "free_run":
            raise DriverError(f"unsupported camera acquisition_mode: {driver['acquisition_mode']!r}")
        self.timeout_ms = _integer(driver["image_timeout_ms"], "image_timeout_ms")
        self.preflight_frames = _integer(driver["preflight_frames"], "preflight_frames")
        self.discard_frames = _integer(
            driver["post_mask_discard_frames"], "post_mask_discard_frames"
        )
        if min(self.timeout_ms, self.preflight_frames, self.discard_frames) <= 0:
            raise DriverError("camera timeout, preflight and discard counts must be positive")
        self.dev: Any = None
        self.serial = "not exposed"
        self.shape = (0, 0)
        self.original_acquire = False
        self.original_timeout = 0
        self.triggers: dict[str, tuple[Any, bool]] = {}
        self.configuring = False
        self.armed = False

    def set_trace_dir(self, directory: Path) -> None:
        self.trace.bind(directory)

    def open(self) -> None:
        self.trace.snapshot = None
        read = self.trace.read
        sdk = self.trace.operation("import", "alkusb3", lambda: _vendor("alkusb3"))
        dev = self.dev = self.trace.operation("call", "alkusb3.celera_camera", sdk.celera_camera)
        self.trace.runtime()
        index = _integer(self.driver.get("camera_index", 0), "camera_index")
        try:
            self.trace.write(dev, "camera", index)
        except Exception as exc:
            if "#119" in str(exc) and "slave device number mismatch" in str(exc).lower():
                raise DriverError(
                    f"camera index {index}: {exc}. Close Player/Blink, then replug "
                    "or power-cycle the camera before checking again."
                ) from exc
            raise

        if inspect.getattr_static(dev, "serial_number", None) is None:
            self.serial = "not exposed"
            print(f"Camera index {index}: serial could not be checked (not exposed)", flush=True)
        else:
            self.serial = str(read(dev, "serial_number"))
            print(f"Camera index {index}: serial {self.serial}", flush=True)
            if self.serial != self.driver["serial_number"]:
                raise DriverError(
                    f"camera index {index} serial {self.serial!r}, "
                    f"expected {self.driver['serial_number']!r}"
                )
        self.original_acquire = bool(read(dev, "acquire"))
        self.original_timeout = _integer(read(dev, "image_timeout"), "image_timeout")
        self.shape = (
            _integer(read(dev, "image_size_y"), "image_size_y"),
            _integer(read(dev, "image_size_x"), "image_size_x"),
        )
        coding = read(dev, "color_coding")
        trigger_states: Status = {}
        for name in self.TRIGGERS:
            module = read(dev, name)
            if read(module, "available", name):
                self.triggers[name] = (module, bool(read(module, "enabled", name)))
                trigger_states[name] = self.triggers[name][1]
            else:
                trigger_states[name] = "unavailable"
        self.trace.snapshot = dict(
            serial=self.serial, camera_index=index, acquire=self.original_acquire,
            color_coding=str(coding), image_size_x=self.shape[1], image_size_y=self.shape[0],
            image_timeout=self.original_timeout, triggers=trigger_states,
        )
        if self.trace.path is not None and "acquisition_start_trigger" in self.triggers:
            owner = "acquisition_start_trigger"
            trigger, _ = self.triggers[owner]
            try:
                source = str(read(trigger, "source", owner).name)
            except Exception:
                source = "unavailable"  # Diagnostic only; the SDK error is already traced.
            self.trace.snapshot["acquisition_start_trigger_source"] = source
        self.trace.event("opening_snapshot", **self.trace.snapshot)
        self.trace.runtime()
        print(
            f"Camera snapshot: acquire={self.original_acquire}, color_coding={coding}, "
            f"image_size_x={self.shape[1]}, image_size_y={self.shape[0]}, "
            f"image_timeout={self.original_timeout} ms, triggers={trigger_states}", flush=True,
        )
        if coding != read(sdk.color_coding, "mono8", "alkusb3.color_coding"):
            raise DriverError(f"camera color_coding is {coding}, capture requires mono8")
        if min(self.shape) <= 0:
            raise DriverError(f"camera image dimensions are invalid: {self.shape}")

    def status(self) -> Status:
        read = self.trace.read
        dev = self.dev
        burst = bool(read(dev, "acquisition_burst_available"))
        status: Status = {
            "serial_number": self.serial,
            "acquire": bool(read(dev, "acquire")),
            "color_coding": str(read(dev, "color_coding")),
            "image_timeout": _integer(read(dev, "image_timeout"), "image_timeout"),
            "frames": _integer(read(dev, "num_of_acquired_frames"), "num_of_acquired_frames"),
            "burst_available": burst,
            "roi_x": _integer(read(dev, "image_start_x"), "image_start_x"),
            "roi_y": _integer(read(dev, "image_start_y"), "image_start_y"),
            "roi_width": _integer(read(dev, "image_size_x"), "image_size_x"),
            "roi_height": _integer(read(dev, "image_size_y"), "image_size_y"),
            "shutter_ticks": _integer(read(dev, "shutter"), "shutter"),
            "frame_rate_fps": float(read(dev, "frame_rate")),
        }
        for name in self.TRIGGERS:
            status[name] = "unavailable"
            if name in self.triggers:
                status[name] = bool(read(self.triggers[name][0], "enabled", name))
        if "acquisition_start_trigger" in self.triggers:
            owner = "acquisition_start_trigger"
            trigger, _ = self.triggers[owner]
            status["trigger_source"] = str(read(trigger, "source", owner).name)
            status["trigger_enabled"] = bool(read(trigger, "enabled", owner))
            if read(trigger, "delay_available", owner):
                status["trigger_delay"] = _integer(read(trigger, "delay", owner), "trigger delay")
        if burst:
            status["burst_length"] = _integer(read(dev, "acquisition_burst_length"), "burst length")
        return status

    def _set(self, device: Any, name: str, value: Any, owner: str = "camera") -> None:
        self.trace.write(device, name, value, owner)
        observed = self.trace.read(device, name, owner)
        if observed != value:
            raise DriverError(f"camera {name} read {observed!r}, expected {value!r}")

    def capture(self, *, after_mask: bool = False) -> Frame:
        import numpy as np

        if not self.armed:
            self.trace.event("stage", name="arming")
            self.configuring = True  # even a setter that raises can already have applied
            self._set(self.dev, "acquire", False)
            self._set(self.dev, "image_timeout", self.timeout_ms)
            for name, (module, _) in self.triggers.items():
                self._set(module, "enabled", False, name)
            self._set(self.dev, "acquire", True)
            self.trace.runtime()
            for index in range(self.preflight_frames):
                self.trace.event("stage", name="preflight", index=index)
                self._read()
            self.armed = True
        if after_mask:
            for index in range(self.discard_frames):
                self.trace.event("stage", name="post_mask_discard", index=index)
                self._read()
        self.trace.event("stage", name="capture")
        raw, counter = self._read()
        image = np.frombuffer(raw, np.uint8).reshape(self.shape).copy()
        return Frame(image=image, counter=counter, t_mono=time.monotonic())

    def _read(self) -> tuple[bytes, int]:
        dev = self.dev
        before = _integer(self.trace.read(dev, "num_of_acquired_frames"), "num_of_acquired_frames")
        expected = self.shape[0] * self.shape[1]
        try:
            raw = self.trace.operation(
                "call", "camera.get_raw_data", lambda: dev.get_raw_data(sync=True), sync=True
            )
        except Exception as exc:
            try:
                after = str(self.trace.read(dev, "num_of_acquired_frames"))
            except Exception:
                after = "unavailable"
            raise DriverError(
                f"camera sync read failed (timeout {self.timeout_ms} ms, counter "
                f"{before} -> {after}, expected {expected} bytes): {exc}"
            ) from exc
        counter = _integer(self.trace.read(dev, "num_of_acquired_frames"), "num_of_acquired_frames")
        size = 0 if raw is None else len(raw)
        if counter <= before or size != expected:
            raise DriverError(
                f"camera sync read: counter {before} -> {counter}, {size} bytes, "
                f"expected an advancing counter and {expected} bytes (timeout {self.timeout_ms} ms)"
            )
        return raw, counter

    def close(self) -> None:
        dev = self.dev
        if dev is None:
            return
        self.trace.event("stage", name="cleanup")
        errors = []

        def restore(target: Any, name: str, value: Any, owner: str = "camera") -> bool:
            try:
                self._set(target, name, value, owner)
                return True
            except BaseException as exc:
                errors.append(f"{name}={value}: {type(exc).__name__}: {exc}")
                return False

        try:
            if self.configuring and restore(dev, "acquire", False):
                for name, (module, enabled) in self.triggers.items():
                    restore(module, "enabled", enabled, name)
                restore(dev, "image_timeout", self.original_timeout)
                if self.original_acquire:
                    restore(dev, "acquire", True)
        finally:
            try:
                self.trace.operation("call", "camera.close", dev.close)
            except BaseException as exc:
                errors.append(f"close: {type(exc).__name__}: {exc}")
            finally:
                self.dev = None
                self.triggers.clear()
                self.configuring = self.armed = False
        if errors:
            raise DriverError("camera cleanup: " + "; ".join(errors))


def _integer(value: Any, what: str) -> int:
    """An SDK integer property; anything else (a method, a string, a bool) is an error."""
    if not isinstance(value, (bool, str)):
        try:
            number = int(value)
            if number == value:
                return number
        except (TypeError, ValueError):
            pass
    raise DriverError(f"camera {what}: expected an integer, got {value!r}")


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
