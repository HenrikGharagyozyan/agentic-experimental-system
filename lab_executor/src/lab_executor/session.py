"""The devices of one session: opened once when first needed, closed once at the end.

A session lives for one plan (``lab_executor run``) or for a whole experiment
(``lab_executor serve``): then the SLM SDK is created once and stays open across all
batches (lab rule: no needless re-initialisation).

SLM. Every SDK call runs on one dedicated thread for the whole session (the SDK's thread
affinity is unknown; a timeout needs a thread anyway). ``Create_SDK`` gets the registry's
``open_timeout_s`` (60 s, as in the lab's worker). A call that does not return cannot be
cancelled: the session marks the SLM as hung, writes the ``slm_needs_reboot`` flag and the
process must end with ``os._exit`` after its results are written (``must_exit``). The flag
blocks the SLM in every later session until the operator reboots the PC and deletes it:
an SDK failure is recovered only by a reboot (lab rule).

Shutdown, every action tried even if another failed:
1. generator, if this session opened it:
   - emergency (a step failed, Ctrl+C, an SLM failure): CH1 and CH2 OFF, both read back;
   - normal end after commands that changed it (set_output / set_voltage): the same OFF,
     until the lab answers question 34 (keep the cell's history between runs or not);
   - normal end when it was only read: outputs untouched (reading never changes state);
   then the connection is closed;
2. camera: stop acquisition and close;
3. SLM: Delete_SDK; if it fails, flag + operator notice;
4. laser: only our serial port is closed; no command is sent (it has its own shutdown).
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any, Callable, Optional, TextIO, TypeVar

from lab_executor.devices.base import Camera, DeviceFactories, Generator, Laser, Slm, Status
from lab_executor.result import now_iso

SLM_FLAG = "slm_needs_reboot"
REBOOT_NOTICE = (
    "SLM SDK не закрылся или завис. Не запускайте программы, работающие с SLM. "
    "Восстановление — только перезагрузка ПК; после перезагрузки удалите файл {flag}."
)
T = TypeVar("T")


class SessionError(RuntimeError):
    """The session cannot provide a device (closed, or the SLM needs a reboot)."""


class SlmNeedsReboot(SessionError):
    pass


class SlmThread:
    """Runs every SLM call on the same single thread, each with a deadline."""

    def __init__(self, slm: Slm, open_timeout_s: float, call_timeout_s: float) -> None:
        self.slm = slm
        self.open_timeout_s = open_timeout_s
        self.call_timeout_s = call_timeout_s
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="slm-sdk")
        self.hung: Optional[str] = None

    def _call(self, what: str, fn: Callable[[], T], timeout_s: float) -> T:
        if self.hung:
            raise SlmNeedsReboot(f"SLM is hung ({self.hung})")
        future = self.pool.submit(fn)
        try:
            return future.result(timeout=timeout_s)
        except FutureTimeout:
            self.hung = f"{what} did not return within {timeout_s:g} s"
            raise SlmNeedsReboot(f"SLM {self.hung}") from None

    def open(self) -> None:
        self._call("open (Create_SDK)", self.slm.open, self.open_timeout_s)

    def shape(self) -> tuple[int, int]:
        return self._call("geometry query", self.slm.shape, self.call_timeout_s)

    def show(self, mask: Any) -> None:
        self._call("write (Write_image)", lambda: self.slm.show(mask), self.call_timeout_s)

    def close(self) -> None:
        try:
            self._call("close (Delete_SDK)", self.slm.close, self.call_timeout_s)
        finally:
            # never wait for a hung SDK thread: the process ends with os._exit then
            self.pool.shutdown(wait=not self.hung)


class _TrackedGenerator:
    """The session's generator: remembers whether any command may have changed its outputs."""

    def __init__(self, device: Generator) -> None:
        self.device = device
        self.changed = False

    def open(self) -> None:
        self.device.open()

    def status(self) -> Status:
        return self.device.status()

    def set_output(self, enabled: bool) -> None:
        self.changed = True  # before the call: a failed command may still have reached it
        self.device.set_output(enabled)

    def set_voltage(self, amplitude_vpp: float, frequency_hz: float) -> None:
        self.changed = True
        self.device.set_voltage(amplitude_vpp, frequency_hz)

    def outputs_off(self) -> Status:
        return self.device.outputs_off()

    def close(self) -> None:
        self.device.close()


class Session:
    def __init__(
        self,
        factories: DeviceFactories,
        state_dir: Path,
        out: TextIO,
        slm_open_timeout_s: float = 60.0,
        slm_call_timeout_s: float = 30.0,
    ) -> None:
        self.factories = factories
        self.state_dir = state_dir
        self.out = out
        self.slm_open_timeout_s = slm_open_timeout_s
        self.slm_call_timeout_s = slm_call_timeout_s
        self.closed = False
        self.slm: Optional[SlmThread] = None
        self.camera: Optional[Camera] = None
        self.generator: Optional[_TrackedGenerator] = None
        self.laser: Optional[Laser] = None

    # --- SLM flag ---------------------------------------------------------------------------

    @property
    def flag_path(self) -> Path:
        return self.state_dir / SLM_FLAG

    def slm_blocked(self) -> Optional[str]:
        """Why the SLM may not be opened (the flag's content), or None."""
        if not self.flag_path.exists():
            return None
        try:
            return self.flag_path.read_text(encoding="utf-8").strip() or "flag present"
        except OSError:
            return "flag present"

    def _raise_flag(self, reason: str) -> str:
        """Write the flag (once: the first reason stays) and tell the operator."""
        if not self.flag_path.exists():
            self.state_dir.mkdir(parents=True, exist_ok=True)
            self.flag_path.write_text(
                json.dumps({"since": now_iso(), "reason": reason}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        notice = REBOOT_NOTICE.format(flag=self.flag_path)
        self.out.write(f"\n!!! {notice}\n!!! Причина: {reason}\n")
        self.out.flush()
        return notice

    @property
    def must_exit(self) -> bool:
        """An SLM call is stuck in the SDK: write results, then end with os._exit."""
        return self.slm is not None and self.slm.hung is not None

    # --- devices ----------------------------------------------------------------------------

    @property
    def opened(self) -> bool:
        """Some device was created in this session (and may need the shutdown)."""
        return any(d is not None for d in (self.slm, self.camera, self.generator, self.laser))

    def _check_open(self) -> None:
        if self.closed:
            raise SessionError("the session is closed (after a shutdown); start a new one")

    def get_slm(self) -> SlmThread:
        self._check_open()
        if self.slm is None:
            blocked = self.slm_blocked()
            if blocked:
                raise SlmNeedsReboot(
                    f"SLM blocked until the PC is rebooted: {self.flag_path} ({blocked})"
                )
            self.slm = SlmThread(
                self.factories.slm(), self.slm_open_timeout_s, self.slm_call_timeout_s
            )
            try:
                self.slm.open()
            except SlmNeedsReboot as exc:
                self._raise_flag(str(exc))
                raise
        return self.slm

    def get_camera(self) -> Camera:
        self._check_open()
        if self.camera is None:
            self.camera = self.factories.camera()  # kept even if open fails: close() is safe
            self.camera.open()
        return self.camera

    def get_generator(self) -> Generator:
        self._check_open()
        if self.generator is None:
            self.generator = _TrackedGenerator(self.factories.generator())
            self.generator.open()
        return self.generator

    def get_laser(self) -> Laser:
        self._check_open()
        if self.laser is None:
            self.laser = self.factories.laser()
            self.laser.open()
        return self.laser

    # --- shutdown ---------------------------------------------------------------------------

    def close(self, reason: str, *, emergency: bool) -> dict[str, Any]:
        """Bring every device this session touched to its safe state; never raises.

        ``emergency``: a step failed, Ctrl+C, an SLM failure - the generator's outputs go
        OFF whatever happened before. A normal end leaves a generator that was only read
        untouched.
        """
        actions: dict[str, str] = {}
        notice: Optional[str] = None

        def attempt(name: str, action: Callable[[], Any]) -> bool:
            try:
                value = action()
            except BaseException as exc:  # Ctrl+C during shutdown must not skip the rest
                actions[name] = f"failed: {type(exc).__name__}: {exc}"
                return False
            actions[name] = "done" if value is None else f"done: {value}"
            return True

        if self.generator is not None:
            if emergency:
                attempt("generator_outputs_off", self.generator.outputs_off)
            elif self.generator.changed:
                # TODO(later): lab question 34 decides whether a normal end keeps CH1 on.
                if attempt("generator_outputs_off", self.generator.outputs_off):
                    actions["generator_outputs_off"] += " (normal end after generator "
                    actions["generator_outputs_off"] += "commands: rule until question 34)"
            else:
                actions["generator_outputs_off"] = "not touched: only read in this session"
            attempt("generator_closed", self.generator.close)
        else:
            actions["generator_outputs_off"] = "not opened in this session"
        if self.camera is not None:
            attempt("camera_closed", self.camera.close)
        if self.slm is not None:
            if self.slm.hung:  # never call into a stuck SDK again
                actions["slm_closed"] = f"not attempted: SLM {self.slm.hung}"
                notice = self._raise_flag(f"SLM {self.slm.hung}")
            elif not attempt("slm_closed", self.slm.close):
                notice = self._raise_flag(f"Delete_SDK failed: {actions['slm_closed']}")
        if self.laser is not None:
            attempt("laser_port_closed", self.laser.close)  # no command to the laser
        self.closed = True
        record = {
            "reason": reason,
            "at": now_iso(),
            "actions": actions,
            "operator_notice": notice,
        }
        self.out.write(f"Завершение сессии ({reason}):\n")
        for name, outcome in actions.items():
            self.out.write(f"  {name}: {outcome}\n")
        self.out.flush()
        return record


def wait(seconds: float, sleep: Callable[[float], None] = time.sleep) -> None:
    """A planned wait (dwell); Ctrl+C interrupts it like any other step."""
    if seconds > 0:
        sleep(seconds)
