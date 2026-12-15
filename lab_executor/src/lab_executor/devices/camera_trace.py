"""Per-run camera diagnostics. Inspect only modules loaded in this process."""

import ctypes
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Optional

from lab_executor.result import now_iso


def _loaded_camera_dll() -> Optional[str]:
    if os.name != "nt":
        return None
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel.GetModuleHandleW
    handle.argtypes = (ctypes.c_wchar_p,)
    handle.restype = ctypes.c_void_p
    module = handle("CAlkUSB3-64.dll")
    if not module:
        return None
    filename = kernel.GetModuleFileNameW
    filename.argtypes = (ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32)
    filename.restype = ctypes.c_uint32
    buf = ctypes.create_unicode_buffer(32768)
    length = filename(module, buf, len(buf))
    if not 0 < length < len(buf):
        raise ctypes.WinError(ctypes.get_last_error())
    return buf.value


class CameraTrace:
    def __init__(self) -> None:
        self.path: Optional[Path] = None
        self.snapshot: Optional[dict[str, Any]] = None

    def bind(self, directory: Path) -> None:
        self.path = directory / "camera-sdk.jsonl"
        self.path.touch()  # Fail before opening a camera if the run folder is unwritable.
        self.runtime()
        if self.snapshot is not None:
            self.event("opening_snapshot", reused_session=True, **self.snapshot)

    def event(self, event: str, **details: Any) -> None:
        if self.path is None:
            return
        if event == "stage":
            details["started_at"] = now_iso()
        try:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(event=event, t_mono_ns=time.monotonic_ns(),
                                             **details), ensure_ascii=False) + "\n")
                stream.flush()
        except OSError as exc:
            # Losing the diagnostics must not prevent an SDK restore or close.
            print(f"Camera trace {self.path}: {exc}", file=sys.stderr, flush=True)

    def runtime(self) -> None:
        if self.path is None:
            return
        try:
            dll = _loaded_camera_dll()
            lookup_error = None
        except OSError as exc:
            dll, lookup_error = None, str(exc)
        self.event("runtime", executable=sys.executable,
                   alkusb3=getattr(sys.modules.get("alkusb3"), "__file__", None),
                   core=getattr(sys.modules.get("alkusb3._core"), "__file__", None),
                   camera_dll=dll, dll_lookup_error=lookup_error)

    def operation(self, action: str, target: str, fn: Callable[[], Any], **details: Any) -> Any:
        if self.path is None:
            return fn()
        self.event("before", action=action, target=target, **details)
        try:
            value = fn()
        except BaseException as exc:
            self.event("exception", action=action, target=target, **details,
                       exception_type=type(exc).__name__, message=str(exc),
                       traceback=traceback.format_exc())
            self.runtime()  # Includes dependencies first loaded during a failed SDK call.
            raise
        if isinstance(value, (bytes, bytearray, memoryview)):
            result: Any = {"bytes": len(value)}
        elif value is None or isinstance(value, (str, int, float, bool)):
            result = value
        else:
            result = {"type": type(value).__name__}
        self.event("returned", action=action, target=target, result=result)
        return value

    def read(self, device: Any, name: str, owner: str = "camera") -> Any:
        return self.operation("read", f"{owner}.{name}", lambda: getattr(device, name))

    def write(self, device: Any, name: str, value: Any, owner: str = "camera") -> None:
        self.operation("write", f"{owner}.{name}", lambda: setattr(device, name, value),
                       value=value)
