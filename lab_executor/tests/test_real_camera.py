"""Exercise the indexed Celera protocol without loading a vendor SDK."""

import io
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from lab_executor.checks import write_check_plan
from lab_executor.devices.fake import FakeBench
from lab_executor.devices.real import DriverError, RealCamera
from lab_executor.limits import load_registry
from lab_executor.runner import execute_plan
from lab_executor.session import Session

DRIVER = dict(load_registry().devices["lab_camera"].driver)


class Trigger:
    def __init__(self, dev: "Celera", name: str, available: bool, enabled: bool) -> None:
        self.dev = dev
        self.name = name
        self.available = available
        self._enabled = enabled
        self.source = SimpleNamespace(name="external")
        self.delay_available = True
        self.delay = 30

    @property
    def enabled(self) -> bool:
        assert self.available
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        assert self.available and not self.dev.acquire
        self.dev.events.append((self.name, value))
        self._enabled = value


class Celera:
    image_size_x, image_size_y = 3, 2
    image_start_x, image_start_y = 20, 10
    shutter, frame_rate = 3754, 30.0
    color_coding = "mono8"
    acquisition_burst_available = True
    acquisition_burst_length = 4

    def __init__(self) -> None:
        self.events: list[tuple[str, Any]] = []
        self.index = -1
        self.serial = "A0805E3B"
        self.acquire = False
        self.image_timeout = 700
        self.num_of_acquired_frames = 40
        self.failure = ""
        self.acquisition_start_trigger = Trigger(self, "start", True, True)
        self.frame_start_trigger = Trigger(self, "frame", True, False)
        self.line_start_trigger = Trigger(self, "line", False, False)
        self.exposure_end_trigger = Trigger(self, "end", True, True)

    def __setattr__(self, name: str, value: Any) -> None:
        if "events" in vars(self) and name in ("acquire", "image_timeout"):
            if name == "image_timeout" and name in vars(self):
                assert not self.acquire
            self.events.append((name, value))
        super().__setattr__(name, value)

    @property
    def serial_number(self) -> str:
        assert self.index >= 0, "Camera not connected."
        return self.serial

    @property
    def camera(self) -> int:
        return self.index

    @camera.setter
    def camera(self, value: int) -> None:
        self.events.append(("index", value))
        if self.failure == "open":
            raise RuntimeError("#119: slave device number mismatch")
        self.index = value

    def get_raw_data(self, sync: bool) -> bytes:
        assert sync and self.acquire
        assert not any(t.enabled for t in (
            self.acquisition_start_trigger, self.frame_start_trigger, self.exposure_end_trigger
        ))
        self.events.append(("read", sync))
        if self.failure == "timeout":
            raise TimeoutError("SDK timed out")
        if self.failure == "interrupt":
            raise KeyboardInterrupt
        if self.failure != "stale":
            self.num_of_acquired_frames += 2
        return bytes([self.num_of_acquired_frames]) * (5 if self.failure == "short" else 6)

    def close(self) -> None:
        self.events.append(("close", self.acquire))


@pytest.fixture
def dev(monkeypatch: pytest.MonkeyPatch) -> Celera:
    dev = Celera()
    dev.events.clear()
    sdk = SimpleNamespace(celera_camera=lambda: dev, color_coding=SimpleNamespace(mono8="mono8"))
    monkeypatch.setitem(sys.modules, "alkusb3", sdk)
    return dev


def test_status_only_preserves_acquiring_camera(dev: Celera) -> None:
    camera = RealCamera({k: v for k, v in DRIVER.items() if k != "camera_index"})
    dev.acquire = True
    dev.events.clear()
    camera.open()
    status = camera.status()
    assert status["serial_number"] == dev.serial and status["acquire"] is True
    assert status["color_coding"] == "mono8" and status["image_timeout"] == 700
    assert status["line_start_trigger"] == "unavailable"
    assert status["trigger_source"] == "external"
    camera.close()
    camera.close()
    assert dev.events == [("index", 0), ("close", True)]


@pytest.mark.parametrize("acquiring", [False, True])
def test_free_run_and_restore(dev: Celera, acquiring: bool) -> None:
    dev.acquire = acquiring
    dev.events.clear()
    camera = RealCamera({**DRIVER, "camera_index": 2})
    camera.open()
    frame = camera.capture(after_mask=True)
    assert frame.image.shape == (2, 3) and frame.image.dtype == np.uint8
    assert frame.image.flags.owndata and np.all(frame.image == 48)
    assert frame.counter == 48 and camera.capture().counter == 50
    camera.close()
    expected = [
        ("index", 2), ("acquire", False), ("image_timeout", 2000),
        ("start", False), ("frame", False), ("end", False), ("acquire", True),
        *[("read", True)] * 5, ("acquire", False),
        ("start", True), ("frame", False), ("end", True), ("image_timeout", 700),
    ]
    if acquiring:
        expected.append(("acquire", True))
    assert dev.events == expected + [("close", acquiring)]


@pytest.mark.parametrize(("failure", "message"), [
    ("stale", "40 -> 40, 6 bytes"),
    ("short", "40 -> 42, 5 bytes"),
    ("timeout", "timeout 2000 ms, counter 40 -> 40"),
])
def test_read_failure_stops_after_one_read(dev: Celera, failure: str, message: str) -> None:
    camera = RealCamera(DRIVER)
    dev.failure = failure
    camera.open()
    with pytest.raises(DriverError, match=message):
        camera.capture()
    camera.close()
    assert dev.events.count(("read", True)) == 1
    assert dev.events[-2:] == [("image_timeout", 700), ("close", False)]


@pytest.mark.parametrize("failing_action", ["write", "read"])
def test_frame_run_traces_setter_separately_from_readback(
    tmp_path: Path, dev: Celera, monkeypatch: pytest.MonkeyPatch, failing_action: str
) -> None:
    registry = load_registry()
    folder = write_check_plan("frame", registry, tmp_path)
    trace_file = folder / "camera-sdk.jsonl"

    def events() -> list[dict[str, Any]]:
        return [json.loads(line) for line in trace_file.read_text("utf-8").splitlines()]

    def fail_inside_sdk() -> None:
        # The exact operation must be on disk before the SDK can raise or hang.
        last = events()[-1]
        assert (last["event"], last["action"], last["target"]) == (
            "before", failing_action, "camera.acquire",
        )
        raise UserWarning("simulated SDK failure")

    original_set = Celera.__setattr__

    def set_value(device: Celera, name: str, value: Any) -> None:
        if failing_action == "write" and name == "acquire" and value is True:
            fail_inside_sdk()
        original_set(device, name, value)

    def get_value(device: Celera, name: str) -> Any:
        value = object.__getattribute__(device, name)
        if failing_action == "read" and name == "acquire" and value is True:
            fail_inside_sdk()
        return value

    monkeypatch.setattr(Celera, "__setattr__", set_value)
    monkeypatch.setattr(Celera, "__getattribute__", get_value)
    monkeypatch.setattr(sys.modules["alkusb3"], "__file__", "sdk/__init__.py", raising=False)
    monkeypatch.setitem(sys.modules, "alkusb3._core", SimpleNamespace(__file__="sdk/core.pyd"))
    monkeypatch.setattr("lab_executor.devices.camera_trace._loaded_camera_dll",
                        lambda: "loaded/CAlkUSB3-64.dll")
    bench = FakeBench()
    factories = replace(bench.factories(), camera=lambda: RealCamera(DRIVER))
    out = io.StringIO()
    session = Session(factories, tmp_path, out)
    result = execute_plan(session, registry, folder, devices="real", read=lambda _: "yes",
                          out=out, close_after=True)
    assert result.status == "FAILED" and bench.journal == []
    trace = events()
    error, = [e for e in trace if e["event"] == "exception"]
    assert (error["action"], error["target"]) == (failing_action, "camera.acquire")
    assert error["exception_type"] == "UserWarning" and "fail_inside_sdk" in error["traceback"]
    snapshot, = [e for e in trace if e["event"] == "opening_snapshot"]
    assert snapshot["acquire"] is False and snapshot["image_timeout"] == 700
    assert snapshot["triggers"]["acquisition_start_trigger"] is True
    assert all(e.get("target") != "acquisition_start_trigger.source" for e in trace)
    runtime = next(e for e in trace if e["event"] == "runtime" and e["core"])
    assert (runtime["executable"], runtime["alkusb3"], runtime["core"], runtime["camera_dll"]) == (
        sys.executable, "sdk/__init__.py", "sdk/core.pyd", "loaded/CAlkUSB3-64.dll",
    )
    assert trace[-1]["target"] == "camera.close" and trace[-1]["event"] == "returned"
    assert dev.image_timeout == 700 and dev.acquisition_start_trigger.enabled


def test_trace_preserves_frame_sdk_sequence(
    tmp_path: Path, dev: Celera, monkeypatch: pytest.MonkeyPatch
) -> None:
    def sequence(traced: bool) -> list[tuple[str, str, dict[str, Any]]]:
        camera = RealCamera(DRIVER)
        operations = []
        perform = camera.trace.operation

        def record(action: str, target: str, fn: Any, **details: Any) -> Any:
            operations.append((action, target, details))
            return perform(action, target, fn, **details)

        monkeypatch.setattr(camera.trace, "operation", record)
        if traced:
            camera.set_trace_dir(tmp_path)
        camera.open()
        camera.capture()
        camera.close()
        return operations

    assert sequence(False) == sequence(True)


def test_trace_records_preflight_counters_and_read_failure(
    tmp_path: Path, dev: Celera
) -> None:
    camera = RealCamera(DRIVER)
    camera.set_trace_dir(tmp_path)
    camera.open()
    dev.failure = "timeout"
    with pytest.raises(DriverError, match="40 -> 40"):
        camera.capture()
    camera.close()
    trace = [json.loads(line) for line in (tmp_path / "camera-sdk.jsonl").read_text().splitlines()]
    counter_reads = [e for e in trace if e.get("target") == "camera.num_of_acquired_frames"]
    assert [e["event"] for e in counter_reads] == ["before", "returned", "before", "returned"]
    assert [e["result"] for e in counter_reads if e["event"] == "returned"] == [40, 40]
    error, = [e for e in trace if e["event"] == "exception"]
    assert error["target"] == "camera.get_raw_data" and error["exception_type"] == "TimeoutError"


def test_capture_uses_registry_timeout_and_frame_counts(dev: Celera) -> None:
    camera = RealCamera({
        **DRIVER, "image_timeout_ms": 350, "preflight_frames": 1, "post_mask_discard_frames": 3,
    })
    camera.open()
    camera.capture()
    assert dev.image_timeout == 350 and dev.events.count(("read", True)) == 2
    camera.capture(after_mask=True)
    assert dev.events.count(("read", True)) == 6
    dev.failure = "timeout"
    with pytest.raises(DriverError, match="timeout 350 ms"):
        camera.capture()
    camera.close()
    assert dev.image_timeout == 700


def test_unsupported_mode_fails_before_open(dev: Celera) -> None:
    with pytest.raises(DriverError, match="unsupported camera acquisition_mode"):
        RealCamera({**DRIVER, "acquisition_mode": "software"})
    assert not dev.events


def test_interrupt_during_preflight_restores_running_camera(dev: Celera) -> None:
    dev.acquire = True
    dev.failure = "interrupt"
    camera = RealCamera(DRIVER)
    camera.open()
    with pytest.raises(KeyboardInterrupt):
        camera.capture()
    camera.close()
    assert dev.acquisition_start_trigger.enabled and dev.exposure_end_trigger.enabled
    assert dev.events[-3:] == [("image_timeout", 700), ("acquire", True), ("close", True)]


@pytest.mark.parametrize(("attr", "value", "message"), [
    ("serial", "other", "other.*A0805E3B"),
    ("color_coding", "mono16", "mono16.*mono8"),
    ("failure", "open", "#119.*Player/Blink.*power-cycle"),
])
def test_open_errors(dev: Celera, attr: str, value: str, message: str) -> None:
    setattr(dev, attr, value)
    camera = RealCamera(DRIVER)
    with pytest.raises(DriverError, match=message):
        camera.open()
    camera.close()
    assert dev.events == [("index", 0), ("close", False)]


def test_absent_serial_is_reported(
    dev: Celera, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delattr(Celera, "serial_number")
    camera = RealCamera(DRIVER)
    camera.open()
    assert camera.status()["serial_number"] == "not exposed"
    assert "serial could not be checked" in capsys.readouterr().out
    camera.close()


def test_restore_error_still_closes(dev: Celera, monkeypatch: pytest.MonkeyPatch) -> None:
    camera = RealCamera(DRIVER)
    camera.open()
    camera.capture()

    def broken(self: Trigger, value: bool) -> None:
        raise RuntimeError("module lost")

    monkeypatch.setattr(Trigger, "enabled", property(Trigger.enabled.fget, broken))
    with pytest.raises(DriverError, match="module lost"):
        camera.close()
    assert dev.events[-2:] == [("image_timeout", 700), ("close", False)]
