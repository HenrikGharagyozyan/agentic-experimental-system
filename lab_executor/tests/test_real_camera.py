"""Alkeria camera driver on a fake alkusb3: arming order, readback, retries, no other writes."""

import enum
import sys
import types
from collections.abc import Iterator
from typing import Any, Optional

import numpy as np
import pytest

from lab_executor.devices.real import DriverError, RealCamera
from lab_executor.limits import load_registry

DRIVER = dict(load_registry().devices["lab_camera"].driver)
ROI = (784, 1688)  # rows, columns ([audit] §2, December square TM)
# Every property the driver may write; ROI, shutter, frame rate and gain are not among them.
WRITABLE = {"source", "delay", "enabled", "acquire", "acquisition_burst_length"}


class TriggerSource(enum.IntEnum):  # [audit2] §1: external is 0, software is 1
    external = 0
    software = 1


class Logged:
    """Records every attribute write made after __init__ as (name, value) into ``log``."""

    log: list[tuple[str, Any]]
    ready = False

    def __setattr__(self, name: str, value: Any) -> None:
        if self.ready:
            self.log.append((name, value))
        object.__setattr__(self, name, value)

    def quietly(self, name: str, value: Any) -> None:
        """The camera itself changes a value: not a write by the driver."""
        object.__setattr__(self, name, value)


class FakeTrigger(Logged):
    def __init__(self, log: list[tuple[str, Any]]) -> None:
        self.log = log
        self.source = TriggerSource.external
        self.delay = 3000
        self.enabled = False
        self.ready = True


class Buffer:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def to_bytes(self) -> bytes:
        return self.data


class FakeCelera(Logged):
    """One camera. ``plan`` says what each software_trigger does: "ok", "miss" (no frame),
    "jump" (counter +2) or "short" (a buffer of the wrong size); default "ok"."""

    def __init__(self, log: list[tuple[str, Any]]) -> None:
        self.log = log
        self.serial_number = "A0805E3B"
        self.acquire = False
        self.num_of_acquired_frames: Any = 40
        self.acquisition_start_trigger = FakeTrigger(log)
        self.acquisition_burst_available = True
        self.acquisition_burst_length = 4
        self.image_start_x, self.image_start_y = 824, 784
        self.image_size_x, self.image_size_y = ROI[1], ROI[0]
        self.shutter = 3754
        self.frame_rate = 30.0
        self.plan: list[str] = []
        self.triggers = 0
        self.buffer: Optional[Buffer] = None
        self.ready = True

    def software_trigger(self) -> None:
        self.log.append(("software_trigger", None))
        self.quietly("triggers", self.triggers + 1)
        what = self.plan.pop(0) if self.plan else "ok"
        step = {"ok": 1, "short": 1, "jump": 2, "miss": 0}[what]
        self.quietly("num_of_acquired_frames", self.num_of_acquired_frames + step)
        size = ROI[0] * ROI[1] - (1 if what == "short" else 0)
        pixels = bytes((self.num_of_acquired_frames + i) % 256 for i in range(256))
        self.quietly("buffer", Buffer((pixels * (size // 256 + 1))[:size]))

    def get_raw_data_ptr(self, sync: bool = True) -> Optional[Buffer]:
        assert sync is False  # the driver never blocks inside the SDK
        return self.buffer


class Clock:
    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(round(seconds, 6))
        self.now += seconds


@pytest.fixture
def log() -> list[tuple[str, Any]]:
    return []


@pytest.fixture
def celera(log: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeCelera]:
    camera = FakeCelera(log)
    module = types.ModuleType("alkusb3")
    module.celera_camera = lambda: camera  # type: ignore[attr-defined]
    module.trigger_source = TriggerSource  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "alkusb3", module)
    yield camera


def _camera() -> tuple[RealCamera, Clock]:
    camera, clock = RealCamera(DRIVER), Clock()
    camera.sleep, camera.clock = clock.sleep, clock
    return camera, clock


def _writes(log: list[tuple[str, Any]]) -> list[tuple[str, Any]]:
    return [entry for entry in log if entry[0] != "software_trigger"]


def test_open_and_status_write_nothing(celera: FakeCelera, log: list[tuple[str, Any]]) -> None:
    camera, _ = _camera()
    camera.open()
    status = camera.status()
    assert log == []
    assert status["serial_number"] == "A0805E3B" and status["acquire"] is False
    assert (status["roi_x"], status["roi_y"], status["roi_width"], status["roi_height"]) == (
        824,
        784,
        1688,
        784,
    )
    assert (status["trigger_source"], status["trigger_enabled"]) == ("external", False)
    assert (status["shutter_ticks"], status["frame_rate_fps"], status["frames"]) == (3754, 30.0, 40)
    assert status["burst_length"] == 4


def test_wrong_serial_number_fails_before_anything_is_written(
    celera: FakeCelera, log: list[tuple[str, Any]]
) -> None:
    object.__setattr__(celera, "serial_number", "B1234567")
    with pytest.raises(DriverError, match="'B1234567'.*'A0805E3B'"):
        RealCamera(DRIVER).open()
    assert log == []


def test_missing_alkusb3_names_the_anaconda_console(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "alkusb3", None)
    with pytest.raises(DriverError, match="Anaconda console with myenv"):
        RealCamera(DRIVER).open()


def test_first_capture_arms_like_start_software_camera(
    celera: FakeCelera, log: list[tuple[str, Any]]
) -> None:
    camera, _ = _camera()
    camera.open()
    frame = camera.capture()
    assert _writes(log) == [
        ("source", TriggerSource.software),
        ("acquisition_burst_length", 1),
        ("delay", 0),
        ("enabled", True),
        ("acquire", True),
    ]
    assert frame.image.shape == ROI and frame.image.dtype == np.uint8
    assert frame.counter == 41 and frame.image[0, 0] == 41
    camera.capture()  # armed once per session
    assert len(_writes(log)) == 5 and celera.triggers == 2


def test_no_burst_means_no_burst_length(celera: FakeCelera, log: list[tuple[str, Any]]) -> None:
    object.__setattr__(celera, "acquisition_burst_available", False)
    camera, _ = _camera()
    camera.open()
    camera.capture()
    assert "acquisition_burst_length" not in [name for name, _ in log]
    assert "burst_length" not in camera.status()


def test_camera_already_acquiring_is_refused(
    celera: FakeCelera, log: list[tuple[str, Any]]
) -> None:
    object.__setattr__(celera, "acquire", True)
    camera, _ = _camera()
    camera.open()
    with pytest.raises(DriverError, match="already acquiring"):
        camera.capture()
    camera.close()  # we did not arm it: acquisition stays as the other program left it
    assert log == []


def test_trigger_source_readback_mismatch_stops_before_acquire(
    celera: FakeCelera, log: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def stuck(self: FakeTrigger, name: str, value: Any) -> None:
        self.log.append((name, value))  # the write is accepted, nothing changes

    monkeypatch.setattr(FakeTrigger, "__setattr__", stuck)
    camera, _ = _camera()
    camera.open()
    with pytest.raises(DriverError, match="trigger source reads"):
        camera.capture()
    assert ("acquire", True) not in log


def test_a_missed_frame_rearms_and_retries(celera: FakeCelera, log: list[tuple[str, Any]]) -> None:
    celera.plan.extend(["miss"])
    camera, clock = _camera()
    camera.open()
    frame = camera.capture()
    assert frame.counter == 41 and celera.triggers == 2
    assert _writes(log)[-2:] == [("acquire", False), ("acquire", True)]
    assert clock.sleeps.count(0.12) == 2  # OFF, 120 ms, ON, 120 ms
    assert sum(s for s in clock.sleeps if s == 0.001) == pytest.approx(1.2, abs=0.002)


@pytest.mark.parametrize(("problem", "counter"), [("jump", 43), ("short", 42)])
def test_a_counter_jump_or_a_wrong_size_is_rejected(
    celera: FakeCelera, log: list[tuple[str, Any]], problem: str, counter: int
) -> None:
    celera.plan.extend([problem])
    camera, _ = _camera()
    camera.open()
    frame = camera.capture()
    assert celera.triggers == 2 and frame.counter == counter
    assert ("acquire", False) in log


def test_three_failed_attempts_are_an_error(celera: FakeCelera, log: list[tuple[str, Any]]) -> None:
    celera.plan.extend(["miss", "jump", "short"])
    camera, _ = _camera()
    camera.open()
    with pytest.raises(DriverError, match="no frame after 3 attempts") as caught:
        camera.capture()
    assert "jumped" in str(caught.value) and "bytes" in str(caught.value)
    assert celera.triggers == 3
    camera.close()
    assert log[-1] == ("acquire", False)


def test_triggers_are_spaced_by_the_frame_period(celera: FakeCelera) -> None:
    camera, clock = _camera()
    camera.open()
    camera.capture()
    clock.sleeps.clear()
    camera.capture()
    # max(38 ms, 1/30 s + 5 ms) = 38.33 ms after the previous trigger, no time has passed
    assert clock.sleeps[0] == pytest.approx(1 / 30 + 0.005, abs=1e-6)


def test_close_switches_acquisition_off_only_if_we_armed_it(
    celera: FakeCelera, log: list[tuple[str, Any]]
) -> None:
    camera, _ = _camera()
    camera.close()  # nothing opened: safe
    camera.open()
    camera.close()
    assert log == []
    camera, _ = _camera()
    camera.open()
    camera.capture()
    camera.close()
    camera.close()
    assert log[-1] == ("acquire", False) and log.count(("acquire", False)) == 1


def test_roi_shutter_and_frame_rate_are_never_written(
    celera: FakeCelera, log: list[tuple[str, Any]]
) -> None:
    celera.plan.extend(["miss", "jump"])
    camera, _ = _camera()
    camera.open()
    camera.status()
    camera.capture()
    camera.capture()
    camera.close()
    assert {name for name, _ in _writes(log)} <= WRITABLE


def test_a_property_that_is_not_an_integer_is_an_error(celera: FakeCelera) -> None:
    object.__setattr__(celera, "num_of_acquired_frames", lambda: 40)
    camera, _ = _camera()
    camera.open()
    with pytest.raises(DriverError, match="num_of_acquired_frames: expected an integer"):
        camera.status()
