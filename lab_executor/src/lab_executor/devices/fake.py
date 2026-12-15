"""In-memory devices for tests and rehearsals: every call goes to a shared journal.

``FakeBench`` holds the journal and the failures to inject: ``fail={"slm.close": err}``
raises ``err`` when that method is called (any BaseException, KeyboardInterrupt too).
``slm_open_delay_s`` makes ``open`` of the SLM sleep, to rehearse a hanging Create_SDK.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from lab_executor.devices.base import DeviceFactories, Frame, Status


@dataclass
class FakeBench:
    journal: list[str] = field(default_factory=list)
    fail: dict[str, BaseException] = field(default_factory=dict)
    slm_shape: tuple[int, int] = (3, 4)  # the example plan's masks
    camera_shape: tuple[int, int] = (784, 1688)  # the lab's TM ROI
    slm_open_delay_s: float = 0.0
    # state the tests can inspect
    ch1_on: bool = False
    ch2_on: bool = True  # CH2 starts ON: the shutdown must switch it off
    amplitude_vpp: float = 0.0
    frequency_hz: float = 0.0
    mask: Optional["np.ndarray"] = None  # type: ignore[type-arg]
    frames: int = 0

    def call(self, name: str) -> None:
        self.journal.append(name)
        error = self.fail.get(name)
        if error is not None:
            raise error

    def calls(self, prefix: str) -> list[str]:
        return [c for c in self.journal if c.startswith(prefix)]

    def factories(self) -> DeviceFactories:
        return DeviceFactories(
            slm=lambda: FakeSlm(self),
            camera=lambda: FakeCamera(self),
            generator=lambda: FakeGenerator(self),
            laser=lambda: FakeLaser(self),
        )


class FakeSlm:
    def __init__(self, bench: FakeBench) -> None:
        self.bench = bench

    def open(self) -> None:
        self.bench.call("slm.open")
        if self.bench.slm_open_delay_s:
            time.sleep(self.bench.slm_open_delay_s)

    def shape(self) -> tuple[int, int]:
        return self.bench.slm_shape

    def show(self, mask: "np.ndarray") -> None:  # type: ignore[type-arg]
        self.bench.call("slm.show")
        self.bench.mask = mask.copy()

    def close(self) -> None:
        self.bench.call("slm.close")


class FakeCamera:
    def __init__(self, bench: FakeBench) -> None:
        self.bench = bench

    def set_trace_dir(self, directory: Path) -> None:
        """The simulated camera makes no SDK calls."""

    def open(self) -> None:
        self.bench.call("camera.open")

    def status(self) -> Status:
        self.bench.call("camera.status")
        return {"serial_number": "FAKE", "frames": self.bench.frames}

    def capture(self, *, after_mask: bool = False) -> Frame:
        self.bench.call("camera.capture")
        self.bench.frames += 1
        rows, cols = self.bench.camera_shape
        level = 0 if self.bench.mask is None else int(self.bench.mask.sum()) % 50
        y, x = np.mgrid[0:rows, 0:cols]
        image = ((x + y) % 100 + level + self.bench.frames).astype(np.uint8)
        return Frame(image=image, counter=self.bench.frames, t_mono=time.monotonic())

    def close(self) -> None:
        self.bench.call("camera.close")


class FakeGenerator:
    def __init__(self, bench: FakeBench) -> None:
        self.bench = bench

    def open(self) -> None:
        self.bench.call("generator.open")

    def status(self) -> Status:
        self.bench.call("generator.status")
        b = self.bench
        return {
            "ch1_on": b.ch1_on,
            "ch2_on": b.ch2_on,
            "amplitude_vpp": b.amplitude_vpp,
            "frequency_hz": b.frequency_hz,
        }

    def set_output(self, enabled: bool) -> None:
        self.bench.call(f"generator.set_output({enabled})")
        self.bench.ch1_on = enabled

    def set_voltage(self, amplitude_vpp: float, frequency_hz: float) -> None:
        self.bench.call(f"generator.set_voltage({amplitude_vpp}, {frequency_hz})")
        b = self.bench
        b.amplitude_vpp, b.frequency_hz, b.ch1_on = amplitude_vpp, frequency_hz, True

    def outputs_off(self) -> Status:
        self.bench.call("generator.outputs_off")
        self.bench.ch1_on = self.bench.ch2_on = False
        return {"ch1_on": False, "ch2_on": False}

    def close(self) -> None:
        self.bench.call("generator.close")


class FakeLaser:
    def __init__(self, bench: FakeBench) -> None:
        self.bench = bench

    def open(self) -> None:
        self.bench.call("laser.open")

    def status(self) -> Status:
        self.bench.call("laser.status")
        return {"shutter_open": True, "emission_on": True, "power_w": 1.25}

    def close(self) -> None:
        self.bench.call("laser.close")
