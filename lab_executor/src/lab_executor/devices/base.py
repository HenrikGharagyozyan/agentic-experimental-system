"""What the executor needs from each device. Real drivers and fakes implement these.

Rules every implementation keeps:
- ``open`` checks identity (serial number, *IDN?) before anything else and fails on a
  mismatch; ``close`` is safe to call after a failed or partial ``open``;
- the SLM loads its one LUT file inside ``open`` and offers no way to change it;
- reading state never changes a setting;
- an unexpected reply is an error, never a guess.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Union

Status = dict[str, Union[bool, int, float, str]]


class SdkFailure(RuntimeError):
    """A vendor SDK failed inside its own call (Create_SDK crashed or refused). For the SLM
    the lab's rule applies: recovered only by rebooting the PC, so the session raises the
    slm_needs_reboot flag. Problems found before the SDK is entered are not this."""


@dataclass(frozen=True)
class Frame:
    image: "Any"  # numpy uint8 array (rows, columns): the camera's current ROI
    counter: int  # the camera's frame counter after this frame
    t_mono: float  # host monotonic time when the frame was accepted


class Slm(Protocol):
    def open(self) -> None:
        """Create the SDK session, check the geometry, load the registry's LUT file."""

    def shape(self) -> tuple[int, int]:
        """(rows, columns) the SDK reports; every mask must have exactly this shape."""

    def show(self, mask: "Any") -> None:
        """Write one uint8 mask, wait for the write to complete and the settle time."""

    def close(self) -> None:
        """End the SDK session (Delete_SDK)."""


class Camera(Protocol):
    def set_trace_dir(self, directory: Path) -> None:
        """Route SDK diagnostics to the current plan folder."""

    def open(self) -> None: ...

    def status(self) -> Status: ...

    def capture(self, *, after_mask: bool = False) -> Frame:
        """Read a fresh frame, discarding one first after a settled mask write."""

    def close(self) -> None:
        """Restore the opening state and release the camera."""


class Generator(Protocol):
    """Driver primitives. Plans never call them directly: the voltage changes only through
    voltage.go_to_voltage (the lab's rule), the output goes off through output_off."""

    def open(self) -> None: ...

    def status(self) -> Status:
        """Readback; changes nothing. Always has ch1_on, ch2_on (bool), amplitude_vpp and
        frequency_hz (CH1, float): the voltage rule chooses its branch from them."""

    def set_output(self, enabled: bool) -> None:
        """Switch CH1 on or off and read it back."""

    def set_voltage(self, amplitude_vpp: float, frequency_hz: float) -> None:
        """Set the CH1 sine profile, amplitude and frequency, switch CH1 on, read back."""

    def outputs_off(self) -> Status:
        """Switch CH1 and CH2 off and read both back; raise unless both read OFF."""

    def close(self) -> None: ...


class Laser(Protocol):
    def open(self) -> None: ...

    def status(self) -> Status:
        """?S, ?L, ?P: shutter, emission, controller power (W). Changes nothing."""

    def close(self) -> None: ...


@dataclass(frozen=True)
class DeviceFactories:
    """How to create each device. Nothing is created (or opened) until a plan needs it."""

    slm: Callable[[], Slm]
    camera: Callable[[], Camera]
    generator: Callable[[], Generator]
    laser: Callable[[], Laser]
