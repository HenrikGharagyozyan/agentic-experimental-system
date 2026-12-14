"""Meadowlark SLM driver on a fake Blink wrapper: call order, return codes, safe close."""

import ctypes
import hashlib
import io
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

from lab_executor.devices.base import DeviceFactories
from lab_executor.devices.fake import FakeBench
from lab_executor.devices.real import DriverError, RealSlm, SlmSdkFailure
from lab_executor.limits import load_registry
from lab_executor.session import SLM_FLAG, Session, SlmNeedsReboot

DRIVER = dict(load_registry().devices["lab_slm"].driver)
SHAPE = (1152, 1920)


class Fn:
    """One wrapper function: records its calls, returns a set value; restype assignable."""

    def __init__(self, blink: "FakeBlink", name: str, result: Any = 0) -> None:
        self.blink, self.name, self.result = blink, name, result
        self.restype: Any = ctypes.c_int
        self.raises: Optional[BaseException] = None

    def __call__(self, *args: Any) -> Any:
        self.blink.calls.append((self.name, args))
        if self.raises is not None:
            raise self.raises
        return self.result


class FakeBlink:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.boards, self.constructed = 1, 1
        self.written: Optional[bytes] = None
        blink = self

        class Create(Fn):
            def __call__(self, *args: Any) -> Any:
                super().__call__(*args)
                args[1]._obj.value = blink.boards
                args[2]._obj.value = blink.constructed

        class Write(Fn):
            def __call__(self, *args: Any) -> Any:
                blink.written = ctypes.string_at(args[1], args[2].value)
                return super().__call__(*args)

        self.Create_SDK = Create(self, "Create_SDK", None)
        self.Delete_SDK = Fn(self, "Delete_SDK", None)
        self.Get_last_error_message = Fn(self, "Get_last_error_message", b"board not found")
        self.Get_image_width = Fn(self, "Get_image_width", SHAPE[1])
        self.Get_image_height = Fn(self, "Get_image_height", SHAPE[0])
        self.Load_LUT_file = Fn(self, "Load_LUT_file", 0)
        self.Write_image = Write(self, "Write_image", 0)
        self.ImageWriteComplete = Fn(self, "ImageWriteComplete", 0)

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]


class Handle:
    closed = False

    def close(self) -> None:
        self.closed = True


def _value(arg: Any) -> Any:
    return arg.value if hasattr(arg, "value") else arg


def _slm(tmp_path: Path, blink: FakeBlink, handle: Handle, **changes: Any) -> RealSlm:
    lut = tmp_path / "slm5855_at532_PCIe.LUT"
    lut.write_bytes(b"LUT 0 0\n")
    driver = {
        **DRIVER,
        "lut_file": str(lut),
        "lut_sha256": hashlib.sha256(b"LUT 0 0\n").hexdigest(),
    }
    driver.update(changes)

    class Slm(RealSlm):
        loaded = False

        def _load_wrapper(self) -> tuple[Any, Any]:
            Slm.loaded = True
            return blink, handle

    slm = Slm(driver)
    slm.sleeps = []  # type: ignore[attr-defined]
    slm.sleep = slm.sleeps.append  # type: ignore[attr-defined]
    return slm


@pytest.fixture
def blink() -> FakeBlink:
    return FakeBlink()


def test_open_creates_the_sdk_checks_the_geometry_then_loads_the_lut(
    tmp_path: Path, blink: FakeBlink
) -> None:
    slm = _slm(tmp_path, blink, Handle())
    slm.open()
    assert blink.names() == [
        "Create_SDK",
        "Get_image_width",
        "Get_image_height",
        "Load_LUT_file",
    ]
    create = [_value(a) for a in blink.calls[0][1]]
    assert [create[0], *create[3:]] == [
        8,
        1,
        1,
        0,
        20,
        None,
    ]  # depth, nematic, RAM, GPU, frames, LUT
    assert _value(blink.calls[3][1][0]) == 1  # board 1
    assert _value(blink.calls[3][1][1]).endswith(b"slm5855_at532_PCIe.LUT")
    assert slm.shape() == SHAPE
    assert (
        blink.Create_SDK.restype is None and blink.Get_last_error_message.restype is ctypes.c_char_p
    )


def test_a_changed_lut_stops_before_the_sdk(tmp_path: Path, blink: FakeBlink) -> None:
    slm = _slm(tmp_path, blink, Handle(), lut_sha256="0" * 64)
    with pytest.raises(DriverError, match="never changed"):
        slm.open()
    assert blink.calls == [] and not type(slm).loaded  # type: ignore[attr-defined]
    slm.close()
    assert blink.calls == []


def test_create_sdk_refusing_is_an_sdk_failure_and_close_still_deletes(
    tmp_path: Path, blink: FakeBlink
) -> None:
    blink.constructed = 0
    handle = Handle()
    slm = _slm(tmp_path, blink, handle)
    with pytest.raises(SlmSdkFailure, match="Create_SDK failed: board not found"):
        slm.open()
    slm.close()
    assert blink.names()[-1] == "Delete_SDK" and handle.closed


def test_create_sdk_crashing_is_an_sdk_failure_without_delete(
    tmp_path: Path, blink: FakeBlink
) -> None:
    blink.Create_SDK.raises = OSError("exception: access violation reading 0x0000000000000014")
    handle = Handle()
    slm = _slm(tmp_path, blink, handle)
    with pytest.raises(SlmSdkFailure, match="access violation"):
        slm.open()
    slm.close()
    assert "Delete_SDK" not in blink.names() and handle.closed  # never call into a crashed SDK


def test_wrong_geometry_or_lut_status_fail_and_close_deletes(
    tmp_path: Path, blink: FakeBlink
) -> None:
    blink.Get_image_width.result = 1024
    slm = _slm(tmp_path, blink, Handle())
    with pytest.raises(DriverError, match="1024 x 1152 px"):
        slm.open()
    assert "Load_LUT_file" not in blink.names()
    slm.close()
    assert blink.names()[-1] == "Delete_SDK"

    blink2 = FakeBlink()
    blink2.Load_LUT_file.result = 1
    with pytest.raises(DriverError, match="Load_LUT_file.*returned 1"):
        _slm(tmp_path, blink2, Handle()).open()


def test_show_writes_waits_for_completion_then_settles(tmp_path: Path, blink: FakeBlink) -> None:
    slm = _slm(tmp_path, blink, Handle())
    slm.open()
    mask = (np.arange(SHAPE[0] * SHAPE[1]) % 256).astype(np.uint8).reshape(SHAPE)
    slm.show(mask)
    write = blink.calls[-2]
    assert write[0] == "Write_image"
    assert [_value(a) for a in (write[1][0], *write[1][2:])] == [1, 2211840, 0, 0, 0, 5000]
    assert blink.written == mask.tobytes()
    assert blink.calls[-1][0] == "ImageWriteComplete"
    assert [_value(a) for a in blink.calls[-1][1]] == [1, 5000]
    assert slm.sleeps == [0.06]  # type: ignore[attr-defined]


@pytest.mark.parametrize("failing", ["Write_image", "ImageWriteComplete"])
def test_a_nonzero_write_status_is_an_error_and_no_settle(
    tmp_path: Path, blink: FakeBlink, failing: str
) -> None:
    slm = _slm(tmp_path, blink, Handle())
    slm.open()
    getattr(blink, failing).result = -1
    with pytest.raises(DriverError, match=f"{failing} returned -1"):
        slm.show(np.zeros(SHAPE, dtype=np.uint8))
    assert slm.sleeps == []  # type: ignore[attr-defined]


def test_a_mask_of_the_wrong_shape_is_never_written(tmp_path: Path, blink: FakeBlink) -> None:
    slm = _slm(tmp_path, blink, Handle())
    slm.open()
    with pytest.raises(DriverError, match="must be uint8"):
        slm.show(np.zeros((3, 4), dtype=np.uint8))
    assert "Write_image" not in blink.names()


def test_an_sdk_failure_raises_the_reboot_flag_in_the_session(
    tmp_path: Path, blink: FakeBlink
) -> None:
    blink.constructed = 0
    bench = FakeBench()
    base = bench.factories()
    factories = DeviceFactories(
        slm=lambda: _slm(tmp_path, blink, Handle()),
        camera=base.camera,
        generator=base.generator,
        laser=base.laser,
    )
    session = Session(factories, tmp_path / "state", io.StringIO())
    with pytest.raises(SlmSdkFailure):
        session.get_slm()
    assert (tmp_path / "state" / SLM_FLAG).exists()
    session.close("error", emergency=True)
    with pytest.raises(SlmNeedsReboot):
        Session(factories, tmp_path / "state", io.StringIO()).get_slm()


def test_a_problem_before_the_sdk_raises_no_flag(tmp_path: Path, blink: FakeBlink) -> None:
    bench = FakeBench()
    base = bench.factories()
    factories = DeviceFactories(
        slm=lambda: _slm(tmp_path, blink, Handle(), lut_sha256="0" * 64),
        camera=base.camera,
        generator=base.generator,
        laser=base.laser,
    )
    session = Session(factories, tmp_path / "state", io.StringIO())
    with pytest.raises(DriverError, match="never changed"):
        session.get_slm()
    assert not (tmp_path / "state" / SLM_FLAG).exists()
