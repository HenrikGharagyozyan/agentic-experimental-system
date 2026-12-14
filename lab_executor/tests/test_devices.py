"""Device interfaces: fakes record every call; real drivers are stubs with real checks."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

from lab_executor.devices.base import Camera, Generator, Laser, Slm
from lab_executor.devices.fake import FakeBench
from lab_executor.devices.real import (
    DOC,
    DriverError,
    RealSlm,
    check_idn,
    check_lut_file,
    real_factories,
)
from lab_executor.limits import load_registry


def test_fakes_follow_the_protocols_and_record_calls() -> None:
    bench = FakeBench()
    factories = bench.factories()
    slm: Slm = factories.slm()
    camera: Camera = factories.camera()
    generator: Generator = factories.generator()
    laser: Laser = factories.laser()
    slm.open()
    slm.show(np.zeros(bench.slm_shape, dtype=np.uint8))
    generator.set_voltage(3.0, 7000.0)
    frame = camera.capture()
    assert frame.image.shape == bench.camera_shape and frame.image.dtype == np.uint8
    assert frame.counter == 1
    assert laser.status()["power_w"] == 1.25
    assert generator.outputs_off() == {"ch1_on": False, "ch2_on": False}
    assert bench.journal == [
        "slm.open",
        "slm.show",
        "generator.set_voltage(3.0, 7000.0)",
        "camera.capture",
        "laser.status",
        "generator.outputs_off",
    ]


def test_fake_failures_are_injected() -> None:
    bench = FakeBench(fail={"slm.close": RuntimeError("Delete_SDK returned 1")})
    slm = bench.factories().slm()
    with pytest.raises(RuntimeError, match="Delete_SDK"):
        slm.close()
    assert bench.calls("slm.") == ["slm.close"]


def test_real_drivers_are_stubs_pointing_to_the_interface_doc() -> None:
    factories = real_factories(load_registry())  # creating a driver opens nothing
    for make in (factories.camera, factories.generator):
        with pytest.raises(NotImplementedError, match=DOC):
            make().open()
    factories.laser()  # a real driver now: creating it imports nothing
    assert not {"pyvisa", "serial", "alkusb3"} & set(sys.modules)


def _lut(tmp_path: Path, content: bytes = b"LUT 0 0\n") -> tuple[Path, str]:
    path = tmp_path / "slm5855_at532_PCIe.LUT"
    path.write_bytes(content)
    return path, hashlib.sha256(content).hexdigest()


def test_slm_checks_its_lut_before_anything_else(tmp_path: Path) -> None:
    path, digest = _lut(tmp_path)
    assert check_lut_file(str(path), digest.upper()) == path
    with pytest.raises(NotImplementedError, match="Create_SDK"):  # check passed, then stub
        RealSlm({"lut_file": str(path), "lut_sha256": digest}).open()
    with pytest.raises(DriverError, match="never changed"):
        RealSlm({"lut_file": str(path), "lut_sha256": "0" * 64}).open()
    with pytest.raises(DriverError, match="cannot be read"):
        check_lut_file(str(tmp_path / "missing.LUT"), digest)


def test_idn_must_name_the_registry_instrument() -> None:
    idn = "Rigol Technologies,DG812,DG8A265103083,00.02.06.00.01\n"
    check_idn(idn, "DG812", "DG8A265103083")
    with pytest.raises(DriverError, match="wrong instrument"):
        check_idn(idn.replace("DG8A265103083", "DG8A261900744"), "DG812", "DG8A265103083")
    with pytest.raises(DriverError, match="unexpected"):
        check_idn("garbage", "DG812", "DG8A265103083")
