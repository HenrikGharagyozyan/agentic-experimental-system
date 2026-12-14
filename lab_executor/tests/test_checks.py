"""check WHAT: each bench check is a valid plan and runs like any plan."""

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from lab_executor import cli
from lab_executor.checks import CHECKS, MASK_FILE, write_check_plan
from lab_executor.devices.base import DeviceFactories
from lab_executor.devices.fake import FakeBench
from lab_executor.limits import check_plan, load_registry
from lab_executor.plan import load_plan
from lab_executor.summary import needs_confirmation

REGISTRY = load_registry()


@pytest.fixture
def bench(monkeypatch: pytest.MonkeyPatch) -> FakeBench:
    bench = FakeBench(slm_shape=(1152, 1920))  # the registry's SLM

    def factories(devices: str, registry: Any) -> DeviceFactories:
        return bench.factories()

    monkeypatch.setattr(cli, "make_factories", factories)
    return bench


def _check(tmp_path: Path, what: str, answers: str = "yes\n", *extra: str) -> tuple[int, str, Path]:
    out = io.StringIO()
    sleeps: list[float] = []
    argv = ["check", what, "--devices", "fake", "--state-dir", str(tmp_path / "state"), *extra]
    code = cli.main(argv, stdin=io.StringIO(answers), out=out, sleep=sleeps.append)
    folders = sorted((tmp_path / "state" / "checks").iterdir())
    out.write(f"\nsleeps={sleeps}")
    return code, out.getvalue(), folders[-1]


@pytest.mark.parametrize("what", CHECKS)
def test_every_check_is_a_valid_plan(tmp_path: Path, what: str) -> None:
    plan = load_plan(write_check_plan(what, REGISTRY, tmp_path))
    assert check_plan(REGISTRY, plan) == []
    assert plan.detectors is None and plan.batch_id == what
    read_only = what in ("generator", "laser", "camera")
    assert needs_confirmation(REGISTRY, plan) is not read_only


@pytest.mark.parametrize("what", ["generator", "laser", "camera"])
def test_a_status_check_reads_one_device_without_a_question(
    tmp_path: Path, bench: FakeBench, what: str
) -> None:
    code, text, folder = _check(tmp_path, what, answers="")
    assert code == cli.EXIT_OK
    assert [c for c in bench.journal if not c.endswith(".close")] == [
        f"{what}.open",
        f"{what}.status",
    ]
    assert "Введите" not in text and f"lab_{what}.read_status:" in text
    assert json.loads((folder / "result.json").read_text("utf-8"))["status"] == "SUCCESS"


def test_frame_asks_and_keeps_the_whole_frame(tmp_path: Path, bench: FakeBench) -> None:
    code, text, folder = _check(tmp_path, "frame")
    assert code == cli.EXIT_OK and "Введите" in text
    assert np.load(folder / "frames" / "full_000000.npy").shape == bench.camera_shape


def test_slm_opens_and_closes_without_a_mask(tmp_path: Path, bench: FakeBench) -> None:
    code, _, _ = _check(tmp_path, "slm")
    assert code == cli.EXIT_OK
    assert bench.journal == ["slm.open", "slm.close"]


def test_mask_shows_a_uniform_zero_mask_of_the_slm_size_then_captures(
    tmp_path: Path, bench: FakeBench
) -> None:
    code, _, folder = _check(tmp_path, "mask")
    assert code == cli.EXIT_OK
    mask = np.load(folder / MASK_FILE)
    assert mask.shape == (1152, 1920) and mask.dtype == np.uint8 and not mask.any()
    assert [c for c in bench.journal if c in ("slm.show", "camera.capture")] == [
        "slm.show",
        "camera.capture",
    ]
    assert bench.mask is not None and not bench.mask.any()


def test_floor_exercises_the_lowering_through_0_01_vpp(tmp_path: Path, bench: FakeBench) -> None:
    code, text, _ = _check(tmp_path, "floor")
    assert code == cli.EXIT_OK
    assert bench.calls("generator.set") == [
        "generator.set_voltage(0.2, 7000.0)",  # from OFF
        "generator.set_output(False)",  # down: OFF 60 s
        "generator.set_voltage(0.01, 7000.0)",  # the floor, 30 s
        "generator.set_voltage(0.1, 7000.0)",
        "generator.set_output(False)",  # output_off at the end
    ]
    assert "sleeps=[60.0, 30.0]" in text
    assert not bench.ch1_on


def test_dry_run_touches_nothing(tmp_path: Path, bench: FakeBench) -> None:
    code, text, folder = _check(tmp_path, "mask", "", "--dry-run")
    assert code == cli.EXIT_OK and "DRY RUN" in text
    assert bench.journal == []
    assert json.loads((folder / "result.json").read_text("utf-8"))["status"] == "DRY_RUN"


def test_each_check_gets_its_own_folder(tmp_path: Path) -> None:
    first = write_check_plan("laser", REGISTRY, tmp_path)
    second = write_check_plan("laser", REGISTRY, tmp_path)
    assert first != second and first.parent == second.parent == tmp_path / "checks"


def test_an_unknown_check_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown check"):
        write_check_plan("shutter", REGISTRY, tmp_path)
