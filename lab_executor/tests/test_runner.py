"""execute_plan: checks before devices, confirmation, steps in order, emergency shutdown."""

import copy
import dataclasses
import io
import json
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pytest

from conftest import PlanFactory, example_steps
from lab_executor.devices.fake import FakeBench
from lab_executor.limits import load_registry
from lab_executor.record import MAX_FULL_FRAMES
from lab_executor.result import (
    DECLINED,
    DRY_RUN,
    FAILED,
    PARTIAL,
    REJECTED,
    SUCCESS,
)
from lab_executor.runner import HANDLERS, execute_plan
from lab_executor.session import SLM_FLAG, Session


def _answer(text: Optional[str]) -> Callable[[str], str]:
    def read(prompt: str) -> str:
        if text is None:
            raise EOFError
        return text

    return read


def _never(prompt: str) -> str:
    raise AssertionError("the operator must not be asked")


class Run:
    def __init__(self, tmp_path: Path, bench: Optional[FakeBench] = None) -> None:
        self.bench = bench or FakeBench()
        self.out = io.StringIO()
        self.session = Session(self.bench.factories(), tmp_path / "state", self.out)
        self.sleeps: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)

    def __call__(
        self,
        plan_dir: Path,
        read: Callable[[str], str] = _answer("yes"),
        devices: str = "fake",
        **kwargs: Any,
    ) -> dict[str, Any]:
        execute_plan(
            self.session,
            kwargs.pop("registry", None) or load_registry(),
            plan_dir,
            devices=devices,
            read=read,
            out=self.out,
            sleep=kwargs.pop("sleep", self.sleep),
            **kwargs,
        )
        data: dict[str, Any] = json.loads((plan_dir / "result.json").read_text("utf-8"))
        return data


def _statuses(result: dict[str, Any]) -> list[str]:
    return [s["status"] for s in result["steps"]]


def _steps(*indices: int) -> list[dict[str, Any]]:
    steps = [copy.deepcopy(example_steps()[i]) for i in indices]
    for position, step in enumerate(steps):
        step["index"] = position
    return steps


# --- the normal path ---------------------------------------------------------------------


def test_example_plan_runs_in_order_and_records_data(
    tmp_path: Path, plan_dir: PlanFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("lab_executor.runner.monotonic", lambda: 100.0)
    run, folder = Run(tmp_path), plan_dir()
    result = run(folder)
    assert result["status"] == SUCCESS
    assert _statuses(result) == ["done"] * 5
    assert result["operator"]["asked"] and result["operator"]["answer"] == "yes"
    # devices opened up front, then the steps; no shutdown inside a long-lived session
    assert run.bench.journal == [
        "generator.open",
        "camera.open",
        "laser.open",
        "slm.open",
        "generator.set_output(False)",
        "generator.status",  # the voltage rule reads the generator back first
        "generator.set_voltage(3.0, 7000.0)",
        "slm.show",
        "camera.capture",
        "laser.status",
    ]
    assert run.sleeps == [120.0, 120.0, 0.100]
    assert result["shutdown"] is None and not run.session.closed
    assert result["data"] == {
        "windows": "windows.npy",
        "captures": "captures.jsonl",
        "full_frame": "frames/full_000003.npy",
    }
    assert np.load(folder / "windows.npy").shape == (1, 16)
    voltage = result["steps"][1]["measurements"]
    assert voltage == [
        {"name": "branch_from_off", "value": 1.0, "unit": None},
        {"name": "output_on_before", "value": 0.0, "unit": None},
        {"name": "amplitude_before", "value": 0.0, "unit": "Vpp"},
        {"name": "frequency_before", "value": 0.0, "unit": "Hz"},
        {"name": "amplitude", "value": 3.0, "unit": "Vpp"},
        {"name": "frequency", "value": 7000.0, "unit": "Hz"},
    ]
    laser = {m["name"]: m["value"] for m in result["steps"][4]["measurements"]}
    assert laser == {"shutter_open": 1.0, "emission_on": 1.0, "power_w": 1.25}
    phases = [json.loads(x)["phase"] for x in (folder / "commands.jsonl").read_text().splitlines()]
    assert phases == ["start", "end"] * 5


def test_close_after_shuts_the_session_down(tmp_path: Path, plan_dir: PlanFactory) -> None:
    run = Run(tmp_path)
    result = run(plan_dir(), close_after=True)
    assert result["status"] == SUCCESS
    assert result["shutdown"]["reason"] == "end of run"
    assert run.bench.calls("slm.")[-1] == "slm.close" and "camera.close" in run.bench.journal
    assert run.bench.ch1_on and "generator.outputs_off" not in run.bench.journal  # question 34


def test_post_mask_wait_uses_camera_registry(
    tmp_path: Path, plan_dir: PlanFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("lab_executor.runner.monotonic", lambda: 100.0)
    registry = load_registry()
    registry.devices["lab_camera"].driver["post_mask_settle_ms"] = 275
    run = Run(tmp_path)
    result = run(plan_dir(steps=_steps(2, 3)), registry=registry)
    assert result["status"] == SUCCESS and run.sleeps == [0.275]


def test_a_read_only_plan_leaves_the_generator_outputs(
    tmp_path: Path, plan_dir: PlanFactory
) -> None:
    status = {**_steps(4)[0], "device_id": "lab_generator"}
    run = Run(tmp_path, FakeBench(ch1_on=True))
    result = run(plan_dir(steps=[status]), read=_never, close_after=True)
    assert result["status"] == SUCCESS
    assert run.bench.ch1_on and "generator.outputs_off" not in run.bench.journal
    assert result["shutdown"]["actions"]["generator_outputs_off"].startswith("not touched")


def test_a_long_lived_session_opens_each_device_once(tmp_path: Path, plan_dir: PlanFactory) -> None:
    run = Run(tmp_path)
    run(plan_dir())
    run(plan_dir())
    assert run.bench.calls("slm.open") == ["slm.open"]
    assert run.bench.calls("generator.open") == ["generator.open"]


def test_read_only_plans_run_without_asking(tmp_path: Path, plan_dir: PlanFactory) -> None:
    run = Run(tmp_path)
    result = run(plan_dir(steps=_steps(4)), read=_never)
    assert result["status"] == SUCCESS
    assert not result["operator"]["asked"]
    assert run.bench.journal == ["laser.open", "laser.status"]


# --- nothing touches a device --------------------------------------------------------------


def test_dry_run_lists_and_touches_nothing(tmp_path: Path, plan_dir: PlanFactory) -> None:
    run = Run(tmp_path)
    result = run(plan_dir(), read=_never, dry_run=True)
    assert result["status"] == DRY_RUN
    assert _statuses(result) == ["dry_run"] * 5
    assert run.bench.journal == []
    assert "DRY RUN" in run.out.getvalue()


@pytest.mark.parametrize("answer", ["no", "y", "", None])
def test_anything_but_yes_declines(
    tmp_path: Path, plan_dir: PlanFactory, answer: Optional[str]
) -> None:
    run = Run(tmp_path)
    result = run(plan_dir(), read=_answer(answer))
    assert result["status"] == DECLINED
    assert _statuses(result) == ["skipped"] * 5
    assert run.bench.journal == []


def test_ctrl_c_at_the_question_declines_and_stops(tmp_path: Path, plan_dir: PlanFactory) -> None:
    def interrupt(prompt: str) -> str:
        raise KeyboardInterrupt

    run, folder = Run(tmp_path), plan_dir()
    with pytest.raises(KeyboardInterrupt):
        run(folder, read=interrupt)
    result = json.loads((folder / "result.json").read_text("utf-8"))
    assert result["status"] == DECLINED
    assert run.bench.journal == []


def test_an_unreadable_plan_is_rejected_with_a_result(
    tmp_path: Path, plan_dir: PlanFactory
) -> None:
    run, folder = Run(tmp_path), plan_dir(format="something.else")
    result = run(folder, read=_never)
    assert result["status"] == REJECTED
    assert result["batch_id"] == folder.name and result["errors"]
    assert run.bench.journal == []


def test_one_bad_step_rejects_the_whole_plan(tmp_path: Path, plan_dir: PlanFactory) -> None:
    steps = example_steps()
    steps[1]["parameters"]["amplitude"]["value"] = 12.5  # above 12 Vpp
    run = Run(tmp_path)
    result = run(plan_dir(steps=steps), read=_never)
    assert result["status"] == REJECTED
    assert any("amplitude" in e for e in result["errors"])
    assert "приборы не тронуты" in run.out.getvalue()
    assert run.bench.journal == []


def test_real_devices_wait_for_a_verified_registry(tmp_path: Path, plan_dir: PlanFactory) -> None:
    run = Run(tmp_path)
    draft = dataclasses.replace(load_registry(), verified_by=None)
    result = run(plan_dir(), read=_never, devices="real", registry=draft)
    assert result["status"] == REJECTED
    assert any("verified_by" in e for e in result["errors"])
    assert run.bench.journal == []


def test_captures_without_detector_windows_keep_full_frames(
    tmp_path: Path, plan_dir: PlanFactory
) -> None:
    run, folder = Run(tmp_path), plan_dir(detectors=None, steps=_steps(2, 3))
    result = run(folder)
    assert result["status"] == SUCCESS
    assert result["data"]["windows"] is None
    assert result["data"]["full_frame"] == "frames/full_000001.npy"
    assert (folder / "frames" / "full_000001.npy").is_file()


def test_too_many_frames_without_detector_windows(tmp_path: Path, plan_dir: PlanFactory) -> None:
    steps = _steps(*([3] * (MAX_FULL_FRAMES + 1)))
    run = Run(tmp_path)
    result = run(plan_dir(detectors=None, steps=steps), read=_never)
    assert result["status"] == REJECTED
    assert any("without detector windows" in e for e in result["errors"])
    assert run.bench.journal == []


def test_a_draft_registry_allows_read_only_plans_on_real_devices(
    tmp_path: Path, plan_dir: PlanFactory
) -> None:
    run = Run(tmp_path)  # devices="real" with the fake bench behind it
    draft = dataclasses.replace(load_registry(), verified_by=None)
    result = run(plan_dir(steps=_steps(4), detectors=None), read=_never, devices="real",
                 registry=draft)
    assert result["status"] == SUCCESS
    assert run.bench.journal == ["laser.open", "laser.status"]


def test_status_fields_go_to_the_console_and_the_command_log(
    tmp_path: Path, plan_dir: PlanFactory
) -> None:
    run, folder = Run(tmp_path), plan_dir(steps=_steps(4), detectors=None)
    run(folder, read=_never)
    assert "lab_laser.read_status: shutter_open=True" in run.out.getvalue()
    lines = [json.loads(x) for x in (folder / "commands.jsonl").read_text().splitlines()]
    assert lines[-1]["status"] == {"shutter_open": True, "emission_on": True, "power_w": 1.25}
    assert "status" not in lines[0]  # start lines carry none


def test_bad_detector_array_is_rejected(tmp_path: Path, plan_dir: PlanFactory) -> None:
    folder = plan_dir()
    np.save(folder / "detectors.npy", np.zeros((16, 3)))
    run = Run(tmp_path)
    result = run(folder, read=_never)
    assert result["status"] == REJECTED
    assert any(e.startswith("detectors:") for e in result["errors"])


def test_the_slm_flag_blocks_mask_plans(tmp_path: Path, plan_dir: PlanFactory) -> None:
    run = Run(tmp_path)
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / SLM_FLAG).write_text('{"reason": "Create_SDK hung"}\n')
    result = run(plan_dir(), read=_never)
    assert result["status"] == REJECTED
    assert any("reboot" in e for e in result["errors"])
    assert run.bench.journal == []
    # the generator and the laser stay usable without the SLM
    assert run(plan_dir(steps=_steps(1, 4)))["status"] == SUCCESS


def test_masks_must_be_2d_uint8(tmp_path: Path, plan_dir: PlanFactory) -> None:
    folder = plan_dir()
    np.save(folder / "masks" / "0002.npy", np.zeros((3, 4), dtype=np.float64))
    run = Run(tmp_path)
    result = run(folder, read=_never)
    assert result["status"] == REJECTED
    assert any("2-D uint8" in e for e in result["errors"])


def test_every_registry_operation_has_a_handler() -> None:
    registry = load_registry()
    operations = {(d, o) for d, spec in registry.devices.items() for o in spec.operations}
    assert operations == set(HANDLERS)


# --- failures after "yes" --------------------------------------------------------------------


def test_mask_shape_is_checked_before_the_first_step(tmp_path: Path, plan_dir: PlanFactory) -> None:
    run = Run(tmp_path, FakeBench(slm_shape=(1152, 1920)))
    result = run(plan_dir())
    assert result["status"] == FAILED
    assert _statuses(result) == ["skipped"] * 5
    assert any("the SLM reports (1152, 1920)" in e for e in result["errors"])
    assert run.bench.calls("generator.set") == []
    assert result["shutdown"]["actions"]["generator_outputs_off"].startswith("done")


def test_a_failing_step_stops_the_plan_and_shuts_down(
    tmp_path: Path, plan_dir: PlanFactory
) -> None:
    run = Run(tmp_path, FakeBench(fail={"camera.capture": RuntimeError("frame timeout")}))
    folder = plan_dir()
    result = run(folder)
    assert result["status"] == PARTIAL
    assert _statuses(result) == ["done", "done", "done", "failed", "skipped"]
    assert result["steps"][3]["error"] == "RuntimeError: frame timeout"
    assert result["shutdown"]["reason"] == "error: RuntimeError: frame timeout"
    assert not run.bench.ch1_on and not run.bench.ch2_on
    assert "laser.status" not in run.bench.journal
    assert result["data"]["windows"] is None
    phases = [json.loads(x)["phase"] for x in (folder / "commands.jsonl").read_text().splitlines()]
    assert phases[-1] == "error"


def test_failing_first_step_is_failed_not_partial(tmp_path: Path, plan_dir: PlanFactory) -> None:
    run = Run(tmp_path, FakeBench(fail={"generator.set_output(False)": OSError("VISA")}))
    result = run(plan_dir())
    assert result["status"] == FAILED
    assert _statuses(result) == ["failed"] + ["skipped"] * 4


def test_ctrl_c_during_a_dwell_shuts_down_then_stops(tmp_path: Path, plan_dir: PlanFactory) -> None:
    calls: list[float] = []

    def sleep(seconds: float) -> None:
        calls.append(seconds)
        if len(calls) == 2:
            raise KeyboardInterrupt

    run, folder = Run(tmp_path), plan_dir()
    with pytest.raises(KeyboardInterrupt):
        run(folder, sleep=sleep)
    result = json.loads((folder / "result.json").read_text("utf-8"))
    assert result["status"] == PARTIAL
    assert _statuses(result) == ["done", "failed", "skipped", "skipped", "skipped"]
    assert result["shutdown"]["reason"] == "Ctrl+C"
    assert not run.bench.ch1_on
    assert run.session.closed


def _open_check_plan(plan_dir: PlanFactory) -> Path:
    step = {
        "index": 0,
        "step_id": "slm_check",
        "device_id": "lab_slm",
        "operation": "open_check",
        "parameters": {},
        "arrays": {},
    }
    return plan_dir(steps=[step], detectors=None)


def test_slm_open_check_opens_and_closes_without_a_mask(
    tmp_path: Path, plan_dir: PlanFactory
) -> None:
    run = Run(tmp_path, FakeBench(slm_shape=(1152, 1920)))
    result = run(_open_check_plan(plan_dir), close_after=True)
    assert result["status"] == SUCCESS
    assert result["operator"]["asked"]  # Create_SDK and the LUT load act on the SLM
    assert run.bench.journal == ["slm.open", "slm.close"]
    assert result["steps"][0]["measurements"] == [
        {"name": "height", "value": 1152.0, "unit": "px"},
        {"name": "width", "value": 1920.0, "unit": "px"},
    ]
    assert "без масок" in run.out.getvalue()


def test_the_slm_flag_blocks_the_open_check_too(tmp_path: Path, plan_dir: PlanFactory) -> None:
    run = Run(tmp_path)
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / SLM_FLAG).write_text('{"reason": "Delete_SDK failed"}\n')
    result = run(_open_check_plan(plan_dir), read=_never)
    assert result["status"] == REJECTED
    assert any("reboot" in e for e in result["errors"])
    assert run.bench.journal == []
