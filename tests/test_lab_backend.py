"""Lab backend: contract models, plan folders, result mapping, runners, and the real executor.

The contract tests at the end run ``python -m lab_executor`` (this interpreter, fake devices)
on folders written by the backend: both sides of the JSON contract in one test.
"""

import json
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from experimental_system.backends.lab import (
    LabBackend,
    LabExecutorError,
    QueueRunner,
    SpawnRunner,
    write_plan_folder,
)
from experimental_system.backends.lab_contract import (
    PLAN_FILE,
    RESULT_FILE,
    LabParam,
    LabPlan,
    LabResult,
    LabStep,
)
from experimental_system.devices.lab_export import LabExportStale, current_export_sha256
from experimental_system.devices.yaml_registry import YamlDeviceRegistry
from experimental_system.schemas.common import utc_now
from experimental_system.schemas.devices import CommandParam, DeviceCommand
from experimental_system.schemas.execution import ExecutionStatus
from experimental_system.storage.run_store import RunStore

ROOT = Path(__file__).resolve().parents[1]
EXECUTOR = ROOT / "lab_executor"
EXAMPLES = EXECUTOR / "examples"
LAB_YAML = "configs/devices/lab.yaml"


@pytest.fixture(scope="module")
def registry() -> YamlDeviceRegistry:
    return YamlDeviceRegistry.from_file(ROOT / LAB_YAML)


@pytest.fixture(scope="module")
def sha(registry: YamlDeviceRegistry) -> str:
    return current_export_sha256(registry, LAB_YAML, EXECUTOR)


def _cmd(device: str, op: str, step: str = "s1", **params: tuple[Any, str | None]) -> DeviceCommand:
    return DeviceCommand(
        step_id=step,
        device_id=device,
        operation=op,
        parameters={k: CommandParam(value=v, unit=u) for k, (v, u) in params.items()},
    )


VOLTAGE = _cmd("lab_generator", "go_to_voltage", amplitude=(3.0, "Vpp"), dwell=(0.0, "s"))
LASER = _cmd("lab_laser", "read_status", step="s2")

StepOutcome = Callable[[LabStep], dict[str, Any]]


def _done(step: LabStep) -> dict[str, Any]:
    return {"status": "done", "measurements": []}


class FakeRunner:
    """Plays the executor: records each plan and writes the result the test wants."""

    def __init__(self, root: Path, outcome: StepOutcome = _done, **result: Any) -> None:
        self._batches_dir = root / "batches"
        self.outcome = outcome
        self.result = result
        self.plans: list[LabPlan] = []

    @property
    def batches_dir(self) -> Path:
        return self._batches_dir

    def run(self, folder: Path) -> None:
        plan = LabPlan.model_validate_json((folder / PLAN_FILE).read_text("utf-8"))
        self.plans.append(plan)
        now = utc_now().astimezone().isoformat()
        steps = [
            {
                "index": s.index,
                "step_id": s.step_id,
                "device_id": s.device_id,
                "operation": s.operation,
                "started_at": now,
                "finished_at": now,
                "error": None,
                **self.outcome(s),
            }
            for s in plan.steps
        ]
        data = {
            "format": "expsys.lab_result",
            "format_version": 1,
            "run_id": plan.run_id,
            "batch_id": plan.batch_id,
            "executor": {
                "version": "0.1.0",
                "python": "3.9.19",
                "devices": "fake",
                "dry_run": False,
            },
            "status": "SUCCESS",
            "operator": {"asked": True, "answer": "yes", "answered_at": now},
            "started_at": now,
            "finished_at": now,
            "steps": steps,
            "errors": [],
            "data": {"windows": None, "captures": None, "full_frame": None},
            "shutdown": None,
            **self.result,
        }
        (folder / RESULT_FILE).write_text(json.dumps(data), encoding="utf-8")


def _backend(
    tmp_path: Path,
    registry: YamlDeviceRegistry,
    sha: str,
    runner: Any,
    **kwargs: Any,
) -> tuple[LabBackend, RunStore]:
    store = RunStore(tmp_path / "runs", "exp1")
    store.prefix = "it01"
    backend = LabBackend(
        registry, store, runner, run_id="exp1", registry_sha256=sha, devices="fake", **kwargs
    )
    return backend, store


# --- contract models ----------------------------------------------------------------------------


def test_the_published_examples_parse() -> None:
    plan = LabPlan.model_validate_json((EXAMPLES / "plan_v1" / PLAN_FILE).read_text("utf-8"))
    assert [s.operation for s in plan.steps][:2] == ["output_off", "go_to_voltage"]
    result = LabResult.model_validate_json((EXAMPLES / "result_v1.json").read_text("utf-8"))
    assert result.status == "PARTIAL" and result.steps[3].status == "failed"


@pytest.mark.parametrize(
    "ref", ["/abs.npy", "../up.npy", "a/./b.npy", "a//b.npy", "m.txt", "C:x.npy"]
)
def test_plan_array_paths_stay_inside_the_folder(ref: str) -> None:
    with pytest.raises(ValueError):
        LabStep(
            index=0, step_id="s", device_id="lab_slm", operation="show_mask", arrays={"mask": ref}
        )


def test_steps_must_be_in_order(sha: str) -> None:
    step = LabStep(index=1, step_id="s", device_id="lab_laser", operation="read_status")
    with pytest.raises(ValueError, match="in order"):
        LabPlan(run_id="r", batch_id="b", created_at=utc_now(), registry_sha256=sha, steps=[step])


def test_the_export_must_match_lab_yaml(registry: YamlDeviceRegistry, tmp_path: Path) -> None:
    copy = tmp_path / "executor"
    shutil.copytree(EXECUTOR / "registry", copy / "registry")
    assert current_export_sha256(registry, LAB_YAML, copy)  # committed copy is current
    path = copy / "registry" / "lab.json"
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))  # git on Windows: still current
    assert current_export_sha256(registry, LAB_YAML, copy)
    path.write_text(path.read_text("utf-8").replace('"maximum": 15.0', '"maximum": 16.0'))
    with pytest.raises(LabExportStale, match="expsys lab-registry"):
        current_export_sha256(registry, LAB_YAML, copy)


# --- plan folders -------------------------------------------------------------------------------


def _plan(sha: str, steps: list[LabStep]) -> LabPlan:
    return LabPlan(
        run_id="r1", batch_id="b1", created_at=utc_now(), registry_sha256=sha, steps=steps
    )


def test_plan_folder_is_written_whole_then_renamed(tmp_path: Path, sha: str) -> None:
    step = LabStep(
        index=0,
        step_id="s",
        device_id="lab_slm",
        operation="show_mask",
        arrays={"mask": "masks/0.npy"},
    )
    folder = write_plan_folder(
        tmp_path, "r1_b1", _plan(sha, [step]), {"masks/0.npy": np.zeros((3, 4), np.uint8)}
    )
    assert folder == tmp_path / "r1_b1" and not (tmp_path / "r1_b1.tmp").exists()
    assert np.load(folder / "masks" / "0.npy").dtype == np.uint8
    with pytest.raises(LabExecutorError, match="already exists"):
        write_plan_folder(tmp_path, "r1_b1", _plan(sha, [step]), {"masks/0.npy": np.zeros((3, 4))})


def test_plan_folder_needs_every_referenced_array(tmp_path: Path, sha: str) -> None:
    step = LabStep(
        index=0, step_id="s", device_id="lab_slm", operation="show_mask", arrays={"mask": "m.npy"}
    )
    with pytest.raises(LabExecutorError, match="not given"):
        write_plan_folder(tmp_path, "x", _plan(sha, [step]), {})
    assert list(tmp_path.iterdir()) == []


# --- execute: checks before the executor --------------------------------------------------------


@pytest.mark.parametrize(
    ("command", "message"),
    [
        (_cmd("procedures", "calibrate"), "only primitive commands"),
        (_cmd("lab_slm", "show_mask"), "needs a mask array"),
        (_cmd("lab_generator", "go_to_voltage", amplitude=(15.5, "Vpp")), "safety validator"),
        (_cmd("lab_laser", "set_power", power=(1.5, "W")), "safety validator"),
    ],
)
def test_bad_commands_never_reach_the_executor(
    tmp_path: Path, registry: YamlDeviceRegistry, sha: str, command: DeviceCommand, message: str
) -> None:
    runner = FakeRunner(tmp_path)
    backend, _ = _backend(tmp_path, registry, sha, runner)
    result = backend.execute([LASER, command])
    assert result.status is ExecutionStatus.FAILED
    assert any(message in e.message for e in result.errors)
    assert runner.plans == [] and not runner.batches_dir.exists()


def test_captures_need_detector_windows(
    tmp_path: Path, registry: YamlDeviceRegistry, sha: str
) -> None:
    runner = FakeRunner(tmp_path)
    backend, _ = _backend(tmp_path, registry, sha, runner)
    result = backend.execute([_cmd("lab_camera", "capture")])
    assert result.status is ExecutionStatus.FAILED
    assert "EXPSYS_LAB_DETECTORS_PATH" in result.errors[0].message
    assert runner.plans == []


# --- execute: plan and result mapping -----------------------------------------------------------


def test_commands_become_one_plan_and_measurements_come_back(
    tmp_path: Path, registry: YamlDeviceRegistry, sha: str
) -> None:
    def outcome(step: LabStep) -> dict[str, Any]:
        if step.device_id == "lab_laser":
            return {
                "status": "done",
                "measurements": [{"name": "power_w", "value": 1.25, "unit": None}],
            }
        return _done(step)

    runner = FakeRunner(tmp_path, outcome)
    backend, _ = _backend(tmp_path, registry, sha, runner)
    result = backend.execute([VOLTAGE, LASER])
    assert result.status is ExecutionStatus.SUCCESS and result.backend == "lab-fake"
    (plan,) = runner.plans
    assert plan.run_id == "exp1" and plan.batch_id == "it01-001" and plan.registry_sha256 == sha
    assert plan.steps[0].parameters == {
        "amplitude": LabParam(value=3.0, unit="Vpp"),
        "dwell": LabParam(value=0.0, unit="s"),
    }  # defaults (frequency 7 kHz) are filled in by the executor from its own registry copy
    assert plan.detectors is None
    (power,) = result.measurements
    assert (power.name, power.value, power.step_id, power.device_id, power.command_index) == (
        "power_w",
        1.25,
        "s2",
        "lab_laser",
        1,
    )
    assert {s.device_id: s.state for s in result.device_statuses} == {
        "lab_generator": "ok",
        "lab_laser": "ok",
    }
    assert (runner.batches_dir / "exp1_it01-001" / RESULT_FILE).is_file()


@pytest.mark.parametrize(
    ("status", "message"),
    [("DECLINED", "did not confirm"), ("REJECTED", "rejected the batch")],
)
def test_untouched_batches_fail_with_the_reason(
    tmp_path: Path, registry: YamlDeviceRegistry, sha: str, status: str, message: str
) -> None:
    def skipped(step: LabStep) -> dict[str, Any]:
        return {"status": "skipped", "measurements": [], "started_at": None, "finished_at": None}

    runner = FakeRunner(tmp_path, skipped, status=status, errors=["registry hash differs"])
    backend, _ = _backend(tmp_path, registry, sha, runner)
    result = backend.execute([VOLTAGE])
    assert result.status is ExecutionStatus.FAILED
    assert message in result.errors[0].message
    assert result.errors[1].message == "registry hash differs"


def _shutdown(notice: str | None = None) -> dict[str, Any]:
    return {
        "reason": "error: RuntimeError: frame timeout",
        "at": utc_now().astimezone().isoformat(),
        "actions": {"generator_outputs_off": "done", "slm_closed": "done"},
        "operator_notice": notice,
    }


def test_a_failed_step_reports_the_error_and_the_shutdown(
    tmp_path: Path, registry: YamlDeviceRegistry, sha: str
) -> None:
    def outcome(step: LabStep) -> dict[str, Any]:
        if step.index == 1:
            return {"status": "failed", "measurements": [], "error": "VISA timeout"}
        return _done(step)

    runner = FakeRunner(tmp_path, outcome, status="PARTIAL", shutdown=_shutdown())
    backend, _ = _backend(tmp_path, registry, sha, runner)
    result = backend.execute([VOLTAGE, LASER])
    assert result.status is ExecutionStatus.PARTIAL
    messages = [e.message for e in result.errors]
    assert messages[0] == "VISA timeout" and result.errors[0].step_id == "s2"
    assert messages[1].startswith("emergency shutdown (error: RuntimeError: frame timeout)")
    assert {s.device_id: s.state for s in result.device_statuses}["lab_laser"] == "error"


def test_an_slm_reboot_notice_is_never_a_plain_success(
    tmp_path: Path, registry: YamlDeviceRegistry, sha: str
) -> None:
    runner = FakeRunner(tmp_path, shutdown=_shutdown("Перезагрузите ПК"))
    backend, _ = _backend(tmp_path, registry, sha, runner)
    result = backend.execute([LASER])
    assert result.status is ExecutionStatus.PARTIAL
    assert result.errors[-1].message == "Перезагрузите ПК"


def test_an_executor_that_gives_no_result_fails_the_batch(
    tmp_path: Path, registry: YamlDeviceRegistry, sha: str
) -> None:
    class Broken(FakeRunner):
        def run(self, folder: Path) -> None:
            raise LabExecutorError("no lab executor serves the queue")

    backend, _ = _backend(tmp_path, registry, sha, Broken(tmp_path))
    result = backend.execute([LASER])
    assert result.status is ExecutionStatus.FAILED
    assert result.errors[0].message == "no lab executor serves the queue"


# --- device_status ------------------------------------------------------------------------------


def test_device_status_queries_read_only_operations_only(
    tmp_path: Path, registry: YamlDeviceRegistry, sha: str
) -> None:
    def outcome(step: LabStep) -> dict[str, Any]:
        if step.device_id == "lab_generator":
            return {"status": "failed", "measurements": [], "error": "VISA resource not found"}
        return {"status": "done", "measurements": [{"name": "ok", "value": 1.0, "unit": None}]}

    runner = FakeRunner(tmp_path, outcome, status="PARTIAL")
    backend, _ = _backend(tmp_path, registry, sha, runner)
    statuses = {s.device_id: s for s in backend.device_status()}
    (plan,) = runner.plans
    assert {s.device_id for s in plan.steps} == {"lab_laser", "lab_camera", "lab_generator"}
    assert all(s.operation == "read_status" for s in plan.steps)
    assert plan.batch_id == "it01-001-status"
    assert statuses["lab_slm"].state == "ok" and "not queried" in (
        statuses["lab_slm"].message or ""
    )
    assert statuses["lab_laser"].state == "ok" and statuses["lab_laser"].message == "ok=1"
    assert statuses["lab_generator"].state == "error"
    assert statuses["lab_generator"].message == "VISA resource not found"


def test_device_status_without_an_executor_is_offline(
    tmp_path: Path, registry: YamlDeviceRegistry, sha: str
) -> None:
    class Broken(FakeRunner):
        def run(self, folder: Path) -> None:
            raise LabExecutorError("executor missing")

    backend, _ = _backend(tmp_path, registry, sha, Broken(tmp_path))
    statuses = {s.device_id: s.state for s in backend.device_status(["lab_laser", "lab_slm"])}
    assert statuses == {"lab_laser": "offline", "lab_slm": "ok"}


# --- queue runner -------------------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds


def _beat(queue: Path, state: str, **extra: Any) -> None:
    data = {"state": state, "at": utc_now().astimezone().isoformat(), **extra}
    (queue / "executor.json").write_text(json.dumps(data), encoding="utf-8")


def test_queue_runner_waits_for_the_result(tmp_path: Path) -> None:
    folder = tmp_path / "b1"
    folder.mkdir()
    _beat(tmp_path, "running")
    clock = Clock()

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if clock.t >= 3:
            (folder / RESULT_FILE).write_text("{}")

    QueueRunner(tmp_path, 60, sleep=sleep, clock=clock).run(folder)
    assert clock.t == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("beat", "message"),
    [
        (None, "no lab executor serves"),
        ({"state": "stopped", "detail": "Ctrl+C"}, r"stopped \(Ctrl\+C\)"),
    ],
)
def test_queue_runner_needs_a_live_executor(
    tmp_path: Path, beat: dict[str, Any] | None, message: str
) -> None:
    if beat is not None:
        _beat(tmp_path, **beat)
    clock = Clock()
    with pytest.raises(LabExecutorError, match=message):
        QueueRunner(tmp_path, 60, sleep=clock.sleep, clock=clock).run(tmp_path / "b1")


def test_queue_runner_detects_a_silent_idle_executor(tmp_path: Path) -> None:
    (tmp_path / "executor.json").write_text(
        json.dumps({"state": "idle", "at": "2026-01-01T00:00:00+00:00"})
    )
    with pytest.raises(LabExecutorError, match="silent"):
        QueueRunner(tmp_path, 60).run(tmp_path / "b1")


def test_queue_runner_times_out(tmp_path: Path) -> None:
    _beat(tmp_path, "running")
    clock = Clock()
    with pytest.raises(LabExecutorError, match="stays in the queue"):
        QueueRunner(tmp_path, 10, sleep=clock.sleep, clock=clock).run(tmp_path / "b1")


# --- contract: the real executor (this interpreter, fake devices) -------------------------------


def _spawn(tmp_path: Path, answer: str = "yes\n") -> SpawnRunner:
    return SpawnRunner(
        sys.executable,
        EXECUTOR,
        tmp_path / "batches",
        "fake",
        state_dir=tmp_path / "state",
        input_text=answer,
    )


def test_contract_commands_run_on_the_real_executor(
    tmp_path: Path, registry: YamlDeviceRegistry, sha: str
) -> None:
    backend, _ = _backend(tmp_path, registry, sha, _spawn(tmp_path))
    result = backend.execute([VOLTAGE, LASER])
    assert result.status is ExecutionStatus.SUCCESS, result.errors
    values = {m.name: m.value for m in result.measurements}
    assert values["frequency"] == 7000.0  # the executor's registry default
    assert values["power_w"] == 1.25 and values["amplitude"] == 3.0


def test_contract_masks_and_captures_run_on_the_real_executor(
    tmp_path: Path, registry: YamlDeviceRegistry, sha: str
) -> None:
    detectors = np.load(EXAMPLES / "plan_v1" / "detectors.npy")
    backend, store = _backend(tmp_path, registry, sha, _spawn(tmp_path), detectors=detectors)
    steps = [
        LabStep(
            index=0,
            step_id="s1",
            device_id="lab_slm",
            operation="show_mask",
            arrays={"mask": "masks/0000.npy"},
        ),
        LabStep(index=1, step_id="s1", device_id="lab_camera", operation="capture"),
    ]
    mask = np.arange(12, dtype=np.uint8).reshape(3, 4)
    folder_result = backend.run_plan(steps, {"masks/0000.npy": mask})
    assert store.prefix == "it01"
    assert folder_result.status == "SUCCESS", folder_result.errors
    assert folder_result.data.windows == "windows.npy"


def test_contract_a_declined_batch_touches_nothing(
    tmp_path: Path, registry: YamlDeviceRegistry, sha: str
) -> None:
    backend, _ = _backend(tmp_path, registry, sha, _spawn(tmp_path, answer="no\n"))
    result = backend.execute([VOLTAGE])
    assert result.status is ExecutionStatus.FAILED
    assert "did not confirm" in result.errors[0].message


def test_contract_device_status_reads_without_a_question_or_a_change(
    tmp_path: Path, registry: YamlDeviceRegistry, sha: str
) -> None:
    runner = _spawn(tmp_path, answer="")
    backend, _ = _backend(tmp_path, registry, sha, runner)
    statuses = {s.device_id: s.state for s in backend.device_status()}
    assert statuses == {
        "lab_laser": "ok",
        "lab_slm": "ok",
        "lab_camera": "ok",
        "lab_generator": "ok",
    }
    # `run` closes its session at the end; a generator that was only read keeps its outputs
    result = json.loads((runner.batches_dir / "exp1_it01-001-status" / RESULT_FILE).read_text())
    assert result["operator"]["asked"] is False
    assert result["shutdown"]["reason"] == "end of run"
    assert result["shutdown"]["actions"]["generator_outputs_off"].startswith("not touched")
