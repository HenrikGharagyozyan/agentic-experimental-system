"""Lab backend: device commands -> a plan folder -> the lab executor -> ExecutionResult.

The executor (``lab_executor/``, Python 3.9, the lab's myenv) owns the devices; this side
never imports it. They talk through plan folders (``backends/lab_contract.py``):

- ``spawn``: one executor process per batch (``python -m lab_executor run FOLDER``) in this
  console, so the operator answers its question here. Devices are opened and closed per
  batch (the SLM SDK too).
- ``queue``: a long-lived ``python -m lab_executor serve QUEUE`` in its own console keeps one
  session (one SLM SDK session) for the whole experiment; batches are dropped into the queue
  as ``<name>.tmp/`` and renamed to ``<name>/`` when complete.

Defense in depth: every command is re-validated here against the lab registry, and the
executor checks every step again against its own copy of the limits (the plan carries the
hash of that copy).

The executor asks the operator before every batch that changes device state, so the
orchestrator's own approval is off by default for the lab (``--approve`` turns it on).
"""

import json
import os
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import numpy.typing as npt

from experimental_system.backends.lab_contract import (
    PLAN_FILE,
    RESULT_FILE,
    LabDetectors,
    LabParam,
    LabPlan,
    LabResult,
    LabStep,
    dump_plan,
)
from experimental_system.devices.registry import DeviceRegistry
from experimental_system.devices.validator import SafetyValidator
from experimental_system.schemas.common import utc_now
from experimental_system.schemas.devices import DeviceCommand, DeviceSpec
from experimental_system.schemas.execution import (
    DeviceStatus,
    ExecutionError,
    ExecutionResult,
    ExecutionStatus,
    Measurement,
)
from experimental_system.storage.run_store import ArrayStore

LabDevices = Literal["real", "fake"]
HEARTBEAT_FILE = "executor.json"
TMP_SUFFIX = ".tmp"
RENAME_RETRIES = 10
RENAME_PAUSE_S = 0.2

_RESULT_STATUS = {
    "SUCCESS": ExecutionStatus.SUCCESS,
    "PARTIAL": ExecutionStatus.PARTIAL,
}
_NO_DEVICE_TOUCHED = {
    "REJECTED": "the lab executor rejected the batch, no device was touched",
    "DECLINED": "the operator did not confirm the batch, no device was touched",
    "DRY_RUN": "the lab executor ran a dry run, no device was touched",
}


class LabExecutorError(RuntimeError):
    """The executor could not be run or gave no result (nothing is known about the batch)."""


class ExecutorRunner(Protocol):
    """How a complete plan folder reaches the executor; returns once result.json exists."""

    @property
    def batches_dir(self) -> Path: ...

    def run(self, folder: Path) -> None: ...


# --- runners -----------------------------------------------------------------------------------


class SpawnRunner:
    """``python -m lab_executor run FOLDER`` per batch, in this console (the operator answers).

    ``input_text`` pipes the answer instead (tests with fake devices only: the executor
    refuses real devices without a terminal).
    """

    def __init__(
        self,
        python: Path | str,
        executor_dir: Path,
        batches_dir: Path,
        devices: LabDevices,
        *,
        state_dir: Path | None = None,
        input_text: str | None = None,
    ) -> None:
        self.python = str(python)
        self.executor_dir = executor_dir
        self._batches_dir = batches_dir
        self.devices = devices
        self.state_dir = state_dir
        self.input_text = input_text

    @property
    def batches_dir(self) -> Path:
        return self._batches_dir

    def command(self, folder: Path) -> list[str]:
        cmd = [self.python, "-m", "lab_executor", "run", str(folder), "--devices", self.devices]
        if self.state_dir is not None:
            cmd += ["--state-dir", str(self.state_dir)]
        return cmd

    def run(self, folder: Path) -> None:
        src = str((self.executor_dir / "src").resolve())
        inherited = os.environ.get("PYTHONPATH")
        env = {
            **os.environ,
            "PYTHONPATH": src if not inherited else os.pathsep.join([src, inherited]),
            "PYTHONIOENCODING": "utf-8",
        }
        piped = self.input_text is not None
        try:
            proc = subprocess.Popen(
                self.command(folder),
                env=env,
                stdin=subprocess.PIPE if piped else None,  # None: this console, the operator
                text=True,
                encoding="utf-8",
            )
        except OSError as exc:
            raise LabExecutorError(f"cannot start the lab executor ({self.python}): {exc}") from exc
        try:
            proc.communicate(self.input_text)
        except KeyboardInterrupt:  # Ctrl+C reaches the executor too: let it shut down first
            proc.wait()
            raise
        if not (folder / RESULT_FILE).is_file():
            raise LabExecutorError(
                f"the lab executor ended with exit code {proc.returncode} without writing "
                f"{folder / RESULT_FILE}"
            )


class QueueRunner:
    """Drop the folder into the queue of a running ``lab_executor serve``; wait for the result."""

    def __init__(
        self,
        queue_dir: Path,
        timeout_s: float,
        *,
        poll_s: float = 0.5,
        idle_stale_s: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.queue_dir = queue_dir
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.idle_stale_s = idle_stale_s
        self.sleep = sleep
        self.clock = clock

    @property
    def batches_dir(self) -> Path:
        return self.queue_dir

    def heartbeat(self) -> dict[str, Any] | None:
        try:
            data: dict[str, Any] = json.loads(
                (self.queue_dir / HEARTBEAT_FILE).read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return None
        return data

    def _check_alive(self) -> None:
        beat = self.heartbeat()
        hint = f"start `python -m lab_executor serve {self.queue_dir}` on the lab PC"
        if beat is None:
            raise LabExecutorError(f"no lab executor serves {self.queue_dir}: {hint}")
        if beat.get("state") == "stopped":
            raise LabExecutorError(
                f"the lab executor stopped ({beat.get('detail')}); see its console, then {hint}"
            )
        if beat.get("state") == "idle":  # beats every few seconds while idle, never in a batch
            try:
                age = (utc_now() - datetime.fromisoformat(str(beat.get("at")))).total_seconds()
            except ValueError:
                age = float("inf")
            if age > self.idle_stale_s:
                raise LabExecutorError(f"the lab executor is silent for {age:.0f} s: {hint}")

    def run(self, folder: Path) -> None:
        deadline = self.clock() + self.timeout_s
        while not (folder / RESULT_FILE).is_file():
            self._check_alive()
            if self.clock() > deadline:
                raise LabExecutorError(
                    f"no result for {folder.name} after {self.timeout_s:.0f} s; the batch stays "
                    "in the queue, check the executor's console"
                )
            self.sleep(self.poll_s)


# --- the backend -------------------------------------------------------------------------------


class LabBackend:
    """ExecutionBackend for the lab: primitive commands of the lab registry only."""

    def __init__(
        self,
        registry: DeviceRegistry,
        store: ArrayStore,
        runner: ExecutorRunner,
        *,
        run_id: str,
        registry_sha256: str,
        devices: LabDevices,
        detectors: npt.NDArray[np.float64] | None = None,
        half_window_px: float = 1.5,
    ) -> None:
        self._registry = registry
        self._validator = SafetyValidator(registry)
        self._store = store
        self._runner = runner
        self._run_id = run_id
        self._sha = registry_sha256
        self._devices = devices
        self._detectors = detectors
        self._half_window_px = half_window_px
        self._batches = 0

    @property
    def name(self) -> str:
        return "lab" if self._devices == "real" else "lab-fake"

    # --- ExecutionBackend ---------------------------------------------------------------------

    def device_status(self, device_ids: Sequence[str] | None = None) -> list[DeviceStatus]:
        """read_status of every device that has a read-only query; the SLM is not opened."""
        devices = [
            d
            for d in self._registry.list_devices()
            if device_ids is None or d.device_id in device_ids
        ]
        queried = {d.device_id: op for d in devices if (op := _read_only_operation(d))}
        steps = [
            LabStep(index=i, step_id="status", device_id=device_id, operation=op)
            for i, (device_id, op) in enumerate(queried.items())
        ]
        statuses = {
            d.device_id: DeviceStatus(
                device_id=d.device_id,
                state="ok",
                message="not queried: no read-only status query (opened only when used)",
            )
            for d in devices
        }
        if not steps:
            return list(statuses.values())
        try:
            _, result = self._run(steps, {}, purpose="status")
        except LabExecutorError as exc:
            for device_id in queried:
                statuses[device_id] = DeviceStatus(
                    device_id=device_id, state="offline", message=str(exc)
                )
            return list(statuses.values())
        for step in result.steps:
            if step.status == "done":
                values = ", ".join(f"{m.name}={m.value:g}" for m in step.measurements)
                statuses[step.device_id] = DeviceStatus(
                    device_id=step.device_id, state="ok", message=values or None
                )
            else:
                reason = step.error or "; ".join(result.errors) or f"status query {result.status}"
                statuses[step.device_id] = DeviceStatus(
                    device_id=step.device_id, state="error", message=reason
                )
        return list(statuses.values())

    def execute(self, commands: Sequence[DeviceCommand]) -> ExecutionResult:
        started = utc_now()
        problems = self._precheck(commands)
        if problems:
            return ExecutionResult(
                backend=self.name,
                status=ExecutionStatus.FAILED,
                errors=problems,
                started_at=started,
                finished_at=utc_now(),
            )
        steps = [
            LabStep(
                index=i,
                step_id=c.step_id,
                device_id=c.device_id,
                operation=c.operation,
                parameters={
                    k: LabParam(value=p.value, unit=p.unit) for k, p in c.parameters.items()
                },
            )
            for i, c in enumerate(commands)
        ]
        try:
            folder, result = self._run(steps, {})
        except LabExecutorError as exc:
            return ExecutionResult(
                backend=self.name,
                status=ExecutionStatus.FAILED,
                errors=[ExecutionError(message=str(exc))],
                started_at=started,
                finished_at=utc_now(),
            )
        return self._to_execution(folder, result)

    # --- plans ------------------------------------------------------------------------------

    def run_plan(
        self,
        steps: Sequence[LabStep],
        arrays: Mapping[str, npt.NDArray[Any]],
    ) -> LabResult:
        """Write a plan folder (steps + their .npy files), run it, read the result.

        ``arrays`` maps the paths the steps reference (e.g. ``masks/0002.npy``) to arrays.
        Lower level than ``execute``: procedures that need masks will build steps here.
        """
        return self._run(steps, arrays)[1]

    def _run(
        self,
        steps: Sequence[LabStep],
        arrays: Mapping[str, npt.NDArray[Any]],
        *,
        purpose: str | None = None,
    ) -> tuple[Path, LabResult]:
        self._batches += 1
        prefix = getattr(self._store, "prefix", "") or "it00"
        batch_id = f"{prefix}-{self._batches:03d}" + (f"-{purpose}" if purpose else "")
        captures = any(s.operation == "capture" for s in steps)
        if captures and self._detectors is None:
            raise LabExecutorError(
                "camera capture needs detector windows: set EXPSYS_LAB_DETECTORS_PATH "
                "to a (K, 2) .npy of window centres (x, y)"
            )
        plan = LabPlan(
            run_id=self._run_id,
            batch_id=batch_id,
            created_at=utc_now().astimezone(),
            registry_sha256=self._sha,
            detectors=LabDetectors(centres="detectors.npy", half_window_px=self._half_window_px)
            if captures
            else None,
            steps=list(steps),
        )
        files = dict(arrays)
        if captures and self._detectors is not None:
            files["detectors.npy"] = self._detectors
        folder = write_plan_folder(
            self._runner.batches_dir, f"{self._run_id}_{batch_id}", plan, files
        )
        self._runner.run(folder)
        return folder, read_result(folder)

    def _precheck(self, commands: Sequence[DeviceCommand]) -> list[ExecutionError]:
        problems: list[ExecutionError] = []
        for command in commands:
            device = self._registry.get_device(command.device_id)
            step_id, device_id = command.step_id, command.device_id
            if device is None:
                problems.append(
                    ExecutionError(
                        message=f"{command.device_id}.{command.operation}: the lab backend runs "
                        "only primitive commands of the lab registry; procedures (calibration, "
                        "Ising, focusing) are not available on the lab yet",
                        step_id=step_id,
                        device_id=device_id,
                    )
                )
                continue
            check = self._validator.validate(command)  # defense in depth
            if not check.accepted:
                reasons = "; ".join(v.message for v in check.violations)
                problems.append(
                    ExecutionError(
                        message=f"rejected by safety validator: {reasons}",
                        step_id=step_id,
                        device_id=device_id,
                    )
                )
            elif (command.device_id, command.operation) == ("lab_slm", "show_mask"):
                problems.append(
                    ExecutionError(
                        message="lab_slm.show_mask needs a mask array and a device command "
                        "carries none; masks come with the lab calibration procedure",
                        step_id=step_id,
                        device_id=device_id,
                    )
                )
        return problems

    def _to_execution(self, folder: Path, result: LabResult) -> ExecutionResult:
        errors = [ExecutionError(message=e) for e in result.errors]
        if result.status in _NO_DEVICE_TOUCHED:
            errors.insert(0, ExecutionError(message=_NO_DEVICE_TOUCHED[result.status]))
        refs = self._copy_arrays(folder, result)
        measurements: list[Measurement] = []
        full_frame_given = False
        for step in result.steps:
            if step.status == "failed":
                errors.append(
                    ExecutionError(
                        message=step.error or "step failed",
                        step_id=step.step_id,
                        device_id=step.device_id,
                    )
                )
            for m in step.measurements:
                ref = None
                if m.name == "window_row":
                    ref = refs.get("windows")
                elif m.name == "frame_max" and not full_frame_given:
                    ref, full_frame_given = refs.get("full_frame"), True
                measurements.append(
                    Measurement(
                        name=m.name,
                        value=m.value,
                        unit=m.unit,
                        step_id=step.step_id,
                        device_id=step.device_id,
                        command_index=step.index,
                        data_ref=ref,
                    )
                )
        status = _RESULT_STATUS.get(result.status, ExecutionStatus.FAILED)
        if result.shutdown is not None and result.status != "SUCCESS":
            actions = ", ".join(f"{k}: {v}" for k, v in result.shutdown.actions.items())
            errors.append(
                ExecutionError(message=f"emergency shutdown ({result.shutdown.reason}): {actions}")
            )
        if result.shutdown is not None and result.shutdown.operator_notice:
            errors.append(ExecutionError(message=result.shutdown.operator_notice))
            if status is ExecutionStatus.SUCCESS:  # steps done, but the SLM needs a reboot
                status = ExecutionStatus.PARTIAL
        failed = {s.device_id for s in result.steps if s.status == "failed"}
        used = dict.fromkeys(s.device_id for s in result.steps)
        return ExecutionResult(
            backend=self.name,
            status=status,
            measurements=measurements,
            device_statuses=[
                DeviceStatus(device_id=d, state="error" if d in failed else "ok") for d in used
            ],
            errors=errors,
            started_at=result.started_at,
            finished_at=result.finished_at,
        )

    def _copy_arrays(self, folder: Path, result: LabResult) -> dict[str, str]:
        """windows.npy and the full frame into the run's arrays (data_ref for the analysis)."""
        refs: dict[str, str] = {}
        for key, rel in (("windows", result.data.windows), ("full_frame", result.data.full_frame)):
            if rel is not None:
                array = np.load(folder / rel, allow_pickle=False)
                refs[key] = self._store.save_array(f"lab_{key}", array)
        return refs


def _read_only_operation(device: DeviceSpec) -> str | None:
    return next((o.name for o in device.operations if o.read_only), None)


# --- plan folders ------------------------------------------------------------------------------


def write_plan_folder(
    parent: Path, name: str, plan: LabPlan, arrays: Mapping[str, npt.NDArray[Any]]
) -> Path:
    """Write ``<name>.tmp/`` completely, then rename it to ``<name>/`` (never half a plan)."""
    referenced = {ref for s in plan.steps for ref in s.arrays.values()}
    if plan.detectors is not None:
        referenced.add(plan.detectors.centres)
    if missing := referenced - arrays.keys():
        raise LabExecutorError(f"plan references arrays that were not given: {sorted(missing)}")
    final = parent / name
    tmp = parent / f"{name}{TMP_SUFFIX}"
    if final.exists() or tmp.exists():
        raise LabExecutorError(f"plan folder {final} already exists")
    tmp.mkdir(parents=True)
    for rel in sorted(referenced):
        target = tmp / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, np.asarray(arrays[rel]), allow_pickle=False)
    (tmp / PLAN_FILE).write_text(
        json.dumps(dump_plan(plan), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    _rename_with_retries(tmp, final)
    return final


def _rename_with_retries(src: Path, dst: Path, sleep: Callable[[float], None] = time.sleep) -> None:
    """Windows: a rename fails while a file inside is open (antivirus, Explorer): retry."""
    for attempt in range(RENAME_RETRIES):
        try:
            os.rename(src, dst)
            return
        except PermissionError as exc:
            if attempt + 1 == RENAME_RETRIES:
                raise LabExecutorError(
                    f"cannot rename {src} -> {dst}: a file inside is held open by another "
                    f"program (antivirus, Explorer preview). Last error: {exc}"
                ) from exc
            sleep(RENAME_PAUSE_S)


def read_result(folder: Path) -> LabResult:
    try:
        return LabResult.model_validate_json((folder / RESULT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LabExecutorError(f"unreadable result {folder / RESULT_FILE}: {exc}") from exc
