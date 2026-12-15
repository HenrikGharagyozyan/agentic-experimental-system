"""One plan, start to finish: check, (dry-run), confirm, open, execute, record.

    load plan -> check every step against the registry + executor checks -> REJECTED?
    --dry-run -> print the commands -> DRY_RUN
    any state-changing step -> summary + "yes" -> DECLINED?
    open the devices the plan needs, check every mask against the SLM's geometry
    run the steps in order; the first failure stops the plan (later steps: skipped)
    -> result.json (always, also after Ctrl+C)

Plans are validated before opening devices. Registration queries the generator before
confirmation to show the operator the actual voltage branch. Writes require "yes".
An error or Ctrl+C after that shuts the session down
(session.Session.close): generator outputs off, camera and SLM closed, laser untouched.
"""

import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, ContextManager, Optional, TextIO

import numpy as np

from lab_executor.devices.base import Status
from lab_executor.limits import Registry, check_plan
from lab_executor.plan import Plan, PlanError, Step, load_plan
from lab_executor.record import MAX_FULL_FRAMES, CaptureRecorder, CommandLog, RecordError
from lab_executor.registration import FRAMES_PER_MASK, MASK_ZONES, Registration
from lab_executor.result import (
    DECLINED,
    DONE,
    DRY_RUN,
    FAILED,
    PARTIAL,
    REJECTED,
    SKIPPED,
    STEP_DRY_RUN,
    STEP_FAILED,
    SUCCESS,
    Measurement,
    Result,
    StepResult,
    monotonic,
    now_iso,
)
from lab_executor.session import Session, wait
from lab_executor.summary import ask, confirmed, needs_confirmation, print_dry_run
from lab_executor.voltage import (
    DOWN,
    GENERATOR,
    GO_TO_VOLTAGE,
    UNCHANGED,
    VoltageRule,
    go_to_voltage,
)

Handler = Callable[["StepContext", Step, dict[str, Any]], list[Measurement]]


class StepContext:
    def __init__(
        self,
        session: Session,
        registry: Registry,
        plan: Plan,
        recorder: CaptureRecorder,
        sleep: Callable[[float], None],
        out: TextIO,
        registration: Optional[Registration] = None,
    ) -> None:
        self.session = session
        self.registry = registry
        self.plan = plan
        self.recorder = recorder
        self.sleep = sleep
        self.out = out
        self.registration = registration
        self.status: Optional[Status] = None  # what the current step read, for the log

    def stage(self, name: str) -> ContextManager[None]:
        return self.registration.stage(name) if self.registration else nullcontext()

    def report(self, step: Step, status: Status) -> None:
        """Show every field of a status (text too: *IDN?, serial numbers, raw replies)."""
        self.status = dict(status)
        fields = ", ".join(f"{k}={v!r}" for k, v in status.items())
        self.out.write(f"  #{step.index} {step.device_id}.{step.operation}: {fields}\n")
        self.out.flush()

    def take_status(self) -> Optional[Status]:
        status, self.status = self.status, None
        return status


def _status(values: Status) -> list[Measurement]:
    """Numeric and boolean status fields as measurements (all fields go to the log)."""
    out = []
    for name, value in values.items():
        if isinstance(value, bool):
            out.append(Measurement(name, 1.0 if value else 0.0))
        elif isinstance(value, (int, float)):
            out.append(Measurement(name, float(value)))
    return out


def _output_off(ctx: StepContext, step: Step, v: dict[str, Any]) -> list[Measurement]:
    ctx.session.get_generator().set_output(False)
    wait(float(v.get("dwell", 0.0)), ctx.sleep)
    return [Measurement("output_enabled", 0.0)]


def _go_to_voltage(ctx: StepContext, step: Step, v: dict[str, Any]) -> list[Measurement]:
    """The lab's rule (voltage.py): the branch comes from the generator's readback."""
    amplitude, frequency = float(v["amplitude"]), float(v["frequency"])
    rule = VoltageRule.from_registry(ctx.registry)
    expected = None
    if ctx.registration:
        expected = ctx.registration.branch if step.step_id == "reach_target" else DOWN
    branch, before = go_to_voltage(
        ctx.session.get_generator(),
        rule,
        amplitude,
        frequency,
        float(v["dwell"]),
        ctx.sleep,
        expected_branch=expected,
        stage=lambda name: ctx.stage(f"{step.step_id}.{name}"),
    )
    if ctx.registration and branch == UNCHANGED:
        with ctx.stage("reach_target.hold_at_existing_voltage"):
            wait(float(v["dwell"]), ctx.sleep)
    ctx.report(step, {"branch": branch, **{f"before_{k}": x for k, x in before.items()}})
    return [
        Measurement(f"branch_{branch}", 1.0),
        Measurement("output_on_before", 1.0 if before.get("ch1_on") is True else 0.0),
        *[
            Measurement(name, float(before[key]), unit)
            for name, key, unit in (
                ("amplitude_before", "amplitude_vpp", "Vpp"),
                ("frequency_before", "frequency_hz", "Hz"),
            )
            if isinstance(before.get(key), (int, float)) and not isinstance(before[key], bool)
        ],
        Measurement("amplitude", amplitude, "Vpp"),
        Measurement("frequency", frequency, "Hz"),
    ]


def _show_mask(ctx: StepContext, step: Step, v: dict[str, Any]) -> list[Measurement]:
    slm = ctx.session.get_slm()
    mask = np.ascontiguousarray(ctx.plan.array(step.arrays["mask"]))
    _check_mask(mask.dtype, mask.shape, slm.shape(), step.arrays["mask"])
    slm.show(mask)
    ctx.session.last_mask_write = monotonic()
    if ctx.registration:
        ctx.registration.mask_name = Path(step.arrays["mask"]).stem
    return []


def _open_check(ctx: StepContext, step: Step, v: dict[str, Any]) -> list[Measurement]:
    """The SLM was opened before the first step (LUT hash, Create_SDK, geometry, LUT load):
    report the geometry; Delete_SDK follows when the session closes."""
    rows, columns = ctx.session.get_slm().shape()
    ctx.report(step, {"height_px": rows, "width_px": columns})
    return [Measurement("height", float(rows), "px"), Measurement("width", float(columns), "px")]


def _capture(ctx: StepContext, step: Step, v: dict[str, Any]) -> list[Measurement]:
    camera = ctx.session.get_camera()
    written = ctx.session.last_mask_write
    if written is not None:
        settle_ms = ctx.registry.devices["lab_camera"].driver["post_mask_settle_ms"]
        if type(settle_ms) is not int or settle_ms < 0:
            raise ValueError("camera post_mask_settle_ms must be a nonnegative integer")
        with ctx.stage(f"{step.step_id}.post_mask_settle"):
            wait(settle_ms / 1000 - (monotonic() - written), ctx.sleep)
    with ctx.stage(f"{step.step_id}.camera_read"):
        frame = camera.capture(after_mask=written is not None)
    ctx.session.last_mask_write = None
    with ctx.stage(f"{step.step_id}.save"):
        measurements = ctx.recorder.add(step, frame)
        if ctx.registration:
            ctx.registration.frame(step.index, frame.image)
    return measurements


def _read_status(device: Callable[[Session], Any]) -> Handler:
    def handler(ctx: StepContext, step: Step, v: dict[str, Any]) -> list[Measurement]:
        values: Status = device(ctx.session).status()
        ctx.report(step, values)
        if ctx.registration and step.device_id == GENERATOR:
            target = ctx.registry.resolved(ctx.plan.steps[step.index - 1])["amplitude"]
            ctx.registration.verify(
                step.step_id, values, VoltageRule.from_registry(ctx.registry), float(target)
            )
        return _status(values)

    return handler


HANDLERS: dict[tuple[str, str], Handler] = {
    ("lab_generator", "output_off"): _output_off,
    ("lab_generator", "go_to_voltage"): _go_to_voltage,
    ("lab_generator", "read_status"): _read_status(lambda s: s.get_generator()),
    ("lab_slm", "show_mask"): _show_mask,
    ("lab_slm", "open_check"): _open_check,
    ("lab_camera", "capture"): _capture,
    ("lab_camera", "read_status"): _read_status(lambda s: s.get_camera()),
    ("lab_laser", "read_status"): _read_status(lambda s: s.get_laser()),
}


def _check_mask(dtype: Any, shape: tuple[int, ...], slm_shape: tuple[int, int], ref: str) -> None:
    if dtype != np.uint8 or len(shape) != 2:
        raise ValueError(f"mask {ref}: need a 2-D uint8 array, got {dtype} {shape}")
    if tuple(shape) != tuple(slm_shape):
        raise ValueError(f"mask {ref}: shape {tuple(shape)}, the SLM reports {tuple(slm_shape)}")


def _executor_checks(
    registry: Registry,
    plan: Plan,
    session: Session,
    devices: str,
    max_full_frames: int = MAX_FULL_FRAMES,
) -> list[str]:
    """Checks beyond the registry: things only the executor knows."""
    problems = []
    if devices == "real" and registry.verified_by is None and needs_confirmation(registry, plan):
        # lab rule: reading state is unrestricted, so a draft registry allows read-only plans
        problems.append(
            "the lab registry is an unverified draft (verified_by is empty): on real devices "
            "only read-only plans (read_status) run until a person checks it on the bench"
        )
    for step in plan.steps:
        key = (step.device_id, step.operation)
        if key not in HANDLERS and registry.operation(step) is not None:
            problems.append(f"{step.describe()}: this executor cannot run it yet")
    if any(s.device_id == GENERATOR and s.operation == GO_TO_VOLTAGE for s in plan.steps):
        try:
            VoltageRule.from_registry(registry)
        except (KeyError, TypeError) as exc:
            problems.append(f"the registry lacks a setting of the voltage rule: {exc!r}")
    captures = sum(1 for s in plan.steps if s.operation == "capture")
    if plan.detectors is None and captures > max_full_frames:
        problems.append(
            f"the plan captures {captures} frames without detector windows: at most "
            f"{max_full_frames} full frames are stored, give detector windows for more"
        )
    if any(s.device_id == "lab_slm" for s in plan.steps):
        blocked = session.slm_blocked()
        if blocked:
            problems.append(f"the SLM needs a reboot first: {session.flag_path} ({blocked})")
    for step in (s for s in plan.steps if s.device_id == "lab_slm" and "mask" in s.arrays):
        try:
            dtype, shape = _mask_header(plan, step.arrays["mask"])
        except (OSError, ValueError) as exc:
            problems.append(f"{step.describe()}: cannot read the mask: {exc}")
            continue
        if dtype != np.uint8 or len(shape) != 2:
            problems.append(
                f"{step.describe()}: mask must be a 2-D uint8 array, got {dtype} {shape}"
            )
    return problems


def _mask_header(plan: Plan, ref: str) -> tuple[Any, tuple[int, ...]]:
    """dtype and shape from the .npy header only (memory map): no full read of every mask."""
    header = np.load(plan.directory / ref, mmap_mode="r", allow_pickle=False)
    dtype, shape = header.dtype, tuple(header.shape)
    del header  # releases the file (Windows keeps mapped files locked)
    return dtype, shape


def _open_devices(ctx: StepContext) -> None:
    """Open every device the plan needs before the first step changes anything."""
    used = {s.device_id for s in ctx.plan.steps}
    session = ctx.session
    if "lab_generator" in used:
        session.get_generator()
    if "lab_camera" in used:
        session.get_camera(ctx.plan.directory)
    if "lab_laser" in used:
        session.get_laser()
    if "lab_slm" in used:
        slm_shape = session.get_slm().shape()
        for step in ctx.plan.steps:
            if "mask" in step.arrays:
                dtype, shape = _mask_header(ctx.plan, step.arrays["mask"])
                _check_mask(dtype, shape, slm_shape, step.arrays["mask"])


def _finish(
    result: Result, plan_dir: Path, status: str, registration: Optional[Registration]
) -> Result:
    result.status = status
    result.write(plan_dir)
    if registration:
        registration.save(status, final=True)
    return result


def execute_plan(
    session: Session,
    registry: Registry,
    plan_dir: Path,
    *,
    devices: str,
    read: Callable[[str], str],
    out: TextIO,
    dry_run: bool = False,
    close_after: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    registration: Optional[Registration] = None,
) -> Result:
    """Run one plan folder; always leaves result.json in it (Ctrl+C is re-raised after)."""
    started = now_iso()
    try:
        plan = load_plan(plan_dir)
    except PlanError as exc:
        result = Result(plan_dir.name, plan_dir.name, devices, dry_run, started)
        result.errors.append(str(exc))
        return _finish(result, plan_dir, REJECTED, registration)

    result = Result(plan.run_id, plan.batch_id, devices, dry_run, started)
    result.steps = [StepResult(s.index, s.step_id, s.device_id, s.operation) for s in plan.steps]
    problems = check_plan(registry, plan)
    if not problems:
        limit = len(MASK_ZONES) * FRAMES_PER_MASK if registration else MAX_FULL_FRAMES
        problems = _executor_checks(registry, plan, session, devices, limit)
    recorder: Optional[CaptureRecorder] = None
    if not problems:
        try:
            recorder = CaptureRecorder(plan)
        except (RecordError, OSError, ValueError) as exc:
            problems = [f"detectors: {exc}"]
    if problems or recorder is None:
        result.errors.extend(problems)
        out.write("План отклонён, приборы не тронуты:\n" + "".join(f"  - {p}\n" for p in problems))
        return _finish(result, plan_dir, REJECTED, registration)

    if dry_run:
        print_dry_run(registry, plan, out)
        for step_result in result.steps:
            step_result.status = STEP_DRY_RUN
        return _finish(result, plan_dir, DRY_RUN, registration)

    ctx = StepContext(session, registry, plan, recorder, sleep, out, registration)
    summary = None
    if registration:
        try:
            with ctx.stage("initial_generator_readback"):
                summary = registration.describe(registry, plan, session.get_generator().status())
            registration.save("AWAITING_CONFIRMATION")
        except (Exception, KeyboardInterrupt) as exc:
            reason = f"initial generator readback: {type(exc).__name__}: {exc}"
            result.errors.append(reason)
            out.write(reason + "\n")
            result.shutdown = session.close(reason, emergency=False)  # no writes before yes
            _finish(result, plan_dir, FAILED, registration)
            if isinstance(exc, KeyboardInterrupt):
                raise
            return result

    if needs_confirmation(registry, plan):
        result.operator_asked = True
        try:
            with ctx.stage("operator_confirmation"):
                answer = ask(registry, plan, read, out, summary)
        except KeyboardInterrupt:  # Ctrl+C at the question: a "no", then stop the executor
            result.operator_answered_at = now_iso()
            result.errors.append("interrupted by the operator (Ctrl+C) at the confirmation")
            if registration:
                result.shutdown = session.close("confirmation interrupted", emergency=False)
            _finish(result, plan_dir, DECLINED, registration)
            raise
        result.operator_answer = answer
        result.operator_answered_at = now_iso()
        if not confirmed(answer):
            if registration:
                result.shutdown = session.close("declined", emergency=False)
            out.write("План отменён оператором.\n")
            return _finish(result, plan_dir, DECLINED, registration)

    log = CommandLog(plan_dir)
    done = 0
    current: Optional[StepResult] = None
    status = SUCCESS
    try:
        if registration:
            with ctx.stage("confirm_generator_branch"):
                registration.check_reviewed_branch(registry, session.get_generator().status())
            registration.save("RUNNING")
        with ctx.stage("open_devices"):
            _open_devices(ctx)
        for step, step_result in zip(plan.steps, result.steps):
            current = step_result
            step_result.started_at = now_iso()
            log.write(step, "start", monotonic())
            values = registry.resolved(step)
            with ctx.stage(step.step_id):
                step_result.measurements = HANDLERS[(step.device_id, step.operation)](
                    ctx, step, values
                )
            step_result.status = DONE
            step_result.finished_at = now_iso()
            if registration:
                registration.save("RUNNING")
            log.write(step, "end", monotonic(), status=ctx.take_status())
            done += 1
            current = None
    except KeyboardInterrupt:
        _fail(result, current, log, plan, "interrupted by the operator (Ctrl+C)")
        with ctx.stage("emergency_shutdown"):
            result.shutdown = session.close("Ctrl+C", emergency=True)
        result.windows, result.full_frame = ctx.recorder.finish(), ctx.recorder.full_frame
        _captures(result, plan_dir)
        _finish(result, plan_dir, PARTIAL if done else FAILED, registration)
        raise
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        _fail(result, current, log, plan, reason)
        with ctx.stage("emergency_shutdown"):
            result.shutdown = session.close(f"error: {reason}", emergency=True)
        status = PARTIAL if done else FAILED
    else:
        if close_after:
            with ctx.stage("close_devices"):
                result.shutdown = session.close("end of run", emergency=False)
    result.windows, result.full_frame = ctx.recorder.finish(), ctx.recorder.full_frame
    _captures(result, plan_dir)
    return _finish(result, plan_dir, status, registration)


def _fail(
    result: Result, current: Optional[StepResult], log: CommandLog, plan: Plan, reason: str
) -> None:
    if current is None:  # failed while opening devices: no step ran
        result.errors.append(reason)
        return
    current.status = STEP_FAILED
    current.error = reason
    current.finished_at = now_iso()
    log.write(plan.steps[current.index], "error", monotonic(), reason)
    for later in result.steps[current.index + 1 :]:
        later.status = SKIPPED


def _captures(result: Result, plan_dir: Path) -> None:
    if (plan_dir / "captures.jsonl").exists():
        result.captures = "captures.jsonl"
