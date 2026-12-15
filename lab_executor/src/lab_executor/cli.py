"""Command line: ``run`` one plan folder, or ``serve`` a queue folder for a whole experiment.

    python -m lab_executor run PLAN_DIR [--dry-run] [--devices real|fake]
    python -m lab_executor serve QUEUE_DIR [--devices real|fake] [--poll S]
    python -m lab_executor doctor
    python -m lab_executor check generator|laser|camera|frame|slm|mask|floor [--dry-run]
    python -m lab_executor check registration --vpp 15 --return-vpp 0.5

``doctor`` checks the PC (Python, packages, SDK files, VISA and COM lists, registry,
state folder) and opens no device. ``check`` writes one small plan for a step-by-step
bench check (checks.py) into ``<state>/checks/`` and runs it exactly like ``run``.

``run`` opens a session for one plan and closes it at the end. ``serve`` keeps one session
(one SLM SDK session) across batches: the experimental system puts each batch into the
queue as ``<batch>.tmp/`` and renames it to ``<batch>/`` when complete; the executor runs
folders that have no ``result.json`` yet, in name order. ``QUEUE_DIR/STOP`` ends the
session, Ctrl+C too. ``QUEUE_DIR/executor.json`` is the heartbeat (state, time, batch).

After an emergency shutdown (a step failed, Ctrl+C, an SLM failure) ``serve`` does not open
the devices again by itself: it writes the result, tells the operator and ends. The next
session is started by the operator, so the SLM SDK is never re-initialised automatically
after a failure.

Real devices need an operator at this console: stdin must be a terminal (TTY).
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Callable, Optional, TextIO

from lab_executor import __version__
from lab_executor.checks import CHECKS, write_check_plan
from lab_executor.devices.base import DeviceFactories
from lab_executor.doctor import print_table, run_checks
from lab_executor.fsutil import write_json_atomic
from lab_executor.limits import DEFAULT_REGISTRY, Registry, RegistryFileError, load_registry
from lab_executor.lock import ExecutorLock, LockBusy
from lab_executor.registration import Registration
from lab_executor.voltage import VoltageRule
from lab_executor.result import (
    DECLINED,
    DRY_RUN,
    REJECTED,
    RESULT_FILE,
    SUCCESS,
    Result,
    now_iso,
)
from lab_executor.runner import execute_plan
from lab_executor.session import Session

DEFAULT_STATE_DIR = Path(__file__).resolve().parents[2] / "state"
HEARTBEAT_FILE = "executor.json"
STOP_FILE = "STOP"
TMP_SUFFIX = ".tmp"
HEARTBEAT_S = 5.0  # idle heartbeat at most this often (fewer writes for the antivirus)

Read = Callable[[str], str]

# exit codes (the experimental system reads them; result.json has the details)
EXIT_OK = 0  # SUCCESS or DRY_RUN; serve: stopped by STOP
EXIT_FAILED = 1  # a step failed: emergency shutdown done
EXIT_USAGE = 2  # argparse
EXIT_REJECTED = 3  # the plan failed its checks: no device touched
EXIT_DECLINED = 4  # the operator did not confirm: no device touched
EXIT_SETUP = 5  # cannot start: registry file, lock, no terminal for real devices
EXIT_SLM_REBOOT = 6  # the SLM needs a PC reboot (flag written): see the README
EXIT_INTERRUPTED = 130  # Ctrl+C
EXIT_DOCTOR_FAILED = 1  # doctor: some check failed (see the table)

_STATUS_EXIT = {
    SUCCESS: EXIT_OK,
    DRY_RUN: EXIT_OK,
    REJECTED: EXIT_REJECTED,
    DECLINED: EXIT_DECLINED,
}


def make_factories(
    devices: str, registry: Registry, *, bench_geometry: bool = False
) -> DeviceFactories:
    """Real drivers or the in-memory fakes (tests replace this function)."""
    if devices == "real":
        from lab_executor.devices.real import real_factories

        return real_factories(registry)
    from lab_executor.devices.fake import FakeBench

    if bench_geometry:
        slm = registry.devices["lab_slm"].driver
        return FakeBench(slm_shape=(int(slm["height_px"]), int(slm["width_px"]))).factories()
    return FakeBench().factories()


def hard_exit(code: int) -> None:
    """End now, without waiting for the SLM thread stuck in the SDK (tests replace this)."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lab_executor", description="Run device plans on the lab PC."
    )
    parser.add_argument("--version", action="version", version=f"lab_executor {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    def common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--devices", choices=("real", "fake"), default="real")
        sub.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
        sub.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)

    run = commands.add_parser("run", help="run one plan folder, then close the devices")
    run.add_argument("plan_dir", type=Path)
    run.add_argument("--dry-run", action="store_true", help="print the commands, touch nothing")
    common(run)
    serve = commands.add_parser("serve", help="run the batches of a queue folder, one session")
    serve.add_argument("queue_dir", type=Path)
    serve.add_argument("--poll", type=float, default=0.5, help="seconds between queue checks")
    common(serve)
    check = commands.add_parser("check", help="one small plan for a bench check, run like run")
    check.add_argument("what", choices=CHECKS)
    check.add_argument("--vpp", type=float, help="registration target amplitude in generator Vpp")
    check.add_argument(
        "--return-vpp", type=float, help="registration final amplitude in generator Vpp"
    )
    check.add_argument("--dry-run", action="store_true", help="print the commands, touch nothing")
    common(check)
    doctor = commands.add_parser("doctor", help="check this PC; opens no device")
    doctor.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    doctor.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    return parser


def _doctor(args: argparse.Namespace, out: TextIO) -> int:
    registry: Optional[Registry] = None
    error: Optional[str] = None
    try:
        registry = load_registry(args.registry)
    except RegistryFileError as exc:
        error = str(exc)
    results = run_checks(registry, error, args.state_dir)
    print_table(results, out)
    return EXIT_OK if all(r.ok for r in results) else EXIT_DOCTOR_FAILED


def _slm_reboot_needed(session: Session) -> bool:
    """This session's SLM hung or failed to close (the flag is written)."""
    return session.must_exit or (session.slm is not None and session.slm_blocked() is not None)


def _exit_code(result: Result, session: Session) -> int:
    if _slm_reboot_needed(session):
        return EXIT_SLM_REBOOT
    return _STATUS_EXIT.get(result.status, EXIT_FAILED)


def _safe_close(session: Session, reason: str, *, emergency: bool) -> None:
    if session.opened and not session.closed:
        session.close(reason, emergency=emergency)


# --- run ------------------------------------------------------------------------------------


def _run(
    args: argparse.Namespace,
    session: Session,
    registry: Registry,
    read: Read,
    out: TextIO,
    sleep: Callable[[float], None],
) -> int:
    try:
        result = execute_plan(
            session,
            registry,
            args.plan_dir,
            devices=args.devices,
            read=read,
            out=out,
            dry_run=args.dry_run,
            close_after=True,
            sleep=sleep,
            registration=(
                Registration(args.plan_dir)
                if getattr(args, "what", None) == "registration"
                else None
            ),
        )
    except BaseException as exc:  # unexpected error or Ctrl+C: nothing stays open
        _safe_close(session, f"{type(exc).__name__}: {exc}", emergency=True)
        raise
    _safe_close(session, "end of run", emergency=False)  # normally closed by the runner
    out.write(f"Результат: {result.status} -> {args.plan_dir / RESULT_FILE}\n")
    return _exit_code(result, session)


# --- serve ----------------------------------------------------------------------------------


def pending_batches(queue_dir: Path) -> list[Path]:
    """Complete batch folders without a result, in name order (``*.tmp`` are being written)."""
    return sorted(
        p
        for p in queue_dir.iterdir()
        if p.is_dir()
        and not p.name.startswith(".")
        and not p.name.endswith(TMP_SUFFIX)
        and not (p / RESULT_FILE).exists()
    )


class Heartbeat:
    """executor.json: written on every change of state, and every HEARTBEAT_S while idle."""

    def __init__(self, queue_dir: Path, devices: str) -> None:
        self.path = queue_dir / HEARTBEAT_FILE
        self.base = {
            "pid": os.getpid(),
            "version": __version__,
            "devices": devices,
            "started_at": now_iso(),
        }
        self.last: Optional[tuple[str, Optional[str]]] = None
        self.last_t = 0.0

    def beat(self, state: str, batch: Optional[str] = None, detail: Optional[str] = None) -> None:
        now = time.monotonic()
        if (state, batch) == self.last and now - self.last_t < HEARTBEAT_S:
            return
        data = {**self.base, "state": state, "batch": batch, "detail": detail, "at": now_iso()}
        write_json_atomic(self.path, data)
        self.last, self.last_t = (state, batch), now


def _serve(
    args: argparse.Namespace,
    session: Session,
    registry: Registry,
    read: Read,
    out: TextIO,
    sleep: Callable[[float], None],
) -> int:
    queue: Path = args.queue_dir
    queue.mkdir(parents=True, exist_ok=True)
    stop = queue / STOP_FILE
    if stop.exists():  # left by an earlier session: not a request to this one
        out.write(f"Удаляю старый {stop} от прошлой сессии.\n")
        stop.unlink()
    heartbeat = Heartbeat(queue, args.devices)
    out.write(f"Жду батчи в {queue} (остановка: файл {STOP_FILE} или Ctrl+C).\n")
    out.flush()
    batch: Optional[str] = None
    try:
        while True:
            if stop.exists():
                _safe_close(session, "STOP file", emergency=False)
                stop.unlink()
                heartbeat.beat("stopped", detail="STOP file")
                out.write("Сессия завершена по файлу STOP.\n")
                return EXIT_OK
            folders = pending_batches(queue)
            if not folders:
                heartbeat.beat("idle")
                sleep(args.poll)
                continue
            folder = folders[0]
            batch = folder.name
            heartbeat.beat("running", batch)
            out.write(f"\n=== Батч {batch} ===\n")
            result = execute_plan(
                session, registry, folder, devices=args.devices, read=read, out=out, sleep=sleep
            )
            out.write(f"Результат: {result.status} -> {folder / RESULT_FILE}\n")
            batch = None
            if session.closed:  # an emergency shutdown ran: never reopen by ourselves
                code = _exit_code(result, session)
                heartbeat.beat("stopped", folder.name, f"emergency shutdown: {result.status}")
                out.write(
                    "Аварийное завершение сессии: приборы не открываются заново автоматически.\n"
                    "Разберитесь с причиной (см. result.json выше), затем запустите serve "
                    "вручную.\n"
                )
                return code
    except KeyboardInterrupt:
        _safe_close(session, "Ctrl+C", emergency=True)
        heartbeat.beat("stopped", batch, "Ctrl+C")
        out.write("Остановлено оператором (Ctrl+C).\n")
        return EXIT_SLM_REBOOT if _slm_reboot_needed(session) else EXIT_INTERRUPTED
    finally:
        _safe_close(session, "serve ended by an error", emergency=True)


# --- entry ----------------------------------------------------------------------------------


def main(
    argv: Optional[list[str]] = None,
    *,
    stdin: Optional[TextIO] = None,
    out: Optional[TextIO] = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    args = _parser().parse_args(argv)
    stdin = stdin if stdin is not None else sys.stdin
    out = out if out is not None else sys.stdout
    if args.command == "doctor":  # no registry needed, no lock, no session, no device
        return _doctor(args, out)

    def read(prompt: str) -> str:
        out.write(prompt)
        out.flush()
        line = stdin.readline()
        if not line:
            raise EOFError
        return line

    try:
        registry = load_registry(args.registry)
    except RegistryFileError as exc:
        out.write(f"Не могу прочитать реестр: {exc}\n")
        return EXIT_SETUP
    if args.devices == "real" and not getattr(args, "dry_run", False) and not stdin.isatty():
        out.write(
            "Реальные приборы: нужен оператор у этой консоли (stdin должен быть терминалом). "
            "Запустите executor из консоли Anaconda с myenv, открытой от имени "
            "администратора, без перенаправления ввода.\n"
        )
        return EXIT_SETUP

    slm_driver = registry.devices.get("lab_slm")
    registration = getattr(args, "what", None) == "registration"
    if args.command == "check":
        if not registration and (args.vpp is not None or args.return_vpp is not None):
            out.write("--vpp and --return-vpp apply only to check registration.\n")
            return EXIT_USAGE
        args.vpp = 15.0 if args.vpp is None else args.vpp
        args.return_vpp = 0.5 if args.return_vpp is None else args.return_vpp
        if registration:
            rule = VoltageRule.from_registry(registry)
            if not (
                rule.min_vpp <= args.return_vpp < args.vpp <= rule.max_vpp
                and args.vpp - args.return_vpp > rule.tolerance_vpp
            ):
                out.write(
                    "Registration requires two distinct in-range voltages with a lowering return.\n"
                )
                return EXIT_REJECTED
    open_timeout = float(slm_driver.driver.get("open_timeout_s", 60.0)) if slm_driver else 60.0
    factories = (
        make_factories(args.devices, registry, bench_geometry=True)
        if registration and args.devices == "fake"
        else make_factories(args.devices, registry)
    )
    session = Session(factories, args.state_dir, out, slm_open_timeout_s=open_timeout)
    if args.command == "check":
        args.plan_dir = write_check_plan(
            args.what, registry, args.state_dir, args.vpp, args.return_vpp
        )
        out.write(f"План проверки «{args.what}»: {args.plan_dir}\n")
    try:
        with ExecutorLock(args.state_dir):
            if args.command in ("run", "check"):
                code = _run(args, session, registry, read, out, sleep)
            else:
                code = _serve(args, session, registry, read, out, sleep)
    except LockBusy as exc:
        out.write(f"{exc}\n")
        return EXIT_SETUP
    except KeyboardInterrupt:
        code = EXIT_SLM_REBOOT if _slm_reboot_needed(session) else EXIT_INTERRUPTED
    if session.must_exit:  # a thread is stuck in the SLM SDK: the interpreter would wait forever
        hard_exit(code)
    return code
