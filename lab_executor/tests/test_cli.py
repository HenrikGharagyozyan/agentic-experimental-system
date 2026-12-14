"""CLI: exit codes, the terminal rule for real devices, the lock, serve's queue and STOP."""

import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import pytest

from conftest import PlanFactory, example_steps
from lab_executor import cli
from lab_executor.devices.base import DeviceFactories
from lab_executor.devices.fake import FakeBench
from lab_executor.lock import LOCK_FILE
from lab_executor.session import SLM_FLAG, Session

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture
def bench(monkeypatch: pytest.MonkeyPatch) -> FakeBench:
    bench = FakeBench()

    def factories(devices: str, registry: Any) -> DeviceFactories:
        return bench.factories()

    monkeypatch.setattr(cli, "make_factories", factories)
    return bench


class Console:
    def __init__(self, tmp_path: Path) -> None:
        self.out = io.StringIO()
        self.state = tmp_path / "state"

    def __call__(
        self, *argv: str, answers: str = "yes\n", sleep: Callable[[float], None] = lambda s: None
    ) -> int:
        args = [*argv, "--devices", "fake", "--state-dir", str(self.state)]
        if "--devices" in argv:
            args = [*argv, "--state-dir", str(self.state)]
        return cli.main(args, stdin=io.StringIO(answers), out=self.out, sleep=sleep)


def _result(folder: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((folder / "result.json").read_text("utf-8"))
    return data


# --- run --------------------------------------------------------------------------------------


def test_run_succeeds_and_closes_everything(
    tmp_path: Path, plan_dir: PlanFactory, bench: FakeBench
) -> None:
    console, folder = Console(tmp_path), plan_dir()
    assert console("run", str(folder)) == cli.EXIT_OK
    result = _result(folder)
    assert result["status"] == "SUCCESS"
    assert result["shutdown"]["reason"] == "end of run"
    assert "slm.close" in bench.journal and "camera.close" in bench.journal
    assert bench.ch1_on and "generator.outputs_off" not in bench.journal  # question 34
    assert not (console.state / LOCK_FILE).exists()
    assert "Результат: SUCCESS" in console.out.getvalue()


def test_run_of_status_reads_never_switches_the_generator_off(
    tmp_path: Path, plan_dir: PlanFactory, bench: FakeBench
) -> None:
    bench.ch1_on = True  # CH1 on before we start: the cell's history must survive a read
    steps = [
        {**example_steps()[4], "index": 0, "device_id": "lab_generator"},
        {**example_steps()[4], "index": 1},
    ]
    folder = plan_dir(steps=steps)
    assert Console(tmp_path)("run", str(folder), answers="") == cli.EXIT_OK
    assert bench.ch1_on and bench.ch2_on
    assert "generator.outputs_off" not in bench.journal
    assert bench.calls("generator.") == ["generator.open", "generator.status", "generator.close"]
    result = _result(folder)
    assert not result["operator"]["asked"]
    assert result["shutdown"]["actions"]["generator_outputs_off"].startswith("not touched")


@pytest.mark.parametrize(
    ("extra", "answers", "code"),
    [
        (["--dry-run"], "", cli.EXIT_OK),
        ([], "no\n", cli.EXIT_DECLINED),
        ([], "", cli.EXIT_DECLINED),  # EOF: nobody answered
    ],
)
def test_run_exit_codes_without_touching_devices(
    tmp_path: Path,
    plan_dir: PlanFactory,
    bench: FakeBench,
    extra: list[str],
    answers: str,
    code: int,
) -> None:
    assert Console(tmp_path)("run", str(plan_dir()), *extra, answers=answers) == code
    assert bench.journal == []
    assert "Завершение сессии" not in Console(tmp_path).out.getvalue()


def test_rejected_plan_exit_code(tmp_path: Path, plan_dir: PlanFactory, bench: FakeBench) -> None:
    assert Console(tmp_path)("run", str(plan_dir(registry_sha256="0" * 64))) == cli.EXIT_REJECTED
    assert bench.journal == []


def test_a_failed_step_exit_code(tmp_path: Path, plan_dir: PlanFactory, bench: FakeBench) -> None:
    bench.fail["camera.capture"] = RuntimeError("frame timeout")
    folder = plan_dir()
    assert Console(tmp_path)("run", str(folder)) == cli.EXIT_FAILED
    assert _result(folder)["status"] == "PARTIAL"


def test_real_devices_need_a_terminal(tmp_path: Path, plan_dir: PlanFactory) -> None:
    console = Console(tmp_path)
    assert console("run", str(plan_dir()), "--devices", "real") == cli.EXIT_SETUP
    assert "терминалом" in console.out.getvalue()


def test_a_second_executor_is_refused(
    tmp_path: Path, plan_dir: PlanFactory, bench: FakeBench
) -> None:
    console = Console(tmp_path)
    console.state.mkdir()
    (console.state / LOCK_FILE).write_text('{"pid": 1}')
    assert console("run", str(plan_dir())) == cli.EXIT_SETUP
    assert "another lab executor" in console.out.getvalue()
    assert bench.journal == []


def test_a_missing_registry_is_a_setup_error(tmp_path: Path, plan_dir: PlanFactory) -> None:
    console = Console(tmp_path)
    code = console("run", str(plan_dir()), "--registry", str(tmp_path / "none.json"))
    assert code == cli.EXIT_SETUP


def test_a_hung_slm_ends_the_process_hard(
    tmp_path: Path, plan_dir: PlanFactory, bench: FakeBench, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench.slm_open_delay_s = 0.5

    def quick_session(factories: Any, state: Path, out: Any, **kwargs: float) -> Session:
        return Session(factories, state, out, slm_open_timeout_s=0.05)

    exits: list[int] = []
    monkeypatch.setattr(cli, "Session", quick_session)
    monkeypatch.setattr(cli, "hard_exit", exits.append)
    console, folder = Console(tmp_path), plan_dir()
    assert console("run", str(folder)) == cli.EXIT_SLM_REBOOT
    assert exits == [cli.EXIT_SLM_REBOOT]
    assert (console.state / SLM_FLAG).exists()
    assert _result(folder)["status"] == "FAILED"
    assert not (console.state / LOCK_FILE).exists()


def test_module_entry_point_runs_a_plan(tmp_path: Path, plan_dir: PlanFactory) -> None:
    steps = example_steps()
    for step in steps[:2]:  # no real 2 x 120 s dwells in a test
        step["parameters"]["dwell"]["value"] = 0.0
    folder = plan_dir(steps=steps)
    env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONIOENCODING": "utf-8"}
    done = subprocess.run(
        [sys.executable, "-m", "lab_executor", "run", str(folder), "--devices", "fake"]
        + ["--state-dir", str(tmp_path / "state")],
        input="yes\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=60,
    )
    assert done.returncode == cli.EXIT_OK, done.stdout + done.stderr
    assert _result(folder)["status"] == "SUCCESS"


# --- serve ------------------------------------------------------------------------------------


def _queue(tmp_path: Path, plan_dir: PlanFactory, *names: str) -> Path:
    queue = tmp_path / "queue"
    queue.mkdir(exist_ok=True)
    for name in names:
        shutil.move(str(plan_dir()), str(queue / name))
    return queue


POLL = 0.001  # serve's idle wait in these tests; dwells use the same sleep, with their seconds


def _stop_when_idle(queue: Path) -> Callable[[float], None]:
    def sleep(seconds: float) -> None:
        if seconds == POLL:
            (queue / cli.STOP_FILE).touch()

    return sleep


def test_pending_batches_skip_tmp_hidden_and_done(tmp_path: Path) -> None:
    for name in ("b2", "b1", "b3.tmp", ".hidden", "done"):
        (tmp_path / name).mkdir()
    (tmp_path / "done" / "result.json").write_text("{}")
    (tmp_path / "STOP").touch()
    assert [p.name for p in cli.pending_batches(tmp_path)] == ["b1", "b2"]


def test_serve_runs_batches_in_one_session_until_stop(
    tmp_path: Path, plan_dir: PlanFactory, bench: FakeBench
) -> None:
    queue = _queue(tmp_path, plan_dir, "b002", "b001", "b003.tmp")
    console = Console(tmp_path)
    code = console(
        "serve", str(queue), "--poll", str(POLL), answers="yes\nyes\n", sleep=_stop_when_idle(queue)
    )
    assert code == cli.EXIT_OK
    assert _result(queue / "b001")["status"] == "SUCCESS"
    assert _result(queue / "b002")["status"] == "SUCCESS"
    assert not (queue / "b003.tmp" / "result.json").exists()
    assert bench.calls("slm.open") == ["slm.open"]  # one SDK session for both batches
    assert bench.calls("slm.close") == ["slm.close"]
    assert not (queue / cli.STOP_FILE).exists()
    heartbeat = json.loads((queue / cli.HEARTBEAT_FILE).read_text("utf-8"))
    assert heartbeat["state"] == "stopped" and heartbeat["detail"] == "STOP file"
    assert not (console.state / LOCK_FILE).exists()


def test_serve_never_reopens_after_an_emergency(
    tmp_path: Path, plan_dir: PlanFactory, bench: FakeBench
) -> None:
    bench.fail["camera.capture"] = RuntimeError("frame timeout")
    queue = _queue(tmp_path, plan_dir, "b001", "b002")
    console = Console(tmp_path)
    code = console(
        "serve", str(queue), "--poll", str(POLL), answers="yes\nyes\n", sleep=_stop_when_idle(queue)
    )
    assert code == cli.EXIT_FAILED
    assert _result(queue / "b001")["status"] == "PARTIAL"
    assert not (queue / "b002" / "result.json").exists()  # left for the next session
    assert bench.calls("slm.open") == ["slm.open"] and not bench.ch1_on
    heartbeat = json.loads((queue / cli.HEARTBEAT_FILE).read_text("utf-8"))
    assert heartbeat["state"] == "stopped" and "emergency" in heartbeat["detail"]
    assert "запустите serve вручную" in console.out.getvalue()


def test_serve_keeps_going_after_a_declined_batch(
    tmp_path: Path, plan_dir: PlanFactory, bench: FakeBench
) -> None:
    queue = _queue(tmp_path, plan_dir, "b001", "b002")
    code = Console(tmp_path)(
        "serve", str(queue), "--poll", str(POLL), answers="no\nyes\n", sleep=_stop_when_idle(queue)
    )
    assert code == cli.EXIT_OK
    assert _result(queue / "b001")["status"] == "DECLINED"
    assert _result(queue / "b002")["status"] == "SUCCESS"


def test_ctrl_c_while_idle_closes_the_open_devices(
    tmp_path: Path, plan_dir: PlanFactory, bench: FakeBench
) -> None:
    queue = _queue(tmp_path, plan_dir, "b001")

    def interrupt(seconds: float) -> None:
        if seconds == POLL:  # after b001 is done, devices open
            raise KeyboardInterrupt

    code = Console(tmp_path)("serve", str(queue), "--poll", str(POLL), sleep=interrupt)
    assert code == cli.EXIT_INTERRUPTED
    assert _result(queue / "b001")["status"] == "SUCCESS"
    assert not bench.ch1_on and "slm.close" in bench.journal
    heartbeat = json.loads((queue / cli.HEARTBEAT_FILE).read_text("utf-8"))
    assert heartbeat["state"] == "stopped" and heartbeat["detail"] == "Ctrl+C"


def test_a_stale_stop_file_is_removed_at_start(
    tmp_path: Path, plan_dir: PlanFactory, bench: FakeBench
) -> None:
    queue = _queue(tmp_path, plan_dir, "b001")
    (queue / cli.STOP_FILE).touch()
    code = Console(tmp_path)("serve", str(queue), "--poll", str(POLL), sleep=_stop_when_idle(queue))
    assert code == cli.EXIT_OK
    assert _result(queue / "b001")["status"] == "SUCCESS"
