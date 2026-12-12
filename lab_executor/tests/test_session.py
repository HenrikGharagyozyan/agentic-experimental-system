"""Session: lazy single open, one SLM thread, safe shutdown, the reboot flag, the lock."""

import io
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from lab_executor.devices.fake import FakeBench
from lab_executor.lock import ExecutorLock, LockBusy
from lab_executor.session import SLM_FLAG, Session, SessionError, SlmNeedsReboot


def _session(bench: FakeBench, state: Path, **kwargs: float) -> Session:
    return Session(bench.factories(), state, io.StringIO(), **kwargs)


def _open_all(session: Session) -> None:
    session.get_generator().set_voltage(3.0, 7000.0)
    session.get_camera()
    session.get_slm()
    session.get_laser()


def test_devices_open_once_and_only_when_needed(tmp_path: Path) -> None:
    bench = FakeBench()
    session = _session(bench, tmp_path)
    assert bench.journal == []
    slm = session.get_slm()
    assert session.get_slm() is slm
    for _ in range(3):
        slm.show(np.zeros(bench.slm_shape, dtype=np.uint8))
    assert bench.calls("slm.") == ["slm.open", "slm.show", "slm.show", "slm.show"]
    session.close("end", emergency=False)


def test_every_slm_call_runs_on_one_thread(tmp_path: Path) -> None:
    bench = FakeBench()
    threads: list[str] = []
    original = bench.call

    def record(name: str) -> None:
        if name.startswith("slm."):
            threads.append(threading.current_thread().name)
        original(name)

    bench.call = record  # type: ignore[method-assign]
    session = _session(bench, tmp_path)
    session.get_slm().show(np.zeros(bench.slm_shape, dtype=np.uint8))
    session.close("end", emergency=False)
    assert len(threads) == 3 and len(set(threads)) == 1
    assert threads[0] != threading.current_thread().name


def test_shutdown_order_and_both_outputs_off(tmp_path: Path) -> None:
    bench = FakeBench()
    session = _session(bench, tmp_path)
    _open_all(session)
    bench.journal.clear()
    record = session.close("error", emergency=True)
    assert bench.journal == [
        "generator.outputs_off",
        "generator.close",
        "camera.close",
        "slm.close",
        "laser.close",  # the port only: no laser command
    ]
    assert not bench.ch1_on and not bench.ch2_on
    assert record["actions"]["generator_outputs_off"].startswith("done")
    assert record["operator_notice"] is None
    with pytest.raises(SessionError, match="closed"):
        session.get_camera()


def test_a_generator_only_read_keeps_its_outputs_at_a_normal_end(tmp_path: Path) -> None:
    bench = FakeBench(ch1_on=True)  # the lab left CH1 on: the cell has a history
    session = _session(bench, tmp_path)
    session.get_generator().status()
    record = session.close("end of run", emergency=False)
    assert bench.calls("generator.") == ["generator.open", "generator.status", "generator.close"]
    assert bench.ch1_on and bench.ch2_on
    assert record["actions"]["generator_outputs_off"].startswith("not touched")


def test_a_changed_generator_goes_off_at_a_normal_end_until_question_34(tmp_path: Path) -> None:
    bench = FakeBench()
    session = _session(bench, tmp_path)
    session.get_generator().set_voltage(3.0, 7000.0)
    record = session.close("end of run", emergency=False)
    assert "generator.outputs_off" in bench.journal and not bench.ch1_on
    assert "question 34" in record["actions"]["generator_outputs_off"]


def test_a_failed_generator_command_still_counts_as_a_change(tmp_path: Path) -> None:
    bench = FakeBench(ch1_on=True, fail={"generator.set_output(False)": OSError("VISA")})
    session = _session(bench, tmp_path)
    with pytest.raises(OSError):
        session.get_generator().set_output(False)
    session.close("end of run", emergency=False)
    assert "generator.outputs_off" in bench.journal


def test_an_emergency_switches_off_even_a_generator_only_read(tmp_path: Path) -> None:
    bench = FakeBench(ch1_on=True)
    session = _session(bench, tmp_path)
    session.get_generator().status()
    record = session.close("Ctrl+C", emergency=True)
    assert not bench.ch1_on and not bench.ch2_on
    assert record["actions"]["generator_outputs_off"].startswith("done")


def test_untouched_generator_is_not_opened_for_shutdown(tmp_path: Path) -> None:
    bench = FakeBench()
    session = _session(bench, tmp_path)
    session.get_camera()
    record = session.close("end", emergency=False)
    assert bench.calls("generator.") == []
    assert record["actions"]["generator_outputs_off"] == "not opened in this session"


def test_a_failing_action_does_not_skip_the_others(tmp_path: Path) -> None:
    bench = FakeBench(
        fail={
            "generator.outputs_off": RuntimeError("VISA timeout"),
            "camera.close": KeyboardInterrupt(),
        }
    )
    session = _session(bench, tmp_path)
    _open_all(session)
    record = session.close("error", emergency=True)
    assert record["actions"]["generator_outputs_off"].startswith("failed: RuntimeError")
    assert record["actions"]["camera_closed"].startswith("failed: KeyboardInterrupt")
    assert bench.calls("slm.close") == ["slm.close"] and bench.calls("laser.close")


def test_failed_slm_close_raises_the_reboot_flag(tmp_path: Path) -> None:
    bench = FakeBench(fail={"slm.close": RuntimeError("Delete_SDK returned 1")})
    session = _session(bench, tmp_path)
    session.get_slm()
    record = session.close("end", emergency=False)
    assert "перезагрузка ПК" in record["operator_notice"]
    flag = json.loads((tmp_path / SLM_FLAG).read_text(encoding="utf-8"))
    assert "Delete_SDK" in flag["reason"]
    assert "!!!" in session.out.getvalue()  # type: ignore[attr-defined]

    later = FakeBench()
    next_session = _session(later, tmp_path)
    with pytest.raises(SlmNeedsReboot, match="rebooted"):
        next_session.get_slm()
    assert later.journal == []  # the SDK is never touched again
    next_session.get_generator()  # other devices still work
    next_session.close("end", emergency=False)


def test_hanging_slm_open_times_out(tmp_path: Path) -> None:
    bench = FakeBench(slm_open_delay_s=0.5)
    session = _session(bench, tmp_path, slm_open_timeout_s=0.05)
    session.get_generator()
    with pytest.raises(SlmNeedsReboot, match="did not return within 0.05 s"):
        session.get_slm()
    assert session.must_exit
    assert (tmp_path / SLM_FLAG).exists()
    record = session.close("SLM hung", emergency=True)
    assert record["actions"]["slm_closed"].startswith("not attempted")
    assert bench.calls("slm.close") == []  # never call into a stuck SDK
    assert record["actions"]["generator_outputs_off"].startswith("done")


def test_second_executor_is_locked_out(tmp_path: Path) -> None:
    with ExecutorLock(tmp_path) as lock:
        assert json.loads(lock.path.read_text(encoding="utf-8"))["pid"] > 0
        with pytest.raises(LockBusy, match="another lab executor"):
            with ExecutorLock(tmp_path):
                pass
    assert not (tmp_path / "executor.lock").exists()
    with ExecutorLock(tmp_path):  # free again
        pass
