"""The lab's voltage rule: branches from the readback, the lowering sequence, odd readbacks."""

import io
import json
from pathlib import Path
from typing import Any

import pytest

from conftest import PlanFactory
from lab_executor.devices.fake import FakeBench, FakeGenerator
from lab_executor.limits import load_registry
from lab_executor.plan import load_plan
from lab_executor.result import FAILED, PARTIAL, SUCCESS
from lab_executor.runner import execute_plan
from lab_executor.session import Session
from lab_executor.summary import summarize
from lab_executor.voltage import (
    DOWN,
    FROM_OFF,
    UNCHANGED,
    UP,
    VoltageRule,
    VoltageRuleError,
    go_to_voltage,
    predict_branches,
)

RULE = VoltageRule.from_registry(load_registry())


def _go(bench: FakeBench, target: float, dwell: float = 120.0) -> tuple[str, list[float]]:
    sleeps: list[float] = []
    branch, _ = go_to_voltage(FakeGenerator(bench), RULE, target, 7000.0, dwell, sleeps.append)
    return branch, sleeps


def _on(amplitude: float, frequency: float = 7000.0) -> FakeBench:
    return FakeBench(ch1_on=True, amplitude_vpp=amplitude, frequency_hz=frequency)


def test_the_rule_comes_from_the_registry() -> None:
    assert (RULE.min_vpp, RULE.max_vpp, RULE.min_hz, RULE.max_hz) == (0.1, 15.0, 7000.0, 7000.0)
    assert (RULE.off_s, RULE.floor_vpp, RULE.floor_s) == (60.0, 0.01, 30.0)
    assert (RULE.tolerance_vpp, RULE.tolerance_hz) == (0.002, 1.0)


def test_from_an_off_output_the_voltage_is_set_directly() -> None:
    bench = FakeBench(amplitude_vpp=8.0)  # CH1 off: the programmed 8 Vpp does not matter
    assert _go(bench, 3.0) == (FROM_OFF, [120.0])
    assert bench.journal == ["generator.status", "generator.set_voltage(3.0, 7000.0)"]
    assert bench.ch1_on and bench.amplitude_vpp == 3.0


def test_upwards_the_voltage_is_set_directly() -> None:
    bench = _on(3.0)
    assert _go(bench, 5.0, dwell=30.0) == (UP, [30.0])
    assert bench.journal == ["generator.status", "generator.set_voltage(5.0, 7000.0)"]


def test_downwards_through_off_and_the_floor() -> None:
    bench = _on(15.0)
    assert _go(bench, 3.0) == (DOWN, [60.0, 30.0, 120.0])
    assert bench.journal == [
        "generator.status",
        "generator.set_output(False)",
        "generator.set_voltage(0.01, 7000.0)",
        "generator.set_voltage(3.0, 7000.0)",
    ]
    assert bench.ch1_on and bench.amplitude_vpp == 3.0


def test_the_same_voltage_sends_nothing_and_waits_nothing() -> None:
    bench = _on(3.001)  # within the readback tolerance of 0.002 Vpp
    assert _go(bench, 3.0) == (UNCHANGED, [])
    assert bench.journal == ["generator.status"]


def test_the_branch_comes_from_the_readback_not_from_memory() -> None:
    bench = FakeBench()
    assert _go(bench, 5.0)[0] == FROM_OFF
    bench.amplitude_vpp = 8.0  # someone turned the knob between the steps
    assert _go(bench, 6.0)[0] == DOWN  # from memory (5 Vpp) it would have been UP


@pytest.mark.parametrize(
    ("bench", "message"),
    [
        (_on(0.0), "amplitude 0.0 Vpp outside 0.1-15.0 Vpp"),
        (_on(0.01), "amplitude 0.01 Vpp outside"),  # a lowering left half-way
        (_on(15.01), "amplitude 15.01 Vpp outside"),
        (_on(3.0, frequency=20000.0), "frequency 20000.0 Hz, allowed 7000.0-7000.0 Hz"),
    ],
)
def test_an_odd_readback_is_an_error_not_a_guess(bench: FakeBench, message: str) -> None:
    with pytest.raises(VoltageRuleError, match="state is unknown") as error:
        _go(bench, 3.0)
    assert message in str(error.value)
    assert bench.journal == ["generator.status"]  # no command reached the generator


def test_a_readback_without_an_output_state_is_an_error() -> None:
    class NoState(FakeGenerator):
        def status(self) -> Any:
            return {"amplitude_vpp": 3.0, "frequency_hz": 7000.0}

    with pytest.raises(VoltageRuleError, match="ch1_on=None"):
        go_to_voltage(NoState(FakeBench()), RULE, 3.0, 7000.0, 0.0, lambda s: None)


def test_branches_the_plan_itself_tells() -> None:
    def go(v: float) -> tuple[str, dict[str, Any]]:
        return ("go_to_voltage", {"amplitude": v})

    steps = [go(4.0), ("output_off", {}), go(3.0), go(5.0), go(2.0), go(2.001)]
    steps.insert(2, ("read_status", {}))
    assert predict_branches(RULE, steps) == [None, None, None, FROM_OFF, UP, DOWN, UNCHANGED]
    assert RULE.waits(None, 120.0) == RULE.waits(DOWN, 120.0) == 210.0  # unknown: worst case
    assert RULE.waits(UP, 120.0) == 120.0 and RULE.waits(UNCHANGED, 120.0) == 0.0


# --- inside a plan ---------------------------------------------------------------------------


def _voltage_plan(plan_dir: PlanFactory, *amplitudes: float) -> Path:
    steps = [
        {
            "index": i,
            "step_id": f"v{i}",
            "device_id": "lab_generator",
            "operation": "go_to_voltage",
            "parameters": {"amplitude": {"value": a, "unit": "Vpp"}},
            "arrays": {},
        }
        for i, a in enumerate(amplitudes)
    ]
    return plan_dir(steps=steps, detectors=None)


def _run(tmp_path: Path, bench: FakeBench, folder: Path, sleep: Any = None) -> dict[str, Any]:
    out = io.StringIO()
    session = Session(bench.factories(), tmp_path / "state", out)
    execute_plan(
        session,
        load_registry(),
        folder,
        devices="fake",
        read=lambda prompt: "yes",
        out=out,
        sleep=sleep or (lambda s: None),
    )
    data: dict[str, Any] = json.loads((folder / "result.json").read_text("utf-8"))
    data["console"] = out.getvalue()
    return data


def test_the_branch_goes_to_the_result_and_the_command_log(
    tmp_path: Path, plan_dir: PlanFactory
) -> None:
    folder = _voltage_plan(plan_dir, 3.0)
    result = _run(tmp_path, _on(5.0), folder)
    assert result["status"] == SUCCESS
    names = {m["name"]: m["value"] for m in result["steps"][0]["measurements"]}
    assert names["branch_down"] == 1.0 and names["amplitude_before"] == 5.0
    assert "branch='down'" in result["console"]
    end = json.loads((folder / "commands.jsonl").read_text().splitlines()[-1])
    assert end["status"]["branch"] == "down" and end["status"]["before_amplitude_vpp"] == 5.0


def test_an_odd_readback_fails_the_step_and_shuts_down(
    tmp_path: Path, plan_dir: PlanFactory
) -> None:
    bench = _on(0.0)
    result = _run(tmp_path, bench, _voltage_plan(plan_dir, 3.0))
    assert result["status"] == FAILED
    assert "state is unknown" in result["steps"][0]["error"]
    assert "generator.set_voltage(3.0, 7000.0)" not in bench.journal
    assert result["shutdown"]["actions"]["generator_outputs_off"].startswith("done")


def test_ctrl_c_during_the_lowering_pause_switches_everything_off(
    tmp_path: Path, plan_dir: PlanFactory
) -> None:
    def sleep(seconds: float) -> None:
        if seconds == 60.0:
            raise KeyboardInterrupt

    bench = _on(5.0)
    folder = _voltage_plan(plan_dir, 4.0, 3.0)  # 4 V: down (60 s pause), then 3 V
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, bench, folder, sleep)
    result = json.loads((folder / "result.json").read_text("utf-8"))
    assert result["status"] == FAILED and result["steps"][1]["status"] == "skipped"
    assert "generator.outputs_off" in bench.journal
    assert not bench.ch1_on and not bench.ch2_on


def test_the_summary_shows_both_branches_when_only_the_readback_decides(
    plan_dir: PlanFactory,
) -> None:
    text = summarize(load_registry(), load_plan(_voltage_plan(plan_dir, 3.0, 5.0)))
    assert (
        "3.0 Vpp [по readback: если ниже текущего — OFF 1 мин 0 с -> 0.01 Vpp 30 с -> 3.0 Vpp; "
        "иначе сразу], ждать 2 мин 0 с -> повышение: 5.0 Vpp, ждать 2 мин 0 с"
    ) in text
    assert "Выдержки по плану: до 5 мин 30 с" in text  # 60 + 30 + 120 for the unknown, + 120


def test_partial_status_when_an_earlier_voltage_step_finished(
    tmp_path: Path, plan_dir: PlanFactory
) -> None:
    bench = FakeBench()
    folder = _voltage_plan(plan_dir, 3.0, 2.0)

    def sleep(seconds: float) -> None:
        if seconds == 30.0:  # the 0.01 Vpp floor of the second step
            raise RuntimeError("generator lost during the floor wait")

    result = _run(tmp_path, bench, folder, sleep)
    assert result["status"] == PARTIAL
    assert result["steps"][0]["status"] == "done" and result["steps"][1]["status"] == "failed"
