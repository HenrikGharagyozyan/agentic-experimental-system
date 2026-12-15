"""The lab's rule for changing the cell voltage (LAB_ANSWERS.md §8), over any Generator.

    CH1 off, or the target above the current amplitude:
        set the target (CH1 ON), wait dwell
    the target below the current amplitude:
        CH1 OFF, wait 60 s -> CH1 ON at 0.01 Vpp, wait 30 s -> the target, wait dwell
    CH1 on at the target already (within the readback tolerance):
        no command and no wait: the cell relaxes after a change, and there is none

The current state always comes from the generator's readback (``status()``), never from
memory: the front panel may have been used, an earlier session may have ended anyhow. A
readback that does not fit (CH1 on, but the amplitude outside the command range or a
frequency other than the fixed one) is an error: the device state is unknown, the rule is
never guessed. The step fails before any voltage command, and like every failed step it
ends in the emergency shutdown (CH1 and CH2 off); the operator checks the generator.

0.01 Vpp, 60 s and 30 s are fixed settings of the procedure in the registry (driver of
lab_generator), never command parameters.
"""

import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable, ContextManager, Optional

from lab_executor.devices.base import Generator, Status
from lab_executor.limits import Registry
from lab_executor.plan import Value

GENERATOR = "lab_generator"
GO_TO_VOLTAGE = "go_to_voltage"
OUTPUT_OFF = "output_off"

FROM_OFF = "from_off"
UP = "up"
DOWN = "down"
UNCHANGED = "unchanged"
BRANCHES = (FROM_OFF, UP, DOWN, UNCHANGED)


class VoltageRuleError(RuntimeError):
    """The generator's readback does not allow choosing a branch: its state is unknown."""


@dataclass(frozen=True)
class VoltageRule:
    min_vpp: float  # the command range of go_to_voltage.amplitude
    max_vpp: float
    min_hz: float  # the allowed frequency (fixed: min == max)
    max_hz: float
    tolerance_vpp: float  # readback tolerances of the driver
    tolerance_hz: float
    off_s: float  # lowering: CH1 OFF for this long
    floor_vpp: float  # lowering: then CH1 ON at this amplitude
    floor_s: float  # lowering: for this long

    @classmethod
    def from_registry(cls, registry: Registry) -> "VoltageRule":
        """Every value from the registry; a missing one raises (KeyError, TypeError, ...)."""
        device = registry.devices[GENERATOR]
        parameters = device.operations[GO_TO_VOLTAGE].parameters
        amplitude, frequency = parameters["amplitude"], parameters["frequency"]
        driver = device.driver

        def number(value: object) -> float:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"expected a number, got {value!r}")
            return float(value)

        return cls(
            min_vpp=number(amplitude.minimum),
            max_vpp=number(amplitude.maximum),
            min_hz=number(frequency.minimum),
            max_hz=number(frequency.maximum),
            tolerance_vpp=number(driver["readback_tolerance_vpp"]),
            tolerance_hz=number(driver["readback_tolerance_hz"]),
            off_s=number(driver["lowering_off_s"]),
            floor_vpp=number(driver["lowering_floor_vpp"]),
            floor_s=number(driver["lowering_floor_s"]),
        )

    def waits(self, branch: Optional[str], dwell_s: float) -> float:
        """Planned waiting time of one go_to_voltage; an unknown branch counts as DOWN."""
        if branch == UNCHANGED:
            return 0.0
        if branch in (DOWN, None):
            return self.off_s + self.floor_s + dwell_s
        return dwell_s


def _number(status: Status, key: str) -> float:
    value = status.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise VoltageRuleError(
            f"generator readback {key}={value!r} is not a number: the generator state is "
            "unknown, check it at the front panel; no voltage command was sent"
        )
    return float(value)


def choose_branch(rule: VoltageRule, before: Status, target_vpp: float) -> str:
    """The rule's branch for this readback; VoltageRuleError when the readback is odd."""
    ch1_on = before.get("ch1_on")
    if not isinstance(ch1_on, bool):
        raise VoltageRuleError(
            f"generator readback ch1_on={ch1_on!r} is not ON/OFF: the generator state is "
            "unknown, check it at the front panel; no voltage command was sent"
        )
    if not ch1_on:
        return FROM_OFF
    amplitude = _number(before, "amplitude_vpp")
    frequency = _number(before, "frequency_hz")
    odd = []
    if not rule.min_vpp - rule.tolerance_vpp <= amplitude <= rule.max_vpp + rule.tolerance_vpp:
        odd.append(f"amplitude {amplitude} Vpp outside {rule.min_vpp}-{rule.max_vpp} Vpp")
    if not rule.min_hz - rule.tolerance_hz <= frequency <= rule.max_hz + rule.tolerance_hz:
        odd.append(f"frequency {frequency} Hz, allowed {rule.min_hz}-{rule.max_hz} Hz")
    if odd:
        raise VoltageRuleError(
            f"CH1 is ON with {' and '.join(odd)}: the generator state is unknown, the rule "
            "cannot choose a branch; the operator checks the generator. No voltage command "
            "was sent"
        )
    if abs(target_vpp - amplitude) <= rule.tolerance_vpp:
        return UNCHANGED
    return UP if target_vpp > amplitude else DOWN


def go_to_voltage(
    generator: Generator,
    rule: VoltageRule,
    target_vpp: float,
    frequency_hz: float,
    dwell_s: float,
    sleep: Callable[[float], None],
    *,
    expected_branch: Optional[str] = None,
    stage: Callable[[str], ContextManager[None]] = lambda name: nullcontext(),
) -> tuple[str, Status]:
    """Apply the rule; returns the branch taken and the readback it was chosen from."""
    with stage("branch_readback"):
        before = generator.status()
        branch = choose_branch(rule, before, target_vpp)
        if expected_branch is not None and branch != expected_branch:
            raise VoltageRuleError(
                f"reviewed branch {expected_branch}, observed {branch}: {before}"
            )
    if branch == UNCHANGED:
        return branch, before
    if branch == DOWN:
        with stage("ch1_off"):
            generator.set_output(False)
        with stage("off_hold"):
            _wait(rule.off_s, sleep)
        with stage("set_floor"):
            generator.set_voltage(rule.floor_vpp, frequency_hz)
        with stage("floor_hold"):
            _wait(rule.floor_s, sleep)
    with stage("set_target"):
        generator.set_voltage(target_vpp, frequency_hz)
    with stage("target_hold"):
        _wait(dwell_s, sleep)
    return branch, before


def _wait(seconds: float, sleep: Callable[[float], None]) -> None:
    if seconds > 0:
        sleep(seconds)


def predict_branches(
    rule: VoltageRule, steps: "list[tuple[str, dict[str, Value]]]"
) -> list[Optional[str]]:
    """Branches of the generator steps as far as the plan itself tells them.

    ``steps``: (operation, resolved values) of the plan's generator steps in order. The
    first go_to_voltage depends on the generator's state before the plan: None (decided
    from the readback at run time). After it, every step follows from the previous one.
    One entry per step; None for steps that are not go_to_voltage.
    """
    state: Optional[float] = None  # None: unknown; -inf: CH1 off; else the amplitude
    out: list[Optional[str]] = []
    for operation, values in steps:
        if operation == OUTPUT_OFF:
            state = -math.inf
            out.append(None)
        elif operation == GO_TO_VOLTAGE:
            target = float(values["amplitude"])
            if state is None:
                out.append(None)
            elif state == -math.inf:
                out.append(FROM_OFF)
            elif abs(target - state) <= rule.tolerance_vpp:
                out.append(UNCHANGED)
            else:
                out.append(UP if target > state else DOWN)
            state = target
        else:
            out.append(None)
    return out
