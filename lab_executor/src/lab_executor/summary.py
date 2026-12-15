"""What the operator sees before a plan runs, and the one answer that starts it.

Lab rule (LAB_ANSWERS.md §2): runs happen only with the operator present, and the operator
confirms every run that changes device state; reading state needs no confirmation. The
summary groups the steps per device so a plan of thousands of masks stays readable.
Operator-facing text is Russian, like the experimental system's own console.
"""

from collections import Counter
from typing import Callable, Optional, TextIO

from lab_executor.limits import Registry
from lab_executor.plan import Plan, Step
from lab_executor.voltage import (
    DOWN,
    FROM_OFF,
    GENERATOR,
    GO_TO_VOLTAGE,
    OUTPUT_OFF,
    UNCHANGED,
    UP,
    VoltageRule,
    predict_branches,
)

ANSWER = "yes"
_MAX_GENERATOR_LINES = 8


def needs_confirmation(registry: Registry, plan: Plan) -> bool:
    return any(not registry.is_read_only(step) for step in plan.steps)


def _duration(seconds: float) -> str:
    minutes, rest = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} ч {minutes} мин"
    return f"{minutes} мин {rest} с" if minutes else f"{rest} с"


def _generator_steps(registry: Registry, plan: Plan) -> list[tuple[Step, Optional[str]]]:
    """The plan's generator steps with the voltage rule's branch where the plan tells it."""
    steps = [s for s in plan.steps if s.device_id == GENERATOR]
    if not any(s.operation == GO_TO_VOLTAGE for s in steps):
        return [(s, None) for s in steps]
    rule = VoltageRule.from_registry(registry)
    branches = predict_branches(rule, [(s.operation, registry.resolved(s)) for s in steps])
    return list(zip(steps, branches))


def _generator(registry: Registry, step: Step, branch: Optional[str]) -> str:
    values = registry.resolved(step)
    wait = float(values.get("dwell", 0.0))
    tail = f", ждать {_duration(wait)}" if wait else ""
    if step.operation == OUTPUT_OFF:
        return "CH1 OFF" + tail
    if step.operation != GO_TO_VOLTAGE:
        return step.operation
    rule = VoltageRule.from_registry(registry)
    target = f"{values['amplitude']} Vpp"
    lowering = (
        f"OFF {_duration(rule.off_s)} -> {rule.floor_vpp} Vpp {_duration(rule.floor_s)} -> {target}"
    )
    if branch == UNCHANGED:
        return f"{target} (уже установлено: без команд и без выдержки)"
    if branch == DOWN:
        return f"понижение: {lowering}{tail}"
    if branch == UP:
        return f"повышение: {target}{tail}"
    if branch == FROM_OFF:
        return f"CH1 ON {target}{tail}"
    return f"{target} [по readback: если ниже текущего — {lowering}; иначе сразу]{tail}"


def _planned_waits(registry: Registry, plan: Plan) -> float:
    """All planned waits; a go_to_voltage of unknown direction counts as a lowering."""
    generator = {s.index: b for s, b in _generator_steps(registry, plan)}
    total = 0.0
    rule: Optional[VoltageRule] = None
    for step in plan.steps:
        dwell = float(registry.resolved(step).get("dwell", 0.0))
        if step.device_id == GENERATOR and step.operation == GO_TO_VOLTAGE:
            rule = rule or VoltageRule.from_registry(registry)
            total += rule.waits(generator[step.index], dwell)
        else:
            total += dwell
    return total


def summarize(registry: Registry, plan: Plan) -> str:
    changing = [s for s in plan.steps if not registry.is_read_only(s)]
    lines = [
        f"План {plan.run_id} / пачка {plan.batch_id}: шагов {len(plan.steps)}, "
        f"меняют состояние приборов: {len(changing)}.",
    ]
    generator = [(s, b) for s, b in _generator_steps(registry, plan) if s in changing]
    if generator:
        parts = [_generator(registry, s, b) for s, b in generator[:_MAX_GENERATOR_LINES]]
        more = len(generator) - _MAX_GENERATOR_LINES
        lines.append(
            "  Генератор: " + " -> ".join(parts) + (f" -> ... ещё {more}" if more > 0 else "")
        )
    counts = Counter((s.device_id, s.operation) for s in plan.steps)
    if counts[("lab_slm", "show_mask")]:
        lines.append(f"  SLM: показать масок: {counts[('lab_slm', 'show_mask')]}")
    if counts[("lab_slm", "open_check")]:
        lines.append("  SLM: открыть SDK (с загрузкой LUT) и закрыть, без масок (проверка)")
    if counts[("lab_camera", "capture")]:
        lines.append(f"  Камера: снять кадров: {counts[('lab_camera', 'capture')]}")
    reads = [s for s in plan.steps if registry.is_read_only(s)]
    if reads:
        devices = ", ".join(sorted({s.device_id for s in reads}))
        lines.append(f"  Только чтение состояния: {len(reads)} ({devices})")
    waits = _planned_waits(registry, plan)
    if waits:
        lines.append(
            f"  Выдержки по плану: до {_duration(waits)} (без времени съёмки; смена "
            "напряжения, направление которой известно только по readback, считается "
            "понижением)"
        )
    lines.append("  Лазер не включается и не выключается этой программой.")
    if registry.verified_by is None:
        lines.append("  Реестр приборов: ЧЕРНОВИК, на стенде не проверен.")
    else:
        lines.append(f"  Реестр приборов проверил: {registry.verified_by}.")
    return "\n".join(lines)


def ask(
    registry: Registry,
    plan: Plan,
    read: Callable[[str], str],
    out: TextIO,
    summary: Optional[str] = None,
) -> Optional[str]:
    """Show the summary and read the answer. None: the input ended (EOF), nobody answered."""
    out.write((summary if summary is not None else summarize(registry, plan)) + "\n")
    out.flush()
    try:
        return read(f'Введите "{ANSWER}", чтобы начать (любой другой ответ отменит план): ')
    except EOFError:
        return None


def confirmed(answer: Optional[str]) -> bool:
    """Only the exact word, surrounding spaces aside: not 'y', not 'YES', not empty."""
    return answer is not None and answer.strip() == ANSWER


def print_dry_run(registry: Registry, plan: Plan, out: TextIO) -> None:
    out.write(f"DRY RUN: приборы не открываются. План {plan.run_id} / {plan.batch_id}\n")
    for step in plan.steps:
        values = registry.resolved(step)
        params = ", ".join(f"{k}={v}" for k, v in values.items())
        files = ", ".join(f"{k}={v}" for k, v in step.arrays.items())
        mark = "чтение" if registry.is_read_only(step) else "меняет состояние"
        inside = ", ".join(x for x in (params, files) if x)
        out.write(f"  #{step.index} {step.device_id}.{step.operation}({inside})  [{mark}]\n")
    out.flush()
