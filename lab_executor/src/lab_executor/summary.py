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


def _generator(registry: Registry, step: Step) -> str:
    values = registry.resolved(step)
    wait = float(values.get("dwell", 0.0))
    tail = f", ждать {_duration(wait)}" if wait else ""
    if step.operation == "set_output":
        return ("CH1 ON" if values["enabled"] else "CH1 OFF") + tail
    if step.operation == "set_voltage":
        return f"CH1 {values['amplitude']} Vpp, {values['frequency']} Hz, ON{tail}"
    return step.operation


def summarize(registry: Registry, plan: Plan) -> str:
    changing = [s for s in plan.steps if not registry.is_read_only(s)]
    lines = [
        f"План {plan.run_id} / пачка {plan.batch_id}: шагов {len(plan.steps)}, "
        f"меняют состояние приборов: {len(changing)}.",
    ]
    generator = [s for s in plan.steps if s.device_id == "lab_generator" and s in changing]
    if generator:
        parts = [_generator(registry, s) for s in generator[:_MAX_GENERATOR_LINES]]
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
    waits = sum(float(registry.resolved(s).get("dwell", 0.0)) for s in plan.steps)
    if waits:
        lines.append(f"  Выдержки по плану: {_duration(waits)} (без времени съёмки)")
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
) -> Optional[str]:
    """Show the summary and read the answer. None: the input ended (EOF), nobody answered."""
    out.write(summarize(registry, plan) + "\n")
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
