"""Operator summary, the exact "yes", and the dry-run listing."""

import copy
import io
from typing import Optional

import pytest

from conftest import EXAMPLE_PLAN, PlanFactory, example_steps
from lab_executor.limits import load_registry
from lab_executor.plan import load_plan
from lab_executor.summary import ask, confirmed, needs_confirmation, print_dry_run, summarize


def test_summary_groups_the_example_plan() -> None:
    text = summarize(load_registry(), load_plan(EXAMPLE_PLAN))
    assert "шагов 5, меняют состояние приборов: 4" in text
    # the plan switches CH1 off first, so the voltage rule's branch is known: from OFF
    assert "Генератор: CH1 OFF, ждать 2 мин 0 с -> CH1 ON 3.0 Vpp, ждать 2 мин 0 с" in text
    assert "SLM: показать масок: 1" in text and "Камера: снять кадров: 1" in text
    assert "Только чтение состояния: 1 (lab_laser)" in text
    assert "Выдержки по плану: до 4 мин 0 с" in text
    assert "Реестр приборов проверил: Nikita Marinin, 2026-12-15 (max 15 Vpp)" in text


def test_read_only_plans_need_no_confirmation(plan_dir: PlanFactory) -> None:
    registry = load_registry()
    assert needs_confirmation(registry, load_plan(EXAMPLE_PLAN))
    reads_only = [{**copy.deepcopy(example_steps()[4]), "index": 0}]
    assert not needs_confirmation(registry, load_plan(plan_dir(steps=reads_only)))


@pytest.mark.parametrize(
    ("answer", "ok"),
    [("yes", True), ("  yes\n", True), ("y", False), ("YES", False), ("", False), (None, False)],
)
def test_only_the_exact_word_confirms(answer: Optional[str], ok: bool) -> None:
    assert confirmed(answer) is ok


def test_ask_shows_the_summary_then_reads() -> None:
    out = io.StringIO()
    prompts: list[str] = []

    def read(prompt: str) -> str:
        prompts.append(prompt)
        return "yes"

    assert ask(load_registry(), load_plan(EXAMPLE_PLAN), read, out) == "yes"
    assert "меняют состояние" in out.getvalue() and '"yes"' in prompts[0]

    def closed(prompt: str) -> str:
        raise EOFError

    assert ask(load_registry(), load_plan(EXAMPLE_PLAN), closed, io.StringIO()) is None


def test_dry_run_lists_resolved_commands() -> None:
    out = io.StringIO()
    print_dry_run(load_registry(), load_plan(EXAMPLE_PLAN), out)
    text = out.getvalue()
    assert "приборы не открываются" in text
    assert "#1 lab_generator.go_to_voltage(amplitude=3.0, frequency=7000.0, dwell=120.0)" in text
    assert "#2 lab_slm.show_mask(mask=masks/0002.npy)  [меняет состояние]" in text
    assert "#4 lab_laser.read_status()  [чтение]" in text
