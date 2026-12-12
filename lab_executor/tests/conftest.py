"""Shared helpers: plan folders built from the published contract example."""

import json
import shutil
from pathlib import Path
from typing import Any, Callable

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
EXAMPLE_PLAN = EXAMPLES / "plan_v1"

PlanFactory = Callable[..., Path]


@pytest.fixture
def plan_dir(tmp_path: Path) -> PlanFactory:
    """Copy of the example plan folder; keyword arguments replace top-level plan fields."""
    counter = [0]

    def make(**changes: Any) -> Path:
        counter[0] += 1
        target = tmp_path / f"plan{counter[0]}"
        shutil.copytree(EXAMPLE_PLAN, target)
        data = json.loads((target / "plan.json").read_text(encoding="utf-8"))
        data.update(changes)
        (target / "plan.json").write_text(json.dumps(data), encoding="utf-8")
        return target

    return make


def example_steps() -> list[dict[str, Any]]:
    data = json.loads((EXAMPLE_PLAN / "plan.json").read_text(encoding="utf-8"))
    steps: list[dict[str, Any]] = data["steps"]
    return steps
