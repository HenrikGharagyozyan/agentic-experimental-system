"""result.json v1: the writer produces exactly the published example's structure."""

import json
from pathlib import Path
from typing import Any

from conftest import EXAMPLES
from lab_executor.result import (
    DONE,
    PARTIAL,
    STEP_FAILED,
    Measurement,
    Result,
    StepResult,
    now_iso,
)


def _shape(value: Any) -> Any:
    """Keys (recursively) of a JSON value: the structure without the data."""
    if isinstance(value, dict):
        return {k: _shape(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_shape(value[0])] if value else []
    return None


def test_written_result_has_the_example_structure(tmp_path: Path) -> None:
    result = Result(run_id="r1", batch_id="b1", devices="fake", dry_run=False, started_at=now_iso())
    result.status = PARTIAL
    result.operator_asked, result.operator_answer = True, "yes"
    step = StepResult(0, "s1", "lab_generator", "set_output", status=DONE)
    step.measurements.append(Measurement("output_enabled", 0.0))
    result.steps += [step, StepResult(1, "s2", "lab_camera", "capture", status=STEP_FAILED)]
    path = result.write(tmp_path)
    written = json.loads(path.read_text(encoding="utf-8"))
    example = json.loads((EXAMPLES / "result_v1.json").read_text(encoding="utf-8"))
    assert _shape(written) == _shape(example)
    assert written["finished_at"] is not None
    assert written["executor"]["python"].startswith("3.9.")


def test_timestamps_carry_an_offset() -> None:
    stamp = now_iso()
    assert stamp[-6] in "+-" and stamp[-3] == ":"
