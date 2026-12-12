"""plan.json v1: the example reads; every deviation is rejected before any device."""

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import EXAMPLE_PLAN, PlanFactory, example_steps
from lab_executor.plan import Param, PlanError, load_plan


def test_example_plan_reads() -> None:
    plan = load_plan(EXAMPLE_PLAN)
    assert (plan.run_id, plan.batch_id) == ("20261213-101500-ab12", "it03-b001")
    assert [s.index for s in plan.steps] == [0, 1, 2, 3, 4]
    voltage = plan.steps[1]
    assert voltage.parameters["amplitude"] == Param(3.0, "Vpp")
    assert plan.steps[0].parameters["enabled"] == Param(False, None)
    assert plan.steps[2].arrays == {"mask": "masks/0002.npy"}
    assert plan.array("masks/0002.npy").dtype == np.uint8
    assert plan.detectors is not None and plan.detectors.half_window_px == 1.5
    assert plan.array(plan.detectors.centres).shape == (16, 2)
    assert "set_voltage(amplitude=3.0 Vpp" in voltage.describe()


def _with_step(change: dict[str, Any], position: int = 1) -> list[dict[str, Any]]:
    steps = copy.deepcopy(example_steps())
    steps[position].update(change)
    return steps


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"format": "other"}, "format must be"),
        ({"format_version": 2}, "format_version 2 is not supported"),
        ({"format_version": True}, "not supported"),
        ({"extra": 1}, "unknown extra"),
        ({"run_id": "../x"}, "run_id"),
        ({"registry_sha256": "abc"}, "registry_sha256"),
        ({"steps": []}, "non-empty"),
        ({"detectors": {"centres": "detectors.npy", "half_window_px": 0}}, "half_window_px"),
        ({"steps": _with_step({"index": 5})}, "index must be 1"),
        ({"steps": _with_step({"device_id": "Lab Generator"})}, "invalid form"),
        ({"steps": _with_step({"note": "x"})}, "unknown note"),
        ({"steps": _with_step({"parameters": {"amplitude": {"value": [3]}}})}, "value must be"),
        ({"steps": _with_step({"parameters": {"amplitude": {"value": 3, "u": "V"}}})}, "unknown u"),
        ({"steps": _with_step({"arrays": {"mask": "../outside.npy"}}, 2)}, "relative .npy"),
        ({"steps": _with_step({"arrays": {"mask": "C:/x.npy"}}, 2)}, "relative .npy"),
        ({"steps": _with_step({"arrays": {"mask": "masks\\0002.npy"}}, 2)}, "relative .npy"),
        ({"steps": _with_step({"arrays": {"mask": "masks/missing.npy"}}, 2)}, "does not exist"),
        ({"steps": _with_step({"arrays": {"mask": "masks/0002.txt"}}, 2)}, "relative .npy"),
    ],
)
def test_contract_violations_are_rejected(
    plan_dir: PlanFactory, changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(PlanError, match=message.replace("(", r"\(").replace(".", r"\.")):
        load_plan(plan_dir(**changes))


def test_nan_and_infinity_are_rejected(plan_dir: PlanFactory) -> None:
    folder = plan_dir()
    path = folder / "plan.json"
    path.write_text(path.read_text().replace('"value": 3.0', '"value": NaN'), encoding="utf-8")
    with pytest.raises(PlanError, match="NaN is not a number"):
        load_plan(folder)


def test_unreadable_plans(tmp_path: Path) -> None:
    with pytest.raises(PlanError, match="cannot read"):
        load_plan(tmp_path)
    (tmp_path / "plan.json").write_text("{", encoding="utf-8")
    with pytest.raises(PlanError, match="not valid JSON"):
        load_plan(tmp_path)


def test_pickled_arrays_never_load(plan_dir: PlanFactory) -> None:
    folder = plan_dir()
    np.save(folder / "masks" / "0002.npy", np.array([{"evil": 1}], dtype=object))
    plan = load_plan(folder)
    with pytest.raises(ValueError, match="allow_pickle"):
        plan.array("masks/0002.npy")
