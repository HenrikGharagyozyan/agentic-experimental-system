"""The executor's own check of every step against registry/lab.json: reject, never clamp."""

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from conftest import EXAMPLE_PLAN, PlanFactory, example_steps
from lab_executor.limits import (
    DEFAULT_REGISTRY,
    Registry,
    RegistryFileError,
    check_plan,
    load_registry,
)
from lab_executor.plan import load_plan


@pytest.fixture(scope="module")
def registry() -> Registry:
    return load_registry()


def test_registry_export_loads(registry: Registry) -> None:
    assert registry.name == "lab"
    assert registry.verified_by == "Nikita Marinin, 2026-12-15 (max 15 Vpp)"
    assert set(registry.devices) == {"lab_laser", "lab_slm", "lab_camera", "lab_generator"}
    canonical = DEFAULT_REGISTRY.read_text(encoding="utf-8").encode("utf-8")
    assert registry.sha256 == hashlib.sha256(canonical).hexdigest()
    laser = registry.devices["lab_laser"]
    assert set(laser.operations) == {"read_status"} and laser.operations["read_status"].read_only
    assert registry.devices["lab_slm"].driver["lut_file"] == (
        "C:/Program Files/Meadowlark Optics/Blink OverDrive Plus/LUT Files/slm5855_at532_PCIe.LUT"
    )


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_checkout_has_the_same_hash(tmp_path: Path, registry: Registry, newline: bytes) -> None:
    export = tmp_path / "lab.json"
    canonical = DEFAULT_REGISTRY.read_text(encoding="utf-8").encode("utf-8")
    export.write_bytes(canonical.replace(b"\n", newline))
    assert load_registry(export).sha256 == registry.sha256


def test_example_plan_is_allowed(registry: Registry) -> None:
    plan = load_plan(EXAMPLE_PLAN)
    assert check_plan(registry, plan) == []
    assert registry.resolved(plan.steps[0]) == {"dwell": 120.0}
    assert registry.resolved(plan.steps[1]) == {
        "amplitude": 3.0,
        "frequency": 7000.0,
        "dwell": 120.0,
    }
    assert [registry.is_read_only(s) for s in plan.steps] == [False, False, False, False, True]


def _plan_with(plan_dir: PlanFactory, position: int, change: dict[str, Any]) -> Path:
    steps = copy.deepcopy(example_steps())
    steps[position].update(change)
    return plan_dir(steps=steps)


def _amplitude(value: Any, unit: Any = "Vpp") -> dict[str, Any]:
    return {"parameters": {"amplitude": {"value": value, "unit": unit}}}


@pytest.mark.parametrize(
    ("position", "change", "message"),
    [
        (1, _amplitude(15.01), "outside the allowed range [0.1, 15.0] Vpp (never clamped)"),
        (1, _amplitude(0.05), "outside the allowed range"),
        (1, _amplitude(6.0, "V"), "unit 'V' given, the registry requires 'Vpp'"),
        (1, _amplitude(True), "expected a number"),
        (1, _amplitude("3"), "expected a number"),
        (1, {"parameters": {}}, "missing parameter 'amplitude'"),
        (
            1,
            {"parameters": {**_amplitude(3.0)["parameters"], "phase": {"value": 0, "unit": None}}},
            "unknown parameter 'phase'",
        ),
        (
            1,
            {
                "parameters": {
                    **_amplitude(3.0)["parameters"],
                    "frequency": {"value": 25000.0, "unit": "Hz"},
                }
            },
            "frequency: 25000.0 is outside",
        ),
        (0, {"parameters": {"dwell": {"value": True, "unit": "s"}}}, "expected a number"),
        (
            1,
            {
                "parameters": {
                    **_amplitude(3.0)["parameters"],
                    "frequency": {"value": 7001.0, "unit": "Hz"},
                }
            },
            "outside the allowed range [7000.0, 7000.0] Hz",
        ),
        (0, {"operation": "set_output"}, "has no operation 'set_output'"),
        (1, {"operation": "set_voltage"}, "has no operation 'set_voltage'"),
        (4, {"operation": "set_power", "parameters": {}}, "has no operation 'set_power'"),
        (4, {"device_id": "lab_shutter"}, "unknown device 'lab_shutter'"),
        (2, {"arrays": {}}, "needs array files ['mask'], got []"),
        (3, {"arrays": {"mask": "masks/0002.npy"}}, "needs array files none"),
    ],
)
def test_every_violation_is_reported(
    registry: Registry, plan_dir: PlanFactory, position: int, change: dict[str, Any], message: str
) -> None:
    problems = check_plan(registry, load_plan(_plan_with(plan_dir, position, change)))
    assert len(problems) == 1, problems
    assert message in problems[0]
    assert f"#{position} " in problems[0]  # names the step


def test_all_problems_of_all_steps_are_collected(registry: Registry, plan_dir: PlanFactory) -> None:
    steps = copy.deepcopy(example_steps())
    steps[1].update(_amplitude(99.0))
    steps[4]["operation"] = "set_power"
    problems = check_plan(registry, load_plan(plan_dir(steps=steps, registry_sha256="0" * 64)))
    assert len(problems) == 3
    assert "different lab registry" in problems[0]


def test_registry_file_errors(tmp_path: Path) -> None:
    with pytest.raises(RegistryFileError, match="cannot read"):
        load_registry(tmp_path / "missing.json")
    data = json.loads(DEFAULT_REGISTRY.read_text(encoding="utf-8"))
    path = tmp_path / "lab.json"
    sim = copy.deepcopy(data)
    sim["registry"]["simulation_only"] = True
    path.write_text(json.dumps(sim), encoding="utf-8")
    with pytest.raises(RegistryFileError, match="simulation-only"):
        load_registry(path)
    path.write_text(json.dumps({**data, "format_version": 2}), encoding="utf-8")
    with pytest.raises(RegistryFileError, match="not an expsys.lab_registry v1"):
        load_registry(path)
    path.write_text(json.dumps({**data, "registry": {"name": "x"}}), encoding="utf-8")
    with pytest.raises(RegistryFileError, match="malformed"):
        load_registry(path)
