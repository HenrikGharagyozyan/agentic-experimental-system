"""``python -m lab_executor check WHAT``: one small plan for a step-by-step bench check.

Each check is an ordinary plan folder written to ``<state>/checks/<time>-<what>/`` and run
by the same ``execute_plan`` as any plan: registry limits, the operator's "yes" for
anything that changes device state, result.json. The plan stays there for inspection.

    generator | laser | camera   read_status of that one device (no question asked)
    frame                        one camera frame, saved whole (no detector windows)
    slm                          open the SLM SDK (LUT hash, Create_SDK, geometry, LUT) and
                                 close it, no mask
    mask                         one uniform mask (every code 0, the SLM's size from the
                                 registry) and one frame: "the mask is shown, a frame comes"
    floor                        with the lab head, before the first real lowering: does the
                                 DG812 take the 0.01 Vpp floor? 0.2 Vpp, then down to 0.1 Vpp
                                 (through OFF 60 s and 0.01 Vpp 30 s, every write checked by
                                 :SYST:ERR?), then CH1 OFF

    registration                 signed voltage sequence, five lab masks and 15 full frames
"""

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from lab_executor import FORMAT_VERSION
from lab_executor.limits import Registry
from lab_executor.plan import PLAN_FILE, PLAN_FORMAT
from lab_executor.registration import FRAMES_PER_MASK, MASK_ZONES, registration_mask
from lab_executor.result import now_iso

CHECKS_DIR = "checks"
MASK_FILE = "masks/uniform_0.npy"


def _step(device: str, operation: str, **parameters: Any) -> dict[str, Any]:
    arrays = parameters.pop("arrays", {})
    return {
        "device_id": device,
        "operation": operation,
        "parameters": {k: {"value": v, "unit": u} for k, (v, u) in parameters.items()},
        "arrays": arrays,
    }


STEPS: dict[str, list[dict[str, Any]]] = {
    "generator": [_step("lab_generator", "read_status")],
    "laser": [_step("lab_laser", "read_status")],
    "camera": [_step("lab_camera", "read_status")],
    "frame": [_step("lab_camera", "capture")],
    "slm": [_step("lab_slm", "open_check")],
    "mask": [
        _step("lab_slm", "show_mask", arrays={"mask": MASK_FILE}),
        _step("lab_camera", "capture"),
    ],
    "floor": [
        _step("lab_generator", "go_to_voltage", amplitude=(0.2, "Vpp"), dwell=(0.0, "s")),
        _step("lab_generator", "go_to_voltage", amplitude=(0.1, "Vpp"), dwell=(0.0, "s")),
        _step("lab_generator", "output_off", dwell=(0.0, "s")),
    ],
}
CHECKS = (*STEPS, "registration")


def _uniform_mask(registry: Registry) -> "np.ndarray[Any, Any]":
    driver = registry.devices["lab_slm"].driver
    rows, columns = int(driver["height_px"]), int(driver["width_px"])
    return np.zeros((rows, columns), dtype=np.uint8)


def _registration_steps(folder: Path, vpp: float, return_vpp: float) -> list[dict[str, Any]]:
    (folder / "masks").mkdir()
    steps = [
        _step("lab_laser", "read_status"),
        {
            **_step("lab_generator", "go_to_voltage", amplitude=(vpp, "Vpp")),
            "step_id": "reach_target",
        },
        {**_step("lab_generator", "read_status"), "step_id": "after_target"},
    ]
    for name in MASK_ZONES:
        ref = f"masks/{name}.npy"
        np.save(folder / ref, registration_mask(name), allow_pickle=False)
        steps.append(
            {**_step("lab_slm", "show_mask", arrays={"mask": ref}), "step_id": f"show_{name}"}
        )
        for i in range(FRAMES_PER_MASK):
            steps.append({**_step("lab_camera", "capture"), "step_id": f"capture_{name}_{i+1}"})
    steps.append(
        {
            **_step("lab_generator", "go_to_voltage", amplitude=(return_vpp, "Vpp")),
            "step_id": "return_voltage",
        }
    )
    steps.append({**_step("lab_generator", "read_status"), "step_id": "after_return"})
    return steps


def write_check_plan(
    what: str, registry: Registry, state_dir: Path, vpp: float = 15.0, return_vpp: float = 0.5
) -> Path:
    """Write the plan folder of one check and return it (a new folder every time)."""
    if what not in CHECKS:
        raise ValueError(f"unknown check {what!r}: one of {', '.join(CHECKS)}")
    stamp = now_iso()[:19].replace("-", "").replace(":", "").replace("T", "-")
    folder = _new_folder(state_dir / CHECKS_DIR, f"{stamp}-{what}")
    steps = []
    sequence = (
        _registration_steps(folder, vpp, return_vpp) if what == "registration" else STEPS[what]
    )
    for index, step in enumerate(sequence):
        steps.append({"index": index, "step_id": f"{what}_{index}", **json.loads(json.dumps(step))})
    if any(s["arrays"].get("mask") == MASK_FILE for s in steps):
        (folder / "masks").mkdir()
        np.save(folder / MASK_FILE, _uniform_mask(registry), allow_pickle=False)
    plan = {
        "format": PLAN_FORMAT,
        "format_version": FORMAT_VERSION,
        "run_id": f"check-{stamp}",
        "batch_id": what,
        "created_at": now_iso(),
        "registry_sha256": registry.sha256,
        "detectors": None,
        "steps": steps,
    }
    (folder / PLAN_FILE).write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return folder


def _new_folder(parent: Path, name: str) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    suffix: Optional[int] = None
    while True:
        folder = parent / (name if suffix is None else f"{name}-{suffix}")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            suffix = 2 if suffix is None else suffix + 1
