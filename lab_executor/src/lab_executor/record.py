"""What the executor stores in the plan folder besides result.json.

- ``commands.jsonl``: one line per step event (start / end / error) with wall-clock and
  monotonic time, so the timing of a run can be reconstructed;
- ``windows.npy``: (captures, K) float64, the mean of every detector window of every
  captured frame (the lab stores window means, not frames);
- ``captures.jsonl``: one line per capture (row in windows.npy, step, frame counter, time);
- ``frames/full_<step>.npy``: the batch's first full camera frame, for registration
  checks and figures. A plan without detector windows (bench checks: one frame, a mask
  and a frame) stores every frame in full instead, at most MAX_FULL_FRAMES of them.

Window bounds follow the lab's convention: pixel i spans [i - 0.5, i + 0.5], a window
spans centre +- half_window_px, so a 3 x 3 window around pixel (x, y) has half width 1.5.
"""

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from lab_executor.devices.base import Frame, Status
from lab_executor.fsutil import replace
from lab_executor.plan import Plan, Step
from lab_executor.result import Measurement, now_iso

COMMANDS_FILE = "commands.jsonl"
WINDOWS_FILE = "windows.npy"
CAPTURES_FILE = "captures.jsonl"
FRAMES_DIR = "frames"
MAX_FULL_FRAMES = 10  # captures allowed without detector windows (about 1.3 MB per frame)


class RecordError(RuntimeError):
    """A frame does not fit the plan's detector windows."""


class CommandLog:
    def __init__(self, directory: Path) -> None:
        self.path = directory / COMMANDS_FILE

    def write(
        self,
        step: Step,
        phase: str,
        t_mono: float,
        detail: Optional[str] = None,
        status: Optional[Status] = None,
    ) -> None:
        line: dict[str, Any] = {
            "t_wall": now_iso(),
            "t_mono": round(t_mono, 6),
            "index": step.index,
            "step_id": step.step_id,
            "device": step.device_id,
            "operation": step.operation,
            "params": {k: p.value for k, p in step.parameters.items()},
            "arrays": dict(step.arrays),
            "phase": phase,  # start | end | error
            "detail": detail,
        }
        if status is not None:  # read_status / open_check: every field, text included
            line["status"] = dict(status)
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


def window_bounds(
    centres: "np.ndarray[Any, Any]", half_window_px: float
) -> list[tuple[int, int, int, int]]:
    """[y0, y1) x [x0, x1) pixel ranges of every window."""
    bounds = []
    for x, y in centres:
        bounds.append(
            (
                int(round(y - half_window_px + 0.5)),
                int(round(y + half_window_px - 0.5)) + 1,
                int(round(x - half_window_px + 0.5)),
                int(round(x + half_window_px - 0.5)) + 1,
            )
        )
    return bounds


class CaptureRecorder:
    """Window means of every frame and the first full frame; without windows, full frames."""

    def __init__(self, plan: Plan) -> None:
        self.directory = plan.directory
        self.bounds: Optional[list[tuple[int, int, int, int]]] = None
        if plan.detectors is not None:
            centres = np.asarray(plan.array(plan.detectors.centres), dtype=np.float64)
            if centres.ndim != 2 or centres.shape[1] != 2 or not np.isfinite(centres).all():
                raise RecordError("detectors.centres must be a finite (K, 2) array of (x, y)")
            self.bounds = window_bounds(centres, plan.detectors.half_window_px)
        self.rows: list[np.ndarray[Any, Any]] = []
        self.full_frame: Optional[str] = None

    def add(self, step: Step, frame: Frame) -> list[Measurement]:
        image = np.asarray(frame.image)
        if self.bounds is None:
            return self._add_full(step, frame, image)
        height, width = image.shape
        means = np.empty(len(self.bounds))
        for k, (y0, y1, x0, x1) in enumerate(self.bounds):
            if y0 < 0 or x0 < 0 or y1 > height or x1 > width:
                raise RecordError(
                    f"detector window {k} [{x0}:{x1}, {y0}:{y1}] is outside the "
                    f"{width} x {height} frame: check the camera ROI and the registration"
                )
            means[k] = float(image[y0:y1, x0:x1].mean())
        row = len(self.rows)
        self.rows.append(means)
        if self.full_frame is None:
            (self.directory / FRAMES_DIR).mkdir(exist_ok=True)
            self.full_frame = f"{FRAMES_DIR}/full_{step.index:06d}.npy"
            self._save(self.directory / self.full_frame, image)
        self._capture_line(row, step, frame)
        return [
            Measurement("window_row", float(row)),
            Measurement("frame_counter", float(frame.counter)),
            Measurement("frame_max", float(image.max()), "DN"),
        ]

    def _add_full(
        self, step: Step, frame: Frame, image: "np.ndarray[Any, Any]"
    ) -> list[Measurement]:
        """No detector windows: keep the whole frame (bench checks, registration)."""
        (self.directory / FRAMES_DIR).mkdir(exist_ok=True)
        name = f"{FRAMES_DIR}/full_{step.index:06d}.npy"
        self._save(self.directory / name, image)
        if self.full_frame is None:
            self.full_frame = name
        self._capture_line(None, step, frame, name)
        return [
            Measurement("frame_counter", float(frame.counter)),
            Measurement("frame_max", float(image.max()), "DN"),
        ]

    def _capture_line(
        self, row: Optional[int], step: Step, frame: Frame, full: Optional[str] = None
    ) -> None:
        line: dict[str, Any] = {
            "row": row,
            "index": step.index,
            "step_id": step.step_id,
            "counter": frame.counter,
            "t_mono": round(frame.t_mono, 6),
            "t_wall": now_iso(),
        }
        if full is not None:
            line["frame"] = full
        with open(self.directory / CAPTURES_FILE, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(line) + "\n")

    def finish(self) -> Optional[str]:
        """Write windows.npy (all captures so far); None if nothing was captured."""
        if not self.rows:
            return None
        self._save(self.directory / WINDOWS_FILE, np.stack(self.rows))
        return WINDOWS_FILE

    @staticmethod
    def _save(path: Path, array: "np.ndarray[Any, Any]") -> None:
        tmp = path.with_name(path.name + ".tmp.npy")
        np.save(tmp, array, allow_pickle=False)
        replace(tmp, path)
