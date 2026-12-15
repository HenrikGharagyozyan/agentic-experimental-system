"""Five-mask transparent-cell registration check and its per-run measurements."""

import json
import math
import struct
import zlib
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
from numpy.typing import NDArray

from lab_executor.devices.base import Status
from lab_executor.fsutil import replace, write_json_atomic
from lab_executor.limits import Registry
from lab_executor.plan import Plan
from lab_executor.result import monotonic, now_iso
from lab_executor.voltage import DOWN, UNCHANGED, VoltageRule, choose_branch

MASK_ZONES = {
    "flat": (),
    "grid": tuple(range(16)),
    "zone_0": (0,),
    "zone_3": (3,),
    "zone_12": (12,),
}
FRAMES_PER_MASK = 3


def zone_bounds(zone: int) -> tuple[int, int, int, int]:
    """Half-open bounds from scientific_core/slm_masks.py, numbered from bottom left."""
    if not 0 <= zone < 16:
        raise ValueError(f"zone outside 0..15: {zone}")
    row, column = divmod(zone, 4)
    x = 319 + column * 320
    y = 288 + (3 - row) * (106 + 50)
    return x, x + 320, y, y + 106


def registration_mask(name: str) -> NDArray[np.uint8]:
    mask = np.zeros((1152, 1920), dtype=np.uint8)
    for zone in MASK_ZONES[name]:
        x0, x1, y0, y1 = zone_bounds(zone)
        first_odd = x0 if x0 % 2 else x0 + 1
        mask[y0:y1, first_odd:x1:2] = 128
    return mask


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def save_preview(path: Path, image: NDArray[np.uint8]) -> None:
    """Area-average to at most 800 px on the long side, then stretch to the 99.9th percentile."""
    h, w = image.shape
    stride = math.ceil(max(h, w) / 800)
    ys, xs = np.arange(0, h, stride), np.arange(0, w, stride)
    rows = np.add.reduceat(image, ys, axis=0, dtype=np.uint64)
    sums = np.add.reduceat(rows, xs, axis=1)
    small = sums / np.outer(np.diff(np.append(ys, h)), np.diff(np.append(xs, w)))
    low, high = float(small.min()), float(np.percentile(small, 99.9))
    if high <= low:
        high = float(small.max())
    pixels = np.clip((small - low) * (255 / (high - low)), 0, 255) if high > low else small
    raster = np.pad(pixels.round().astype(np.uint8), ((0, 0), (1, 0)))  # PNG filter 0
    header = struct.pack(">IIBBBBB", len(xs), len(ys), 8, 0, 0, 0, 0)
    tmp = path.with_suffix(".png.tmp")
    tmp.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(raster.tobytes()))
        + _png_chunk(b"IEND", b"")
    )
    replace(tmp, path)


def frame_stats(image: NDArray[np.uint8]) -> dict[str, Any]:
    maximum = int(image.max())
    bright = image > maximum * 0.5
    ys = np.flatnonzero(bright.any(axis=1))
    xs = np.flatnonzero(bright.any(axis=0))
    box = None
    mean = None
    if ys.size:
        x0, x1, y0, y1 = int(xs[0]), int(xs[-1]) + 1, int(ys[0]), int(ys[-1]) + 1
        box = [x0, y0, x1, y1]
        mean = float(image[y0:y1, x0:x1].mean())
    return {
        "shape": list(image.shape),
        "min": int(image.min()),
        "mean": float(image.mean()),
        "max": maximum,
        "saturated_fraction": np.count_nonzero(image == 255) / image.size,
        "bright_bbox_xyxy_exclusive": box,
        "bright_bbox_mean_counts": mean,
    }


class Registration:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.stages: list[dict[str, Any]] = []
        self.readbacks: dict[str, Status] = {}
        self.masks: dict[str, Any] = {}
        self.branch: Optional[str] = None
        self.mask_name = ""
        self.target_vpp = 0.0

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = monotonic()
        entry: dict[str, Any] = {"stage": name, "started_at": now_iso()}
        self.stages.append(entry)
        try:
            yield
        except BaseException as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            entry.update(finished_at=now_iso(), elapsed_s=monotonic() - start)

    def describe(self, registry: Registry, plan: Plan, status: Status) -> str:
        rule = VoltageRule.from_registry(registry)
        up, down = [registry.resolved(s) for s in plan.steps if s.operation == "go_to_voltage"]
        target, final = float(up["amplitude"]), float(down["amplitude"])
        dwell, final_dwell = float(up["dwell"]), float(down["dwell"])
        self.readbacks["initial"] = status
        self.target_vpp = target
        self.branch = choose_branch(rule, status, target)
        off_floor = f"CH1 OFF {rule.off_s:g} s -> {rule.floor_vpp:g} Vpp {rule.floor_s:g} s -> "
        settle = int(registry.devices["lab_camera"].driver["post_mask_settle_ms"])
        slm_wait = int(registry.devices["lab_slm"].driver["settle_after_write_ms"])
        fixed = (
            max(dwell, rule.waits(self.branch, dwell))
            + rule.waits(DOWN, final_dwell)
            + len(MASK_ZONES) * (slm_wait + settle) / 1000
        )
        return (
            f"Registration at {float(up['frequency']):g} Hz. Initial generator readback: {status}\n"
            f"Branch {self.branch}: {off_floor if self.branch == DOWN else ''}"
            f"{target:g} Vpp, hold {dwell:g} s. Laser status only.\n"
            "Masks in order: flat zero, full 16-zone grid, zone 0, zone 3, zone 12. "
            f"Each: settle {settle} ms, discard first read, save {FRAMES_PER_MASK} frames.\n"
            f"Return: {off_floor}{final:g} Vpp, hold {final_dwell:g} s, verify CH1 on.\n"
            f"Expected time: {fixed:.1f} s plus device I/O and file writes. "
            f"Verified by {registry.verified_by}."
        )

    def check_reviewed_branch(self, registry: Registry, status: Status) -> None:
        self.readbacks["after_confirmation"] = status
        observed = choose_branch(VoltageRule.from_registry(registry), status, self.target_vpp)
        if observed != self.branch:
            raise ValueError(f"reviewed branch {self.branch}, observed {observed}: {status}")

    def verify(self, name: str, status: Status, rule: VoltageRule, target: float) -> None:
        self.readbacks[name] = status
        if choose_branch(rule, status, target) != UNCHANGED:
            raise ValueError(f"{name}: expected CH1 on at {target:g} Vpp, observed {status}")

    def frame(self, index: int, image: NDArray[np.uint8]) -> None:
        path = Path("frames") / f"full_{index:06d}.npy"
        preview = path.with_suffix(".png")
        save_preview(self.directory / preview, image)
        group = self.masks.setdefault(self.mask_name, {"frames": []})
        group["frames"].append(
            {"npy": path.as_posix(), "png": preview.as_posix(), **frame_stats(image)}
        )
        means = [
            f["bright_bbox_mean_counts"]
            for f in group["frames"]
            if f["bright_bbox_mean_counts"] is not None
        ]
        group["bright_bbox_mean_counts"] = float(np.mean(means)) if means else None
        group["frames_with_bright_region"] = len(means)

    def save(self, status: str, *, final: bool = False) -> None:
        camera_stages: list[dict[str, Any]] = []
        trace = self.directory / "camera-sdk.jsonl"
        if final and trace.exists():
            with trace.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # a truncated diagnostic must not suppress the run summary
                    if event["event"] == "stage":
                        camera_stages.append(event)
        write_json_atomic(
            self.directory / "summary.json",
            {
                "status": status,
                "generator_readbacks": self.readbacks,
                "stages": self.stages,
                "masks": self.masks,
                "camera_stages": camera_stages,
                "bright_region": "Per-frame bounding box of pixels strictly above half the raw maximum. "
                "Mask mean is the unweighted mean of nonempty frame-box means (DN).",
            },
        )
