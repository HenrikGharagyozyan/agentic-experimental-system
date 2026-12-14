"""Window means per capture, one full frame per batch, the command log."""

import json
from pathlib import Path

import numpy as np
import pytest

from conftest import PlanFactory
from lab_executor.devices.base import Frame
from lab_executor.plan import load_plan
from lab_executor.record import CaptureRecorder, CommandLog, RecordError, window_bounds


def test_window_bounds_match_the_lab_convention() -> None:
    # a 3 x 3 window around pixel (10, 20): columns 9..11, rows 19..21
    assert window_bounds(np.array([[10.0, 20.0]]), 1.5) == [(19, 22, 9, 12)]
    assert window_bounds(np.array([[10.0, 20.0]]), 0.5) == [(20, 21, 10, 11)]


def _frame(value: int, counter: int, shape: tuple[int, int] = (784, 1688)) -> Frame:
    image = np.full(shape, value, dtype=np.uint8)
    return Frame(image=image, counter=counter, t_mono=float(counter))


def test_window_means_and_one_full_frame(plan_dir: PlanFactory) -> None:
    plan = load_plan(plan_dir())
    capture = plan.steps[3]
    recorder = CaptureRecorder(plan)
    first = _frame(10, 1)
    first.image[76, 210] = 100  # inside window 0 (3 x 3 = 9 pixels)
    measurements = recorder.add(capture, first)
    assert [(m.name, m.value) for m in measurements] == [
        ("window_row", 0.0),
        ("frame_counter", 1.0),
        ("frame_max", 100.0),
    ]
    recorder.add(capture, _frame(20, 2))
    assert recorder.finish() == "windows.npy"
    windows = np.load(plan.directory / "windows.npy")
    assert windows.shape == (2, 16)
    assert windows[0, 0] == pytest.approx(10 + 90 / 9) and windows[0, 1] == 10.0
    assert (windows[1] == 20.0).all()
    assert recorder.full_frame == "frames/full_000003.npy"
    assert np.load(plan.directory / recorder.full_frame)[76, 210] == 100  # the first frame only
    assert sorted(p.name for p in (plan.directory / "frames").iterdir()) == ["full_000003.npy"]
    lines = (plan.directory / "captures.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["counter"] for line in lines] == [1, 2]


def test_window_outside_the_frame_is_an_error(plan_dir: PlanFactory) -> None:
    plan = load_plan(plan_dir())
    with pytest.raises(RecordError, match="outside the 100 x 50 frame"):
        CaptureRecorder(plan).add(plan.steps[3], _frame(1, 1, shape=(50, 100)))


def test_without_detector_windows_every_frame_is_kept_whole(plan_dir: PlanFactory) -> None:
    plan = load_plan(plan_dir(detectors=None))
    recorder = CaptureRecorder(plan)
    measurements = recorder.add(plan.steps[3], _frame(7, 1))
    assert [(m.name, m.value) for m in measurements] == [("frame_counter", 1.0), ("frame_max", 7.0)]
    recorder.add(plan.steps[0], _frame(9, 2))  # another step: its own file
    assert recorder.finish() is None  # no windows.npy
    assert recorder.full_frame == "frames/full_000003.npy"
    assert int(np.load(plan.directory / "frames" / "full_000000.npy").max()) == 9
    lines = [json.loads(x) for x in (plan.directory / "captures.jsonl").read_text().splitlines()]
    assert [(x["row"], x["frame"]) for x in lines] == [
        (None, "frames/full_000003.npy"),
        (None, "frames/full_000000.npy"),
    ]


def test_bad_centres_are_rejected(plan_dir: PlanFactory) -> None:
    folder = plan_dir()
    np.save(folder / "detectors.npy", np.zeros((16, 3)))
    with pytest.raises(RecordError, match=r"\(K, 2\)"):
        CaptureRecorder(load_plan(folder))


def test_command_log_lines(plan_dir: PlanFactory) -> None:
    plan = load_plan(plan_dir())
    log = CommandLog(plan.directory)
    log.write(plan.steps[1], "start", 1.5)
    log.write(plan.steps[1], "end", 2.25, "ok")
    lines = [json.loads(x) for x in Path(log.path).read_text(encoding="utf-8").splitlines()]
    assert [x["phase"] for x in lines] == ["start", "end"]
    assert lines[0]["params"] == {"amplitude": 3.0, "frequency": 7000.0, "dwell": 120.0}
    assert lines[1]["t_mono"] == 2.25 and lines[1]["t_wall"][-6] in "+-"
    assert "status" not in lines[1]
    log.write(plan.steps[4], "end", 3.0, status={"idn": "Rigol,DG812", "ch1_on": False})
    last = json.loads(Path(log.path).read_text(encoding="utf-8").splitlines()[-1])
    assert last["status"] == {"idn": "Rigol,DG812", "ch1_on": False}
