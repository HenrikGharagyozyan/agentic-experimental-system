"""Registration through the console, with fake devices and a recording clock."""

import io
import json
import struct
import zlib
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from lab_executor import cli
from lab_executor.devices.base import Frame, Status
from lab_executor.devices.fake import FakeBench, FakeCamera, FakeGenerator
from lab_executor.registration import frame_stats, registration_mask, save_preview, zone_bounds


def test_lab_square_geometry() -> None:
    bounds = [zone_bounds(i) for i in range(16)]
    assert bounds[0] == (319, 639, 756, 862)
    assert bounds[3] == (1279, 1599, 756, 862)
    assert bounds[12] == (319, 639, 288, 394)
    assert bounds[15] == (1279, 1599, 288, 394)
    assert sum((x1 - x0) * (y1 - y0) for x0, x1, y0, y1 in bounds) == 542720
    expected = np.zeros((1152, 1920), dtype=np.uint8)
    assert np.array_equal(registration_mask("flat"), expected)
    for zone, (x0, x1, y0, y1) in enumerate(bounds):
        local = np.zeros_like(expected)
        local[y0:y1, x0:x1] = (np.arange(x0, x1) % 2) * 128
        if zone in (0, 3, 12):
            assert np.array_equal(registration_mask(f"zone_{zone}"), local)
        expected |= local
    assert np.array_equal(registration_mask("grid"), expected)
    assert np.count_nonzero(expected) == 542720 // 2


def test_counts_use_entire_box_and_strict_threshold() -> None:
    frame = np.array([[5, 0, 0, 0], [0, 10, 0, 0], [0, 0, 0, 6]], dtype=np.uint8)
    stats = frame_stats(frame)
    assert stats["bright_bbox_xyxy_exclusive"] == [1, 1, 4, 3]
    assert stats["bright_bbox_mean_counts"] == pytest.approx(16 / 6)
    assert stats["mean"] == pytest.approx(21 / 12)
    assert frame_stats(frame * 0)["bright_bbox_mean_counts"] is None
    frame[0, 0] = 255
    assert frame_stats(frame)["saturated_fraction"] == pytest.approx(1 / 12)


def test_downscaled_png_is_decodable_and_uses_contrast(tmp_path: Path) -> None:
    frame = np.tile(np.arange(1001) % 70, (7, 1)).astype(np.uint8)
    path = tmp_path / "preview.png"
    save_preview(path, frame)
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", data[16:24]) == (501, 4)
    length = struct.unpack(">I", data[33:37])[0]
    rows = np.frombuffer(zlib.decompress(data[41 : 41 + length]), np.uint8).reshape(4, 502)
    assert not rows[:, 0].any()
    assert (rows[:, 1:].min(), rows[:, 1:].max()) == (0, 255)


@pytest.fixture
def bench(monkeypatch: pytest.MonkeyPatch) -> FakeBench:
    bench = FakeBench(slm_shape=(1152, 1920), camera_shape=(9, 11))
    monkeypatch.setattr(cli, "make_factories", lambda *args, **kwargs: bench.factories())
    return bench


def run_check(
    tmp_path: Path, answer: str = "yes\n", extra: tuple[str, ...] = ()
) -> tuple[int, dict[str, Any], Path, list[float], str]:
    out = io.StringIO()
    sleeps: list[float] = []
    code = cli.main(
        [
            "check",
            "registration",
            "--devices",
            "fake",
            "--state-dir",
            str(tmp_path),
            "--vpp",
            "15",
            "--return-vpp",
            "0.5",
            *extra,
        ],
        stdin=io.StringIO(answer),
        out=out,
        sleep=sleeps.append,
    )
    (folder,) = (tmp_path / "checks").iterdir()
    return code, json.loads((folder / "summary.json").read_text()), folder, sleeps, out.getvalue()


@pytest.mark.parametrize("initial", [0.0, 2.0, 15.0])
def test_successful_registration(
    tmp_path: Path, bench: FakeBench, monkeypatch: pytest.MonkeyPatch, initial: float
) -> None:
    bench.ch1_on = bool(initial)
    bench.frequency_hz = 7000
    bench.amplitude_vpp = initial
    captures: list[bool] = []
    capture = FakeCamera.capture

    def observe(camera: FakeCamera, *, after_mask: bool) -> Frame:
        captures.append(after_mask)
        return capture(camera, after_mask=after_mask)

    monkeypatch.setattr(FakeCamera, "capture", observe)
    code, report, folder, sleeps, text = run_check(tmp_path)
    assert code == 0 and report["status"] == "SUCCESS"
    assert text.count('Введите "yes"') == 1 and "330.8 s" in text
    assert captures == [True, False, False] * 5
    assert [s for s in sleeps if s >= 1] == [120, 60, 30, 120]
    assert len([s for s in sleeps if 0 < s < 1]) == 5
    writes = bench.calls("generator.set")
    assert writes == ([] if initial == 15 else ["generator.set_voltage(15.0, 7000.0)"]) + [
        "generator.set_output(False)",
        "generator.set_voltage(0.01, 7000.0)",
        "generator.set_voltage(0.5, 7000.0)",
    ]
    assert bench.ch1_on and bench.amplitude_vpp == 0.5
    assert bench.calls("laser.") == ["laser.open", "laser.status", "laser.close"]
    assert report["generator_readbacks"]["after_target"]["amplitude_vpp"] == 15
    final = report["generator_readbacks"]["after_return"]
    assert final["amplitude_vpp"] == 0.5 and final["frequency_hz"] == 7000 and final["ch1_on"]
    assert list(report["masks"]) == ["flat", "grid", "zone_0", "zone_3", "zone_12"]
    for group in report["masks"].values():
        means = []
        assert len(group["frames"]) == 3
        for f in group["frames"]:
            assert (folder / f["png"]).is_file()
            stats = frame_stats(np.load(folder / f["npy"]))
            assert all(f[k] == v for k, v in stats.items())
            means.append(stats["bright_bbox_mean_counts"])
        assert group["bright_bbox_mean_counts"] == pytest.approx(np.mean(means))
    stages = report["stages"]
    assert {
        "return_voltage.off_hold",
        "return_voltage.floor_hold",
        "return_voltage.target_hold",
        "after_return",
        "close_devices",
    } <= {s["stage"] for s in stages}
    for s in stages:
        assert datetime.fromisoformat(s["finished_at"]) >= datetime.fromisoformat(s["started_at"])
        assert s["elapsed_s"] >= 0
    # Loading the very same folder through generic 'run' still enforces the 10-frame cap.
    before = list(bench.journal)
    assert (
        cli.main(
            ["run", str(folder), "--devices", "fake", "--state-dir", str(tmp_path)],
            out=io.StringIO(),
            stdin=io.StringIO("yes\n"),
        )
        == cli.EXIT_REJECTED
    )
    assert bench.journal == before


@pytest.mark.parametrize(
    "answer,extra,status", [("no\n", (), "DECLINED"), ("", ("--dry-run",), "DRY_RUN")]
)
def test_no_writes_without_confirmation(
    tmp_path: Path, bench: FakeBench, answer: str, extra: tuple[str, ...], status: str
) -> None:
    _, report, _, _, _ = run_check(tmp_path, answer, extra)
    assert report["status"] == status
    assert bench.journal == (
        [] if extra else ["generator.open", "generator.status", "generator.close"]
    )


@pytest.mark.parametrize("failure", [RuntimeError("camera timeout"), KeyboardInterrupt()])
def test_capture_failure_turns_both_outputs_off(
    tmp_path: Path, bench: FakeBench, failure: BaseException
) -> None:
    bench.fail["camera.capture"] = failure
    code, report, _, _, _ = run_check(tmp_path)
    assert code in (cli.EXIT_FAILED, cli.EXIT_INTERRUPTED) and report["status"] == "PARTIAL"
    assert not bench.ch1_on and not bench.ch2_on
    assert not bench.calls("generator.set_voltage(0.5")
    assert any("error" in s for s in report["stages"])


@pytest.mark.parametrize("when", ["after_confirmation", "after_target", "after_return"])
def test_unexpected_readback_stops_the_sequence(
    tmp_path: Path, bench: FakeBench, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    status = FakeGenerator.status

    def drift(generator: FakeGenerator) -> Status:
        values = status(generator)
        if when == "after_confirmation" and len(bench.calls("generator.status")) == 2:
            values.update(ch1_on=True, amplitude_vpp=2.0, frequency_hz=7000)
        if when == "after_target" and values["amplitude_vpp"] == 15:
            values["amplitude_vpp"] = 14.0
        if when == "after_return" and values["amplitude_vpp"] == 0.5:
            values["ch1_on"] = False
        return values

    monkeypatch.setattr(FakeGenerator, "status", drift)
    code, report, _, _, _ = run_check(tmp_path)
    assert code == cli.EXIT_FAILED and when in report["generator_readbacks"]
    assert not bench.ch1_on and not bench.ch2_on
    if when == "after_confirmation":
        assert not bench.calls("generator.set") and not bench.calls("slm.open")
    if when == "after_target":
        assert not bench.calls("slm.show")


@pytest.mark.parametrize("target,final", [("15.01", "0.5"), ("15", "nan"), ("0.5", "0.5")])
def test_invalid_voltages_are_rejected_before_open(
    tmp_path: Path, bench: FakeBench, target: str, final: str
) -> None:
    code = cli.main(
        [
            "check",
            "registration",
            "--vpp",
            target,
            "--return-vpp",
            final,
            "--devices",
            "fake",
            "--state-dir",
            str(tmp_path),
        ],
        out=io.StringIO(),
    )
    assert code == cli.EXIT_REJECTED and not bench.journal
