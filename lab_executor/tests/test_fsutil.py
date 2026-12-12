"""Atomic writes and renames that retry while Windows holds a file open."""

import json
import os
from pathlib import Path

import pytest

from lab_executor import fsutil


def test_atomic_json_write_leaves_no_temp_file(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    fsutil.write_json_atomic(path, {"a": 1, "text": "ок"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1, "text": "ок"}
    assert [p.name for p in tmp_path.iterdir()] == ["result.json"]


def test_rename_retries_while_a_file_is_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = tmp_path / "batch.tmp", tmp_path / "batch"
    src.mkdir()
    real_rename = os.rename
    failures = [2]

    def busy_twice(a: Path, b: Path) -> None:
        if failures[0]:
            failures[0] -= 1
            raise PermissionError(32, "The process cannot access the file")
        real_rename(a, b)

    monkeypatch.setattr(os, "rename", busy_twice)
    pauses: list[float] = []
    fsutil.rename_dir(src, dst, sleep=pauses.append)
    assert dst.is_dir() and not src.exists()
    assert pauses == [fsutil.PAUSE_S, fsutil.PAUSE_S]


def test_rename_gives_a_clear_error_when_always_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "batch.tmp"
    src.mkdir()

    def always_busy(a: Path, b: Path) -> None:
        raise PermissionError(32, "busy")

    monkeypatch.setattr(os, "rename", always_busy)
    with pytest.raises(fsutil.FileBusyError, match="antivirus") as info:
        fsutil.rename_dir(src, tmp_path / "batch", sleep=lambda s: None)
    assert str(src) in str(info.value)


def test_rename_never_merges_into_an_existing_folder(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with pytest.raises(FileExistsError):
        fsutil.rename_dir(tmp_path / "a", tmp_path / "b")
