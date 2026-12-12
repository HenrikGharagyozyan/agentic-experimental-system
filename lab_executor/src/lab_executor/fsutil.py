"""File operations that survive Windows: atomic writes and renames with retries.

On Windows a rename (of a file over another, or of a directory) fails with
PermissionError while any file involved is open in another process: an antivirus scan,
Explorer's preview, a search indexer. These locks are short, so a few retries with a short
pause usually succeed; if they do not, the error names the path and the likely cause.
"""

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

RETRIES = 10
PAUSE_S = 0.2


class FileBusyError(OSError):
    """A rename still failed after all retries (a file is held open by another program)."""


def _retry(action: Callable[[], None], what: str, sleep: Callable[[float], None]) -> None:
    last: Optional[OSError] = None
    for attempt in range(RETRIES):
        try:
            action()
            return
        except PermissionError as exc:  # Windows: the target or a file inside it is open
            last = exc
            if attempt + 1 < RETRIES:
                sleep(PAUSE_S)
    raise FileBusyError(
        f"{what} failed {RETRIES} times in {RETRIES * PAUSE_S:.0f} s: a file is held open by "
        "another program (antivirus, Explorer preview, an editor). Close it and retry. "
        f"Last error: {last}"
    )


def replace(src: Path, dst: Path, sleep: Callable[[float], None] = time.sleep) -> None:
    """os.replace with retries: atomic on one volume, the reader never sees half a file."""
    _retry(lambda: os.replace(src, dst), f"renaming {src} -> {dst}", sleep)


def rename_dir(src: Path, dst: Path, sleep: Callable[[float], None] = time.sleep) -> None:
    """Rename a directory with retries; dst must not exist (never merges two folders)."""
    if dst.exists():
        raise FileExistsError(f"{dst} already exists")
    _retry(lambda: os.rename(src, dst), f"renaming folder {src} -> {dst}", sleep)


def write_text_atomic(path: Path, text: str, sleep: Callable[[float], None] = time.sleep) -> None:
    """Write next to the target, flush to disk, then replace: all or nothing."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    replace(tmp, path, sleep)


def write_json_atomic(path: Path, data: Any, sleep: Callable[[float], None] = time.sleep) -> None:
    write_text_atomic(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n", sleep)
