"""One lab executor per PC: an exclusively created lock file in the state folder.

Lab rule: no parallel access to the SLM SDK. The lock only stops a second copy of our own
executor; the lab's scripts do not know it (open question 35).
"""

import json
import os
from pathlib import Path
from types import TracebackType
from typing import Optional

from lab_executor.result import now_iso

LOCK_FILE = "executor.lock"


class LockBusy(RuntimeError):
    """Another executor holds the lock (or a crashed one left it behind)."""


class ExecutorLock:
    def __init__(self, state_dir: Path) -> None:
        self.path = state_dir / LOCK_FILE
        self.held = False

    def __enter__(self) -> "ExecutorLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                owner = self.path.read_text(encoding="utf-8").strip()
            except OSError:
                owner = "unreadable"
            raise LockBusy(
                f"another lab executor holds {self.path} ({owner}). If no executor is running "
                "(it crashed), make sure of that in the Task Manager, then delete the file."
            ) from None
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps({"pid": os.getpid(), "since": now_iso()}))
        self.held = True
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        if self.held:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
            self.held = False
