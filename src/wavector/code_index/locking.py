"""Cross-process write lock for the shared code-index SQLite database.

``flock`` is released by the kernel when a process dies, so there are no stale
lock files to recover. One CodeIndex instance owns one fd and a depth counter,
making the lock re-entrant (``auto_sync_project`` calls ``sync_files``; both
write and must not self-deadlock).
"""

from __future__ import annotations

import fcntl
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


class ReentrantFileLock:
    """Exclusive cross-process flock that is safe to nest in one process."""

    def __init__(self, lock_path: Path, timeout_sec: float = 30.0) -> None:
        self.lock_path = Path(lock_path)
        self.timeout_sec = max(0.0, float(timeout_sec))
        self._fd: int | None = None
        self._depth = 0

    @contextmanager
    def hold(self) -> Iterator[None]:
        if self._depth > 0:
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
            return

        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        deadline = time.monotonic() + self.timeout_sec
        acquired = False
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"index write lock timeout: {self.lock_path}")
                    time.sleep(0.05)
            self._fd = fd
            self._depth = 1
            yield
        finally:
            self._depth = 0
            self._fd = None
            if acquired:
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
