"""Make sure only one bridge runs per user.

A second launch should not start a second set of servers (they'd fight over
ports 7860/11434 and could double-provision a GPU). It reads the running
instance's info so the launcher can just open the browser instead.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import IO, Any

from ..config import data_dir


class AlreadyRunning(RuntimeError):
    def __init__(self, info: dict[str, Any]):
        super().__init__(f"Colab-Ollama Bridge is already running (pid {info.get('pid', '?')})")
        self.info = info


class SingleInstance:
    """OS-level exclusive lock on a file; released automatically if the process dies."""

    def __init__(self, path: Path | None = None):
        self.path = path or (data_dir() / "instance.lock")
        self.info_path = self.path.with_suffix(".json")
        self._fh: IO[str] | None = None

    def acquire(self, info: dict[str, Any] | None = None) -> None:
        fh = open(self.path, "a+")  # noqa: SIM115 - held open for the life of the process
        try:
            _lock(fh)
        except OSError:
            fh.close()
            raise AlreadyRunning(self.read_info()) from None
        self._fh = fh
        self.info_path.write_text(json.dumps({"pid": os.getpid(), **(info or {})}), encoding="utf-8")

    def read_info(self) -> dict[str, Any]:
        try:
            return json.loads(self.info_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def release(self) -> None:
        if self._fh is None:
            return
        try:
            _unlock(self._fh)
        finally:
            self._fh.close()
            self._fh = None
            self.info_path.unlink(missing_ok=True)

    def __enter__(self) -> SingleInstance:
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


if sys.platform == "win32":
    import msvcrt

    def _lock(fh: IO[str]) -> None:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(fh: IO[str]) -> None:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock(fh: IO[str]) -> None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(fh: IO[str]) -> None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
