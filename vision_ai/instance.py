"""One running gate system per data folder.

Two copies sharing a database would both open the cameras and log every vehicle twice. The lock is
an OS file lock, so it is released automatically if the process crashes.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import IO


class AlreadyRunningError(RuntimeError):
    pass


class InstanceLock:
    def __init__(self, data_dir: Path) -> None:
        self.path = Path(data_dir) / "vision_ai.lock"
        self._fh: IO[str] | None = None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Held open for the whole run, so no `with` block.
        fh = open(self.path, "a+", encoding="utf-8")  # noqa: SIM115  # pylint: disable=consider-using-with
        try:
            if sys.platform == "win32":
                import msvcrt  # noqa: PLC0415  # pylint: disable=import-outside-toplevel,import-error

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl  # noqa: PLC0415  # pylint: disable=import-outside-toplevel,import-error

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            fh.close()
            raise AlreadyRunningError(
                f"VISION AI is already running with data folder {self.path.parent}"
            ) from exc
        self._fh = fh

    def release(self) -> None:
        if self._fh is None:
            return
        try:
            if sys.platform == "win32":
                import msvcrt  # noqa: PLC0415  # pylint: disable=import-outside-toplevel,import-error

                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        self._fh.close()
        self._fh = None

    def __enter__(self) -> InstanceLock:
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()
