"""OS-backed process lock for all mutable ASL glove runtime operations."""

from __future__ import annotations

import errno
import fcntl
import json
import os
import stat
from contextlib import suppress
from pathlib import Path
from types import TracebackType


class RuntimeLockError(RuntimeError):
    """Raised when the runtime lock path is unsafe or already held."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _validate_path(path: Path) -> None:
    if not path.is_absolute():
        raise RuntimeLockError("invalid_lock_path", "Runtime lock path must be absolute")
    current = Path(path.anchor)
    for component in path.parts[1:]:
        current /= component
        try:
            mode = os.lstat(current).st_mode
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise RuntimeLockError(
                "invalid_lock_path",
                f"Could not inspect runtime lock path {current}: {exc}",
            ) from exc
        if stat.S_ISLNK(mode):
            raise RuntimeLockError(
                "invalid_lock_path",
                f"Runtime lock path cannot contain symlinks: {current}",
            )
    if path.exists() and not path.is_file():
        raise RuntimeLockError(
            "invalid_lock_path",
            "Runtime lock path must be a regular file",
        )


class RuntimeProcessLock:
    """One non-blocking exclusive advisory lock held by an open file descriptor."""

    __slots__ = ("_closed", "_descriptor", "path", "purpose")

    def __init__(self, path: Path, purpose: str, descriptor: int) -> None:
        self.path = path
        self.purpose = purpose
        self._descriptor = descriptor
        self._closed = False

    @classmethod
    def acquire(cls, path: Path, purpose: str) -> RuntimeProcessLock:
        path = Path(path)
        _validate_path(path)
        if not purpose.strip():
            raise RuntimeLockError("invalid_purpose", "Runtime lock purpose is required")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeLockError(
                "invalid_lock_path",
                f"Could not create runtime lock directory: {exc}",
            ) from exc
        _validate_path(path)

        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0)
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            descriptor = os.open(path, flags, 0o600)
        except OSError as exc:
            raise RuntimeLockError(
                "invalid_lock_path",
                f"Could not open runtime lock: {exc}",
            ) from exc
        try:
            mode = os.fstat(descriptor).st_mode
            if not stat.S_ISREG(mode):
                raise RuntimeLockError(
                    "invalid_lock_path",
                    "Runtime lock path must be a regular file",
                )
            os.fchmod(descriptor, 0o600)
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in {errno.EACCES, errno.EAGAIN}:
                    raise RuntimeLockError(
                        "runtime_busy",
                        f"ASL glove runtime is already locked; cannot start {purpose}",
                    ) from exc
                raise

            payload = (
                json.dumps(
                    {"pid": os.getpid(), "purpose": purpose.strip()},
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            ).encode()
            os.ftruncate(descriptor, 0)
            os.write(descriptor, payload)
            os.fsync(descriptor)
            return cls(path=path, purpose=purpose.strip(), descriptor=descriptor)
        except Exception:
            os.close(descriptor)
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            fcntl.flock(self._descriptor, fcntl.LOCK_UN)
        finally:
            os.close(self._descriptor)

    def __enter__(self) -> RuntimeProcessLock:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()
