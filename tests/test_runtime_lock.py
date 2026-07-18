from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def locking() -> ModuleType:
    try:
        return importlib.import_module("asl_glove.runtime_lock")
    except ModuleNotFoundError as exc:
        pytest.fail(f"runtime process lock is not implemented: {exc}")


def test_runtime_lock_is_exclusive_and_releases_cleanly(
    tmp_path: Path,
    locking: ModuleType,
) -> None:
    lock_path = tmp_path / ".asl-glove.lock"

    first = locking.RuntimeProcessLock.acquire(lock_path, "dashboard")
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    assert payload["purpose"] == "dashboard"
    assert isinstance(payload["pid"], int)
    with pytest.raises(locking.RuntimeLockError) as busy:
        locking.RuntimeProcessLock.acquire(lock_path, "migration")
    assert busy.value.code == "runtime_busy"

    first.close()
    with locking.RuntimeProcessLock.acquire(lock_path, "migration") as second:
        assert second.path == lock_path


def test_process_exit_releases_the_kernel_lock(
    tmp_path: Path,
    locking: ModuleType,
) -> None:
    lock_path = tmp_path / ".asl-glove.lock"
    code = """
import sys
from pathlib import Path
from asl_glove.runtime_lock import RuntimeProcessLock

lock = RuntimeProcessLock.acquire(Path(sys.argv[1]), "child")
print("acquired", flush=True)
sys.stdin.readline()
"""
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(lock_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "acquired"
        with pytest.raises(locking.RuntimeLockError) as busy:
            locking.RuntimeProcessLock.acquire(lock_path, "parent")
        assert busy.value.code == "runtime_busy"
    finally:
        if child.stdin is not None:
            child.stdin.close()
        child.wait(timeout=5)

    with locking.RuntimeProcessLock.acquire(lock_path, "parent"):
        pass


def test_runtime_lock_rejects_relative_symlink_and_directory_paths(
    tmp_path: Path,
    locking: ModuleType,
) -> None:
    with pytest.raises(locking.RuntimeLockError) as relative:
        locking.RuntimeProcessLock.acquire(Path("relative.lock"), "test")
    assert relative.value.code == "invalid_lock_path"

    target = tmp_path / "target.lock"
    target.touch()
    symlink = tmp_path / "linked.lock"
    symlink.symlink_to(target)
    with pytest.raises(locking.RuntimeLockError) as linked:
        locking.RuntimeProcessLock.acquire(symlink, "test")
    assert linked.value.code == "invalid_lock_path"

    directory = tmp_path / "directory.lock"
    directory.mkdir()
    with pytest.raises(locking.RuntimeLockError) as wrong_type:
        locking.RuntimeProcessLock.acquire(directory, "test")
    assert wrong_type.value.code == "invalid_lock_path"


def test_runtime_lock_rejects_a_symlinked_parent_component(
    tmp_path: Path,
    locking: ModuleType,
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)

    with pytest.raises(locking.RuntimeLockError) as invalid:
        locking.RuntimeProcessLock.acquire(linked / ".asl-glove.lock", "test")

    assert invalid.value.code == "invalid_lock_path"
