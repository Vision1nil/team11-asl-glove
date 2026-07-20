from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from asl_glove.dataset_migration import DatasetMigrationError, migrate_legacy_runtime

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PathTrap:
    def __init__(self) -> None:
        self.touched = False

    def __fspath__(self) -> str:
        self.touched = True
        raise AssertionError("retired migration inspected a caller-provided path")


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        relative = str(path.relative_to(root)).encode()
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        if path.is_dir():
            digest.update(b"directory")
        elif path.is_symlink():
            digest.update(b"symlink")
            digest.update(path.readlink().as_posix().encode())
        else:
            payload = path.read_bytes()
            digest.update(b"file")
            digest.update(len(payload).to_bytes(8, "big"))
            digest.update(payload)
    return digest.hexdigest()


def _seed_roots(tmp_path: Path) -> tuple[Path, Path, Path]:
    data_root = tmp_path / "recordings"
    dataset_root = tmp_path / "datasets"
    model_root = tmp_path / "models"
    (data_root / "legacy-a").mkdir(parents=True)
    (data_root / "legacy-a" / "samples.csv").write_bytes(b"legacy samples\n")
    (dataset_root / "legacy-registry").mkdir(parents=True)
    (dataset_root / "legacy-registry" / "metadata.json").write_bytes(b'{"legacy":true}\n')
    (model_root / "legacy-model").mkdir(parents=True)
    (model_root / "legacy-model" / "model.joblib").write_bytes(b"legacy model")
    return data_root, dataset_root, model_root


@pytest.mark.parametrize("apply", [False, True])
def test_retired_migration_fails_before_inspecting_any_path(apply: bool) -> None:
    data_root = PathTrap()
    dataset_root = PathTrap()
    model_root = PathTrap()

    with pytest.raises(DatasetMigrationError) as retired:
        migrate_legacy_runtime(
            data_root=data_root,  # type: ignore[arg-type]
            dataset_root=dataset_root,  # type: ignore[arg-type]
            model_root=model_root,  # type: ignore[arg-type]
            apply=apply,
        )

    assert retired.value.code == "legacy_migration_retired"
    assert data_root.touched is False
    assert dataset_root.touched is False
    assert model_root.touched is False


@pytest.mark.parametrize("apply", [False, True])
def test_retired_migration_leaves_all_roots_byte_identical(
    tmp_path: Path,
    apply: bool,
) -> None:
    data_root, dataset_root, model_root = _seed_roots(tmp_path)
    before = tuple(_tree_digest(root) for root in (data_root, dataset_root, model_root))

    with pytest.raises(DatasetMigrationError) as retired:
        migrate_legacy_runtime(
            data_root=data_root,
            dataset_root=dataset_root,
            model_root=model_root,
            apply=apply,
        )

    assert retired.value.code == "legacy_migration_retired"
    assert tuple(_tree_digest(root) for root in (data_root, dataset_root, model_root)) == before


def test_cli_requires_an_explicit_mode(tmp_path: Path) -> None:
    data_root, dataset_root, model_root = _seed_roots(tmp_path)
    script = PROJECT_ROOT / "scripts/migrate_dataset_registry.py"
    command = [
        sys.executable,
        str(script),
        "--data-root",
        str(data_root),
        "--dataset-root",
        str(dataset_root),
        "--model-root",
        str(model_root),
    ]

    missing_mode = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert missing_mode.returncode == 2


@pytest.mark.parametrize("mode", ["--dry-run", "--apply"])
def test_cli_modes_return_stable_retirement_json_without_mutation(
    tmp_path: Path,
    mode: str,
) -> None:
    data_root, dataset_root, model_root = _seed_roots(tmp_path)
    before = tuple(_tree_digest(root) for root in (data_root, dataset_root, model_root))
    script = PROJECT_ROOT / "scripts/migrate_dataset_registry.py"

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--data-root",
            str(data_root),
            "--dataset-root",
            str(dataset_root),
            "--model-root",
            str(model_root),
            mode,
        ],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert result.stdout == ""
    assert json.loads(result.stderr)["code"] == "legacy_migration_retired"
    assert tuple(_tree_digest(root) for root in (data_root, dataset_root, model_root)) == before
