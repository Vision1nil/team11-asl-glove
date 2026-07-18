from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

import pytest

from asl_glove.dataset import scan_recording_ids
from asl_glove.dataset_registry import load_dataset
from asl_glove.features import LEAN_FULL_RANGE_ADC_PROFILE
from asl_glove.model_artifacts import load_current_model, publish_model
from asl_glove.modeling import train_model
from asl_glove.protocol import SensorPacket
from asl_glove.recordings import Recording, save_recording
from asl_glove.runtime_lock import RuntimeLockError, RuntimeProcessLock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_DATASET_ID = "legacy-abc"


@dataclass(frozen=True, slots=True)
class NestedLegacyRuntime:
    root: Path
    data_root: Path
    dataset_root: Path
    model_root: Path
    model_ids: tuple[str, ...]
    active_model_id: str
    subset_ids: tuple[tuple[str, ...], ...]
    all_ids: tuple[str, ...]


@pytest.fixture
def migration() -> ModuleType:
    try:
        return importlib.import_module("asl_glove.dataset_migration")
    except ModuleNotFoundError as exc:
        pytest.fail(f"dataset migration is not implemented: {exc}")


def _packets(offset: int) -> tuple[SensorPacket, ...]:
    return tuple(
        SensorPacket(
            schema_version=1,
            boot_id=71,
            sequence=index,
            timestamp_ms=index * 100,
            flex=tuple(250 + channel * 250 + offset + index for channel in range(5)),
        )
        for index in range(30)
    )


def _recording_ids(per_label: int, *, start: int = 0) -> tuple[str, ...]:
    return tuple(
        sorted(
            f"legacy-{label.lower()}-{index:02d}"
            for label in ("A", "B", "C")
            for index in range(start, start + per_label)
        )
    )


@pytest.fixture(scope="module")
def nested_legacy_base(tmp_path_factory: pytest.TempPathFactory) -> NestedLegacyRuntime:
    root = tmp_path_factory.mktemp("nested-legacy")
    data_root = root / "recordings"
    dataset_root = root / "datasets"
    model_root = root / "models"
    label_offsets = {"A": 0, "B": 900, "C": 1800}
    for label in ("A", "B", "C"):
        for index in range(8):
            save_recording(
                Recording(
                    recording_id=f"legacy-{label.lower()}-{index:02d}",
                    session_id=f"legacy-session-{label.lower()}",
                    label=label,
                    calibration_id=LEAN_FULL_RANGE_ADC_PROFILE.calibration_id,
                    started_at=datetime(2026, 7, 17, 10, index, tzinfo=UTC),
                    packets=_packets(label_offsets[label] + index * 5),
                ),
                data_root,
            )

    model_ids: list[str] = []
    subset_ids: list[tuple[str, ...]] = []
    for sequence, per_label in enumerate((5, 6, 7), start=1):
        ids = _recording_ids(per_label)
        result = train_model(scan_recording_ids(data_root, ids).require_clean())
        model_id = f"legacy-model-{sequence:02d}"
        publish_model(
            result,
            model_root,
            model_id=model_id,
            created_at=datetime(2026, 7, 17, 12, sequence, tzinfo=UTC),
        )
        model_ids.append(model_id)
        subset_ids.append(ids)

    return NestedLegacyRuntime(
        root=root,
        data_root=data_root,
        dataset_root=dataset_root,
        model_root=model_root,
        model_ids=tuple(model_ids),
        active_model_id=model_ids[-1],
        subset_ids=tuple(subset_ids),
        all_ids=_recording_ids(8),
    )


def _copy_runtime(base: NestedLegacyRuntime, destination: Path) -> NestedLegacyRuntime:
    shutil.copytree(base.root, destination)
    return NestedLegacyRuntime(
        root=destination,
        data_root=destination / "recordings",
        dataset_root=destination / "datasets",
        model_root=destination / "models",
        model_ids=base.model_ids,
        active_model_id=base.active_model_id,
        subset_ids=base.subset_ids,
        all_ids=base.all_ids,
    )


def _file_hashes(root: Path) -> dict[str, str]:
    if not root.exists():
        return {}
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _run_migration(
    migration: ModuleType,
    runtime: NestedLegacyRuntime,
    *,
    apply: bool,
):
    return migration.migrate_legacy_runtime(
        data_root=runtime.data_root,
        dataset_root=runtime.dataset_root,
        model_root=runtime.model_root,
        apply=apply,
    )


def test_dry_run_discovers_dynamic_nested_runtime_without_writing(
    tmp_path: Path,
    migration: ModuleType,
    nested_legacy_base: NestedLegacyRuntime,
) -> None:
    runtime = _copy_runtime(nested_legacy_base, tmp_path / "runtime")
    data_before = _file_hashes(runtime.data_root)
    models_before = _file_hashes(runtime.model_root)

    report = _run_migration(migration, runtime, apply=False)

    assert report.applied is False
    assert report.changed is True
    assert report.dataset_id == LEGACY_DATASET_ID
    assert report.recording_count == 24
    assert report.model_count == 3
    assert report.active_model_id == runtime.active_model_id
    assert tuple(len(item.recording_ids) for item in report.revisions) == (15, 18, 21, 24)
    assert tuple(item.model_id for item in report.models) == runtime.model_ids
    assert not runtime.dataset_root.exists()
    assert _file_hashes(runtime.data_root) == data_before
    assert _file_hashes(runtime.model_root) == models_before


def test_apply_is_lossless_compatible_and_idempotent(
    tmp_path: Path,
    migration: ModuleType,
    nested_legacy_base: NestedLegacyRuntime,
) -> None:
    runtime = _copy_runtime(nested_legacy_base, tmp_path / "runtime")
    data_before = _file_hashes(runtime.data_root)
    models_before = _file_hashes(runtime.model_root)
    current_model_pointer = (runtime.model_root / "current.json").read_bytes()

    first = _run_migration(migration, runtime, apply=True)

    loaded = load_dataset(runtime.dataset_root, LEGACY_DATASET_ID)
    assert first.applied is True
    assert first.changed is True
    assert loaded.revision.recording_ids == runtime.all_ids
    assert len(tuple((runtime.dataset_root / LEGACY_DATASET_ID / "revisions").glob("*.json"))) == 4
    active_pointer = json.loads((runtime.dataset_root / "active.json").read_text(encoding="utf-8"))
    assert active_pointer["dataset_id"] == LEGACY_DATASET_ID
    assert active_pointer["revision_id"] == loaded.revision.revision_id
    assert _file_hashes(runtime.data_root) == data_before
    assert _file_hashes(runtime.model_root) == models_before
    assert (runtime.model_root / "current.json").read_bytes() == current_model_pointer

    active_mapping = next(item for item in first.models if item.model_id == runtime.active_model_id)
    scoped = scan_recording_ids(runtime.data_root, active_mapping.recording_ids)
    loaded_model = load_current_model(
        runtime.model_root,
        scoped,
        LEAN_FULL_RANGE_ADC_PROFILE,
    )
    assert loaded_model.manifest.model_id == runtime.active_model_id

    registry_before = _file_hashes(runtime.dataset_root)
    second = _run_migration(migration, runtime, apply=True)
    assert second.applied is True
    assert second.changed is False
    assert _file_hashes(runtime.dataset_root) == registry_before


def test_fingerprint_tampering_blocks_before_registry_publication(
    tmp_path: Path,
    migration: ModuleType,
    nested_legacy_base: NestedLegacyRuntime,
) -> None:
    runtime = _copy_runtime(nested_legacy_base, tmp_path / "runtime")
    manifest_path = runtime.model_root / runtime.model_ids[0] / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["dataset"]["fingerprint"] = "0" * 64
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(migration.DatasetMigrationError) as invalid:
        _run_migration(migration, runtime, apply=True)

    assert invalid.value.code == "fingerprint_mismatch"
    assert not runtime.dataset_root.exists()


def test_non_nested_model_provenance_is_rejected(
    tmp_path: Path,
    migration: ModuleType,
    nested_legacy_base: NestedLegacyRuntime,
) -> None:
    runtime = _copy_runtime(nested_legacy_base, tmp_path / "runtime")
    alternate_ids = _recording_ids(5, start=1)
    alternate = train_model(scan_recording_ids(runtime.data_root, alternate_ids).require_clean())
    publish_model(
        alternate,
        runtime.model_root,
        model_id="legacy-model-alternate",
        created_at=datetime(2026, 7, 17, 13, 0, tzinfo=UTC),
    )

    with pytest.raises(migration.DatasetMigrationError) as ambiguous:
        _run_migration(migration, runtime, apply=True)

    assert ambiguous.value.code == "ambiguous_provenance"
    assert not runtime.dataset_root.exists()


def test_migration_refuses_to_run_while_runtime_lock_is_held(
    tmp_path: Path,
    migration: ModuleType,
    nested_legacy_base: NestedLegacyRuntime,
) -> None:
    runtime = _copy_runtime(nested_legacy_base, tmp_path / "runtime")
    lock_path = runtime.root / ".asl-glove.lock"

    with (
        RuntimeProcessLock.acquire(lock_path, "dashboard"),
        pytest.raises(RuntimeLockError) as busy,
    ):
        _run_migration(migration, runtime, apply=False)

    assert busy.value.code == "runtime_busy"
    assert not runtime.dataset_root.exists()


def test_interruption_before_active_pointer_is_recoverable(
    tmp_path: Path,
    migration: ModuleType,
    nested_legacy_base: NestedLegacyRuntime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _copy_runtime(nested_legacy_base, tmp_path / "runtime")
    real_write = migration._write_active_pointer

    def interrupt(*args: object, **kwargs: object) -> None:
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(migration, "_write_active_pointer", interrupt)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        _run_migration(migration, runtime, apply=True)

    assert (runtime.dataset_root / LEGACY_DATASET_ID).is_dir()
    assert not (runtime.dataset_root / "active.json").exists()

    monkeypatch.setattr(migration, "_write_active_pointer", real_write)
    recovered = _run_migration(migration, runtime, apply=True)
    assert recovered.changed is True
    assert (runtime.dataset_root / "active.json").is_file()


def test_cli_requires_explicit_mode_and_emits_json_dry_run(
    tmp_path: Path,
    migration: ModuleType,
    nested_legacy_base: NestedLegacyRuntime,
) -> None:
    runtime = _copy_runtime(nested_legacy_base, tmp_path / "runtime")
    script = PROJECT_ROOT / "scripts/migrate_dataset_registry.py"
    assert script.is_file()
    command = [
        sys.executable,
        str(script),
        "--data-root",
        str(runtime.data_root),
        "--dataset-root",
        str(runtime.dataset_root),
        "--model-root",
        str(runtime.model_root),
    ]

    missing_mode = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert missing_mode.returncode == 2

    dry_run = subprocess.run(
        [*command, "--dry-run"],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert dry_run.returncode == 0, dry_run.stderr
    payload = json.loads(dry_run.stdout)
    assert payload["recording_count"] == 24
    assert payload["model_count"] == 3
    assert payload["applied"] is False
    assert not runtime.dataset_root.exists()
