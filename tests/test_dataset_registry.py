from __future__ import annotations

import importlib
import inspect
import json
import os
import shutil
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import ModuleType

import pytest
from motion_fixtures import (
    TEST_CALIBRATION,
    TEST_IMU_PROFILE_ID,
    motion_recording,
)

from asl_glove.calibration import CalibrationProfile
from asl_glove.motion import MOTION_LABELS
from asl_glove.motion_dataset import scan_motion_recording_ids
from asl_glove.motion_features import MOTION_FEATURE_SCHEMA_NAME, MOTION_FEATURE_SCHEMA_VERSION
from asl_glove.motion_recordings import save_motion_recording


@pytest.fixture
def registry() -> ModuleType:
    try:
        return importlib.import_module("asl_glove.dataset_registry")
    except ModuleNotFoundError as exc:
        pytest.fail(f"dataset registry is not implemented: {exc}")


def create_dataset(registry: ModuleType, root: Path, name: str):
    return registry.create_dataset(
        root,
        name,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )


def load_dataset(registry: ModuleType, root: Path, dataset_id: str):
    return registry.load_dataset(
        root,
        dataset_id,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )


def list_datasets(registry: ModuleType, root: Path):
    return registry.list_datasets(
        root,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )


def append_recording(
    registry: ModuleType,
    dataset_root: Path,
    data_root: Path,
    dataset_id: str,
    recording_id: str,
):
    return registry.append_recording(
        dataset_root,
        data_root,
        dataset_id,
        recording_id,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )


def save(root: Path, recording_id: str, label: str, offset: int = 0) -> Path:
    return save_motion_recording(
        motion_recording(
            recording_id=recording_id,
            label=label,
            flex_offset=offset,
        ),
        root,
    )


def test_create_load_and_list_empty_immutable_dataset(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    dataset_root = tmp_path / "datasets"

    metadata = create_dataset(registry, dataset_root, "  July glove test  ")
    loaded = load_dataset(registry, dataset_root, metadata.dataset_id)
    catalog = list_datasets(registry, dataset_root).require_clean()

    assert metadata.display_name == "July glove test"
    assert metadata.source == "live_glove"
    assert metadata.labels == MOTION_LABELS
    assert metadata.calibration_id == TEST_CALIBRATION.calibration_id
    assert metadata.imu_profile_id == TEST_IMU_PROFILE_ID
    assert metadata.feature_schema_name == MOTION_FEATURE_SCHEMA_NAME
    assert metadata.feature_schema_version == MOTION_FEATURE_SCHEMA_VERSION
    assert metadata.created_at.tzinfo is not None
    assert metadata.created_at.utcoffset().total_seconds() == 0
    assert loaded.metadata == metadata
    assert loaded.revision.dataset_id == metadata.dataset_id
    assert loaded.revision.parent_revision_id is None
    assert loaded.revision.recording_ids == ()
    assert loaded.revision.counts == (0, 0, 0, 0, 0, 0)
    assert (
        loaded.revision.data_fingerprint
        == scan_motion_recording_ids(
            dataset_root,
            (),
            TEST_CALIBRATION,
            imu_profile_id=TEST_IMU_PROFILE_ID,
        ).fingerprint
    )
    assert catalog.datasets == (loaded,)
    with pytest.raises(FrozenInstanceError):
        metadata.display_name = "changed"  # type: ignore[misc]

    dataset_path = dataset_root / metadata.dataset_id
    metadata_payload = json.loads((dataset_path / "metadata.json").read_text(encoding="utf-8"))
    pointer = json.loads((dataset_path / "current.json").read_text(encoding="utf-8"))
    revision_payload = json.loads(
        (dataset_path / "revisions" / f"{loaded.revision.revision_id}.json").read_text(
            encoding="utf-8"
        )
    )
    assert metadata_payload == {
        "dataset_schema_version": 2,
        "dataset_id": metadata.dataset_id,
        "display_name": "July glove test",
        "created_at": metadata.created_at.isoformat(),
        "source": "live_glove",
        "labels": list(MOTION_LABELS),
        "calibration_id": TEST_CALIBRATION.calibration_id,
        "imu_profile_id": TEST_IMU_PROFILE_ID,
        "feature_schema_name": MOTION_FEATURE_SCHEMA_NAME,
        "feature_schema_version": MOTION_FEATURE_SCHEMA_VERSION,
    }
    assert pointer["dataset_pointer_schema_version"] == 2
    assert pointer["dataset_id"] == metadata.dataset_id
    assert pointer["revision_id"] == loaded.revision.revision_id
    assert pointer["revision_sha256"] == loaded.revision.revision_sha256
    assert revision_payload["dataset_revision_schema_version"] == 2
    assert revision_payload["dataset_id"] == metadata.dataset_id
    assert revision_payload["parent_revision_id"] is None
    assert revision_payload["recording_ids"] == []
    assert revision_payload["counts"] == {label: 0 for label in MOTION_LABELS}
    assert revision_payload["data_fingerprint"] == loaded.revision.data_fingerprint
    assert sorted(path.name for path in dataset_path.iterdir()) == [
        "current.json",
        "metadata.json",
        "revisions",
    ]


@pytest.mark.parametrize("display_name", ["", "   ", "x" * 81, "bad\nname"])
def test_create_rejects_invalid_display_names_without_publishing(
    tmp_path: Path,
    registry: ModuleType,
    display_name: str,
) -> None:
    dataset_root = tmp_path / "datasets"

    with pytest.raises(registry.DatasetRegistryError) as invalid:
        create_dataset(registry, dataset_root, display_name)

    assert invalid.value.code == "invalid_display_name"
    assert not dataset_root.exists() or list(dataset_root.iterdir()) == []


def test_registry_rejects_relative_roots_symlink_components_and_unsafe_ids(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    with pytest.raises(registry.DatasetRegistryError) as relative:
        create_dataset(registry, Path("relative/datasets"), "Relative")
    assert relative.value.code == "invalid_dataset_root"

    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)
    with pytest.raises(registry.DatasetRegistryError) as symlink:
        create_dataset(registry, linked / "datasets", "Linked")
    assert symlink.value.code == "invalid_dataset_root"

    with pytest.raises(registry.DatasetRegistryError) as unsafe:
        load_dataset(registry, tmp_path / "datasets", "../escape")
    assert unsafe.value.code == "invalid_dataset_id"


def test_registry_apis_require_explicit_calibration_and_imu_identity(
    registry: ModuleType,
) -> None:
    for name in (
        "create_dataset",
        "load_dataset",
        "load_dataset_revision",
        "resolve_dataset_revision",
        "dataset_recording_ids",
        "delete_dataset_storage",
        "load_active_dataset",
        "activate_dataset",
        "list_datasets",
        "inspect_recording_ownership",
        "append_recording",
    ):
        signature = inspect.signature(getattr(registry, name))
        assert signature.parameters["profile"].default is inspect.Parameter.empty
        imu_parameter = signature.parameters["imu_profile_id"]
        assert imu_parameter.default is inspect.Parameter.empty
        assert imu_parameter.kind is inspect.Parameter.KEYWORD_ONLY


def test_profile_mismatches_are_rejected_before_dataset_use(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    dataset_root = tmp_path / "datasets"
    metadata = create_dataset(registry, dataset_root, "Identity bound")
    different_profile = CalibrationProfile.from_references(
        straight=(301, 1000, 1100, 1800, 1900),
        bent=(1301, 0, 2100, 800, 2900),
    )

    with pytest.raises(registry.DatasetRegistryError) as calibration:
        registry.load_dataset(
            dataset_root,
            metadata.dataset_id,
            different_profile,
            imu_profile_id=TEST_IMU_PROFILE_ID,
        )
    with pytest.raises(registry.DatasetRegistryError) as imu:
        registry.load_dataset(
            dataset_root,
            metadata.dataset_id,
            TEST_CALIBRATION,
            imu_profile_id="different-imu-profile",
        )
    catalog = registry.list_datasets(
        dataset_root,
        different_profile,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )

    assert calibration.value.code == "dataset_incompatible"
    assert imu.value.code == "dataset_incompatible"
    assert [issue.code for issue in catalog.issues] == ["dataset_incompatible"]

    invalid_root = tmp_path / "invalid-imu"
    with pytest.raises(registry.DatasetRegistryError) as invalid_imu:
        registry.create_dataset(
            invalid_root,
            "Invalid IMU",
            TEST_CALIBRATION,
            imu_profile_id="../escape",
        )
    assert invalid_imu.value.code == "invalid_imu_profile_id"
    assert not invalid_root.exists()


@pytest.mark.parametrize(
    "legacy_target",
    ["metadata", "pointer", "revision", "active_pointer"],
)
def test_legacy_v1_dataset_files_are_incompatible_and_untouched(
    tmp_path: Path,
    registry: ModuleType,
    legacy_target: str,
) -> None:
    dataset_root = tmp_path / legacy_target
    metadata = create_dataset(registry, dataset_root, f"Legacy {legacy_target}")
    loaded = load_dataset(registry, dataset_root, metadata.dataset_id)
    dataset_path = dataset_root / metadata.dataset_id
    if legacy_target == "metadata":
        legacy_path = dataset_path / "metadata.json"
        schema_field = "dataset_schema_version"
    elif legacy_target == "pointer":
        legacy_path = dataset_path / "current.json"
        schema_field = "dataset_pointer_schema_version"
    elif legacy_target == "revision":
        legacy_path = dataset_path / "revisions" / f"{loaded.revision.revision_id}.json"
        schema_field = "dataset_revision_schema_version"
    else:
        registry.activate_dataset(
            dataset_root,
            metadata.dataset_id,
            TEST_CALIBRATION,
            imu_profile_id=TEST_IMU_PROFILE_ID,
        )
        legacy_path = dataset_root / "active.json"
        schema_field = "active_dataset_pointer_schema_version"
    payload = json.loads(legacy_path.read_text(encoding="utf-8"))
    payload[schema_field] = 1
    legacy_path.write_text(json.dumps(payload), encoding="utf-8")
    before = {
        str(path.relative_to(dataset_root)): path.read_bytes()
        for path in dataset_root.rglob("*")
        if path.is_file()
    }

    with pytest.raises(registry.DatasetRegistryError) as incompatible:
        if legacy_target == "active_pointer":
            registry.load_active_dataset(
                dataset_root,
                TEST_CALIBRATION,
                imu_profile_id=TEST_IMU_PROFILE_ID,
            )
        else:
            load_dataset(registry, dataset_root, metadata.dataset_id)

    after = {
        str(path.relative_to(dataset_root)): path.read_bytes()
        for path in dataset_root.rglob("*")
        if path.is_file()
    }
    assert incompatible.value.code == "dataset_incompatible"
    assert after == before


def test_genuine_v1_metadata_shape_is_incompatible_and_untouched(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    dataset_root = tmp_path / "legacy"
    metadata = create_dataset(registry, dataset_root, "Legacy shape")
    metadata_path = dataset_root / metadata.dataset_id / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "dataset_schema_version": 1,
                "dataset_id": metadata.dataset_id,
                "display_name": metadata.display_name,
                "created_at": metadata.created_at.isoformat(),
                "source": "live_glove",
                "labels": ["A", "B", "C"],
            }
        ),
        encoding="utf-8",
    )
    before = {
        str(path.relative_to(dataset_root)): path.read_bytes()
        for path in dataset_root.rglob("*")
        if path.is_file()
    }

    with pytest.raises(registry.DatasetRegistryError) as incompatible:
        load_dataset(registry, dataset_root, metadata.dataset_id)

    after = {
        str(path.relative_to(dataset_root)): path.read_bytes()
        for path in dataset_root.rglob("*")
        if path.is_file()
    }
    assert incompatible.value.code == "dataset_incompatible"
    assert after == before


def test_append_publishes_full_scoped_revision_and_preserves_history(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    dataset_root = tmp_path / "datasets"
    data_root = tmp_path / "recordings"
    metadata = create_dataset(registry, dataset_root, "Training set")
    metadata_bytes = (dataset_root / metadata.dataset_id / "metadata.json").read_bytes()
    save(data_root, "rec-b", "B", 900)
    save(data_root, "rec-a", "A", 0)

    first = append_recording(registry, dataset_root, data_root, metadata.dataset_id, "rec-b")
    second = append_recording(registry, dataset_root, data_root, metadata.dataset_id, "rec-a")

    assert first.parent_revision_id is not None
    assert first.recording_ids == ("rec-b",)
    assert first.counts == (0, 1, 0, 0, 0, 0)
    assert second.parent_revision_id == first.revision_id
    assert second.recording_ids == ("rec-a", "rec-b")
    assert second.counts == (1, 1, 0, 0, 0, 0)
    assert (
        second.data_fingerprint
        == scan_motion_recording_ids(
            data_root,
            second.recording_ids,
            TEST_CALIBRATION,
            imu_profile_id=TEST_IMU_PROFILE_ID,
        ).fingerprint
    )
    assert load_dataset(registry, dataset_root, metadata.dataset_id).revision == second
    revisions = dataset_root / metadata.dataset_id / "revisions"
    assert len(tuple(revisions.glob("*.json"))) == 3
    assert (dataset_root / metadata.dataset_id / "metadata.json").read_bytes() == metadata_bytes


def test_duplicate_append_is_no_clobber_and_does_not_move_pointer(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    dataset_root = tmp_path / "datasets"
    data_root = tmp_path / "recordings"
    metadata = create_dataset(registry, dataset_root, "No clobber")
    save(data_root, "rec-a", "A")
    append_recording(registry, dataset_root, data_root, metadata.dataset_id, "rec-a")
    dataset_path = dataset_root / metadata.dataset_id
    pointer_before = (dataset_path / "current.json").read_bytes()
    revisions_before = sorted(path.name for path in (dataset_path / "revisions").iterdir())

    with pytest.raises(registry.DatasetRegistryError) as duplicate:
        append_recording(registry, dataset_root, data_root, metadata.dataset_id, "rec-a")

    assert duplicate.value.code == "duplicate_recording"
    assert (dataset_path / "current.json").read_bytes() == pointer_before
    assert sorted(path.name for path in (dataset_path / "revisions").iterdir()) == revisions_before


def test_append_to_active_dataset_advances_current_and_active_pointers(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    dataset_root = tmp_path / "datasets"
    data_root = tmp_path / "recordings"
    metadata = create_dataset(registry, dataset_root, "Active")
    activated = registry.activate_dataset(
        dataset_root,
        metadata.dataset_id,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )
    save(data_root, "rec-a", "A")

    revision = append_recording(
        registry,
        dataset_root,
        data_root,
        metadata.dataset_id,
        "rec-a",
    )
    dataset_pointer = json.loads(
        (dataset_root / metadata.dataset_id / "current.json").read_text(encoding="utf-8")
    )
    active_pointer = json.loads((dataset_root / "active.json").read_text(encoding="utf-8"))
    loaded_active = registry.load_active_dataset(
        dataset_root,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )

    assert revision.parent_revision_id == activated.revision.revision_id
    assert dataset_pointer["revision_id"] == revision.revision_id
    assert active_pointer["dataset_id"] == metadata.dataset_id
    assert active_pointer["revision_id"] == revision.revision_id
    assert active_pointer["revision_sha256"] == revision.revision_sha256
    assert loaded_active.revision == revision


def test_append_to_inactive_dataset_does_not_change_active_pointer(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    dataset_root = tmp_path / "datasets"
    data_root = tmp_path / "recordings"
    active = create_dataset(registry, dataset_root, "Active")
    inactive = create_dataset(registry, dataset_root, "Inactive")
    registry.activate_dataset(
        dataset_root,
        active.dataset_id,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )
    active_before = (dataset_root / "active.json").read_bytes()
    save(data_root, "rec-a", "A")

    append_recording(
        registry,
        dataset_root,
        data_root,
        inactive.dataset_id,
        "rec-a",
    )

    assert (dataset_root / "active.json").read_bytes() == active_before
    assert (
        registry.load_active_dataset(
            dataset_root,
            TEST_CALIBRATION,
            imu_profile_id=TEST_IMU_PROFILE_ID,
        ).metadata.dataset_id
        == active.dataset_id
    )


def test_active_pointer_failure_rolls_back_append_without_orphan_revision(
    tmp_path: Path,
    registry: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_root = tmp_path / "datasets"
    data_root = tmp_path / "recordings"
    metadata = create_dataset(registry, dataset_root, "Rollback")
    registry.activate_dataset(
        dataset_root,
        metadata.dataset_id,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )
    save(data_root, "rec-a", "A")
    dataset_path = dataset_root / metadata.dataset_id
    current_before = (dataset_path / "current.json").read_bytes()
    active_before = (dataset_root / "active.json").read_bytes()
    active_before_payload = json.loads(active_before)
    revisions_before = sorted(path.name for path in (dataset_path / "revisions").iterdir())
    real_atomic_write = registry._atomic_write_json

    def fail_active_pointer(path: Path, payload: object) -> None:
        if path == dataset_root / "active.json" and payload != active_before_payload:
            raise OSError("active pointer write failed")
        real_atomic_write(path, payload)

    monkeypatch.setattr(registry, "_atomic_write_json", fail_active_pointer)

    with pytest.raises(OSError, match="active pointer write failed"):
        append_recording(
            registry,
            dataset_root,
            data_root,
            metadata.dataset_id,
            "rec-a",
        )

    assert (dataset_path / "current.json").read_bytes() == current_before
    assert (dataset_root / "active.json").read_bytes() == active_before
    assert sorted(path.name for path in (dataset_path / "revisions").iterdir()) == revisions_before


def test_recording_ownership_is_historical_and_exclusive_across_datasets(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    dataset_root = tmp_path / "datasets"
    data_root = tmp_path / "recordings"
    first = create_dataset(registry, dataset_root, "First")
    second = create_dataset(registry, dataset_root, "Second")
    save(data_root, "rec-a", "A")
    append_recording(registry, dataset_root, data_root, first.dataset_id, "rec-a")

    ownership = registry.inspect_recording_ownership(
        dataset_root,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )
    assert ownership.owner_for("rec-a") == first.dataset_id
    assert ownership.recording_ids_for(first.dataset_id) == ("rec-a",)
    assert ownership.recording_ids_for(second.dataset_id) == ()

    with pytest.raises(registry.DatasetRegistryError) as conflict:
        append_recording(registry, dataset_root, data_root, second.dataset_id, "rec-a")
    assert conflict.value.code == "ownership_conflict"


def test_pointer_and_revision_hash_tampering_are_rejected(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    pointer_root = tmp_path / "pointer-datasets"
    pointer_metadata = create_dataset(registry, pointer_root, "Pointer")
    pointer_path = pointer_root / pointer_metadata.dataset_id / "current.json"
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    pointer["revision_sha256"] = "0" * 64
    pointer_path.write_text(json.dumps(pointer), encoding="utf-8")

    with pytest.raises(registry.DatasetRegistryError) as pointer_error:
        load_dataset(registry, pointer_root, pointer_metadata.dataset_id)
    assert pointer_error.value.code == "pointer_hash_mismatch"

    revision_root = tmp_path / "revision-datasets"
    revision_metadata = create_dataset(registry, revision_root, "Revision")
    loaded = load_dataset(registry, revision_root, revision_metadata.dataset_id)
    revision_path = (
        revision_root
        / revision_metadata.dataset_id
        / "revisions"
        / f"{loaded.revision.revision_id}.json"
    )
    revision = json.loads(revision_path.read_text(encoding="utf-8"))
    revision["recording_ids"] = ["invented-recording"]
    revision_path.write_text(json.dumps(revision), encoding="utf-8")

    with pytest.raises(registry.DatasetRegistryError) as revision_error:
        load_dataset(registry, revision_root, revision_metadata.dataset_id)
    assert revision_error.value.code == "revision_hash_mismatch"


def test_malformed_unexpected_and_symlink_registry_entries_are_visible(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    dataset_root = tmp_path / "datasets"
    metadata = create_dataset(registry, dataset_root, "Valid")
    valid_path = dataset_root / metadata.dataset_id
    (valid_path / "unexpected.txt").write_text("unexpected", encoding="utf-8")
    (dataset_root / "loose.txt").write_text("not a dataset", encoding="utf-8")
    (dataset_root / "linked-dataset").symlink_to(valid_path, target_is_directory=True)

    with pytest.raises(registry.DatasetRegistryError) as strict_load:
        load_dataset(registry, dataset_root, metadata.dataset_id)
    assert strict_load.value.code == "unexpected_entry"

    catalog = list_datasets(registry, dataset_root)
    assert catalog.is_clean is False
    assert {"symlink", "unexpected_entry"} <= {issue.code for issue in catalog.issues}
    with pytest.raises(registry.DatasetRegistryError):
        catalog.require_clean()


def test_deep_metadata_json_is_normalized_to_a_catalog_issue(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    dataset_root = tmp_path / "datasets"
    metadata = create_dataset(registry, dataset_root, "Deep metadata")
    metadata_path = dataset_root / metadata.dataset_id / "metadata.json"
    metadata_path.write_bytes(b'{"nested":' + b"[" * 2000 + b"0" + b"]" * 2000 + b"}")

    catalog = list_datasets(registry, dataset_root)

    assert catalog.datasets == ()
    assert len(catalog.issues) == 1
    assert catalog.issues[0].path == metadata.dataset_id
    assert catalog.issues[0].code == "invalid_metadata"


def test_json_reader_uses_nonblocking_nofollow_regular_file_descriptor(
    tmp_path: Path,
    registry: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "metadata.json"
    path.write_text("{}", encoding="utf-8")
    real_open = os.open
    real_close = os.close
    opened: list[tuple[int, int]] = []
    closed: list[int] = []

    def tracked_open(path_value: object, flags: int) -> int:
        descriptor = real_open(path_value, flags)
        opened.append((descriptor, flags))
        return descriptor

    def tracked_close(descriptor: int) -> None:
        closed.append(descriptor)
        real_close(descriptor)

    monkeypatch.setattr(registry.os, "open", tracked_open)
    monkeypatch.setattr(registry.os, "close", tracked_close)

    assert registry._read_json_object(path, "invalid_metadata") == {}
    assert len(opened) == 1
    descriptor, flags = opened[0]
    assert flags & os.O_NONBLOCK
    assert flags & getattr(os, "O_NOFOLLOW", 0)
    assert closed == [descriptor]


def test_json_reader_rejects_swap_to_symlink_at_open_boundary(
    tmp_path: Path,
    registry: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "metadata.json"
    outside = tmp_path / "outside.json"
    path.write_text("{}", encoding="utf-8")
    outside.write_text('{"outside":true}', encoding="utf-8")
    outside_before = outside.read_bytes()
    real_open = os.open

    def swapping_open(path_value: object, flags: int) -> int:
        path.unlink()
        path.symlink_to(outside)
        return real_open(path_value, flags)

    monkeypatch.setattr(registry.os, "open", swapping_open)

    with pytest.raises(registry.DatasetRegistryError) as unsafe:
        registry._read_json_object(path, "invalid_metadata")

    assert unsafe.value.code == "invalid_metadata"
    assert outside.read_bytes() == outside_before


def test_json_reader_closes_descriptor_when_fstat_fails(
    tmp_path: Path,
    registry: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "metadata.json"
    path.write_text("{}", encoding="utf-8")
    real_open = os.open
    real_close = os.close
    descriptor = real_open(path, os.O_RDONLY)
    closed: list[int] = []

    monkeypatch.setattr(registry.os, "open", lambda path_value, flags: descriptor)
    monkeypatch.setattr(
        registry.os,
        "fstat",
        lambda value: (_ for _ in ()).throw(OSError("fstat failed")),
    )

    def tracked_close(value: int) -> None:
        closed.append(value)
        real_close(value)

    monkeypatch.setattr(registry.os, "close", tracked_close)
    try:
        with pytest.raises(registry.DatasetRegistryError) as unreadable:
            registry._read_json_object(path, "invalid_metadata")
    finally:
        if not closed:
            real_close(descriptor)

    assert unreadable.value.code == "invalid_metadata"
    assert closed == [descriptor]


def test_json_reader_normalizes_descriptor_close_failure(
    tmp_path: Path,
    registry: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "metadata.json"
    path.write_text("{}", encoding="utf-8")
    real_close = os.close
    closed: list[int] = []

    def failing_close(descriptor: int) -> None:
        closed.append(descriptor)
        real_close(descriptor)
        raise OSError("close failed")

    monkeypatch.setattr(registry.os, "close", failing_close)

    with pytest.raises(registry.DatasetRegistryError) as unreadable:
        registry._read_json_object(path, "invalid_metadata")

    assert unreadable.value.code == "invalid_metadata"
    assert len(closed) == 1


def test_json_reader_rejects_fifo_without_blocking(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    path = tmp_path / "metadata.json"
    os.mkfifo(path)

    with pytest.raises(registry.DatasetRegistryError) as invalid:
        registry._read_json_object(path, "invalid_metadata")

    assert invalid.value.code == "invalid_metadata"


def test_metadata_contract_rejects_labels_source_and_naive_timestamps(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    for field, value in (
        ("labels", ["C", "B", "A"]),
        ("source", "imported"),
        ("created_at", "2026-07-17T20:00:00"),
    ):
        dataset_root = tmp_path / field
        metadata = create_dataset(registry, dataset_root, field)
        metadata_path = dataset_root / metadata.dataset_id / "metadata.json"
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        payload[field] = value
        metadata_path.write_text(json.dumps(payload), encoding="utf-8")

        with pytest.raises(registry.DatasetRegistryError) as invalid:
            load_dataset(registry, dataset_root, metadata.dataset_id)
        assert invalid.value.code == "invalid_metadata"


def test_list_detects_duplicate_dataset_identity_across_directories(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    dataset_root = tmp_path / "datasets"
    metadata = create_dataset(registry, dataset_root, "Original")
    shutil.copytree(
        dataset_root / metadata.dataset_id,
        dataset_root / "dataset-copy",
    )

    catalog = list_datasets(registry, dataset_root)

    assert catalog.is_clean is False
    assert {"dataset_id_mismatch", "duplicate_dataset_id"} & {
        issue.code for issue in catalog.issues
    }


def test_activation_and_deletion_keep_schema_v2_pointer_and_owned_storage(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    dataset_root = tmp_path / "datasets"
    data_root = tmp_path / "recordings"
    metadata = create_dataset(registry, dataset_root, "Disposable")
    save(data_root, "rec-a", "A")
    revision = append_recording(
        registry,
        dataset_root,
        data_root,
        metadata.dataset_id,
        "rec-a",
    )

    activated = registry.activate_dataset(
        dataset_root,
        metadata.dataset_id,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )
    active_pointer = json.loads((dataset_root / "active.json").read_text(encoding="utf-8"))
    loaded_active = registry.load_active_dataset(
        dataset_root,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )

    assert activated.revision == revision
    assert loaded_active == activated
    assert active_pointer == {
        "active_dataset_pointer_schema_version": 2,
        "dataset_id": metadata.dataset_id,
        "revision_id": revision.revision_id,
        "revision_sha256": revision.revision_sha256,
    }

    removed = registry.delete_dataset_storage(
        dataset_root,
        data_root,
        metadata.dataset_id,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )

    assert removed == ("rec-a",)
    assert not (dataset_root / metadata.dataset_id).exists()
    assert not (data_root / "rec-a").exists()


def test_deletion_rejects_relative_data_root_before_any_mutation(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    dataset_root = tmp_path / "datasets"
    data_root = tmp_path / "recordings"
    metadata = create_dataset(registry, dataset_root, "Relative root")
    recording_path = save(data_root, "rec-a", "A")
    append_recording(
        registry,
        dataset_root,
        data_root,
        metadata.dataset_id,
        "rec-a",
    )
    dataset_path = dataset_root / metadata.dataset_id
    dataset_before = {
        str(path.relative_to(dataset_path)): path.read_bytes()
        for path in dataset_path.rglob("*")
        if path.is_file()
    }
    recording_before = {
        str(path.relative_to(recording_path)): path.read_bytes()
        for path in recording_path.rglob("*")
        if path.is_file()
    }

    with pytest.raises(registry.DatasetRegistryError) as invalid:
        registry.delete_dataset_storage(
            dataset_root,
            Path("relative-recordings"),
            metadata.dataset_id,
            TEST_CALIBRATION,
            imu_profile_id=TEST_IMU_PROFILE_ID,
        )

    assert invalid.value.code == "invalid_data_root"
    assert dataset_path.is_dir()
    assert recording_path.is_dir()
    assert {
        str(path.relative_to(dataset_path)): path.read_bytes()
        for path in dataset_path.rglob("*")
        if path.is_file()
    } == dataset_before
    assert {
        str(path.relative_to(recording_path)): path.read_bytes()
        for path in recording_path.rglob("*")
        if path.is_file()
    } == recording_before


@pytest.mark.parametrize("symlink_location", ["root", "component"])
def test_deletion_rejects_symlinked_data_root_before_any_mutation(
    tmp_path: Path,
    registry: ModuleType,
    symlink_location: str,
) -> None:
    dataset_root = tmp_path / "datasets"
    outside_parent = tmp_path / "outside"
    data_root = outside_parent / "recordings"
    metadata = create_dataset(registry, dataset_root, f"Symlink {symlink_location}")
    recording_path = save(data_root, "rec-a", "A")
    append_recording(
        registry,
        dataset_root,
        data_root,
        metadata.dataset_id,
        "rec-a",
    )
    if symlink_location == "root":
        unsafe_root = tmp_path / "linked-recordings"
        unsafe_root.symlink_to(data_root, target_is_directory=True)
    else:
        linked_parent = tmp_path / "linked-parent"
        linked_parent.symlink_to(outside_parent, target_is_directory=True)
        unsafe_root = linked_parent / "recordings"
    dataset_path = dataset_root / metadata.dataset_id
    dataset_before = {
        str(path.relative_to(dataset_path)): path.read_bytes()
        for path in dataset_path.rglob("*")
        if path.is_file()
    }
    recording_before = {
        str(path.relative_to(recording_path)): path.read_bytes()
        for path in recording_path.rglob("*")
        if path.is_file()
    }

    with pytest.raises(registry.DatasetRegistryError) as invalid:
        registry.delete_dataset_storage(
            dataset_root,
            unsafe_root,
            metadata.dataset_id,
            TEST_CALIBRATION,
            imu_profile_id=TEST_IMU_PROFILE_ID,
        )

    assert invalid.value.code == "invalid_data_root"
    assert dataset_path.is_dir()
    assert recording_path.is_dir()
    assert {
        str(path.relative_to(dataset_path)): path.read_bytes()
        for path in dataset_path.rglob("*")
        if path.is_file()
    } == dataset_before
    assert {
        str(path.relative_to(recording_path)): path.read_bytes()
        for path in recording_path.rglob("*")
        if path.is_file()
    } == recording_before


def test_deletion_rejects_data_root_swapped_to_symlink_during_open(
    tmp_path: Path,
    registry: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_root = tmp_path / "datasets"
    data_root = tmp_path / "recordings"
    outside_root = tmp_path / "outside"
    outside_recording = outside_root / "rec-a"
    outside_recording.mkdir(parents=True)
    outside_marker = outside_recording / "keep.txt"
    outside_marker.write_text("outside must remain", encoding="utf-8")
    metadata = create_dataset(registry, dataset_root, "Swap race")
    save(data_root, "rec-a", "A")
    append_recording(
        registry,
        dataset_root,
        data_root,
        metadata.dataset_id,
        "rec-a",
    )
    dataset_path = dataset_root / metadata.dataset_id
    real_open = os.open
    moved_root = tmp_path / "moved-recordings"
    swapped = False

    def racing_open(
        path_value: object,
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        nonlocal swapped
        if path_value == data_root.name and dir_fd is not None and not swapped:
            swapped = True
            data_root.rename(moved_root)
            data_root.symlink_to(outside_root, target_is_directory=True)
        return real_open(path_value, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(registry.os, "open", racing_open)

    with pytest.raises(registry.DatasetRegistryError) as unsafe:
        registry.delete_dataset_storage(
            dataset_root,
            data_root,
            metadata.dataset_id,
            TEST_CALIBRATION,
            imu_profile_id=TEST_IMU_PROFILE_ID,
        )

    assert unsafe.value.code == "invalid_data_root"
    assert swapped is True
    assert dataset_path.is_dir()
    assert (moved_root / "rec-a").is_dir()
    assert outside_marker.read_text(encoding="utf-8") == "outside must remain"
