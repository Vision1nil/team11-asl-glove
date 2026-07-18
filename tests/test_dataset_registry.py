from __future__ import annotations

import importlib
import json
import shutil
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

import pytest

from asl_glove.dataset import scan_recording_ids
from asl_glove.features import LEAN_FULL_RANGE_ADC_PROFILE
from asl_glove.protocol import SensorPacket
from asl_glove.recordings import Recording, save_recording


@pytest.fixture
def registry() -> ModuleType:
    try:
        return importlib.import_module("asl_glove.dataset_registry")
    except ModuleNotFoundError as exc:
        pytest.fail(f"dataset registry is not implemented: {exc}")


def make_recording(recording_id: str, label: str, offset: int = 0) -> Recording:
    packets = tuple(
        SensorPacket(
            schema_version=1,
            boot_id=31,
            sequence=index,
            timestamp_ms=index * 100,
            flex=tuple(400 + channel * 300 + offset + index for channel in range(5)),
        )
        for index in range(30)
    )
    return Recording(
        recording_id=recording_id,
        session_id="session-registry",
        label=label,
        calibration_id=LEAN_FULL_RANGE_ADC_PROFILE.calibration_id,
        started_at=datetime(2026, 7, 17, 18, 0, tzinfo=UTC),
        packets=packets,
    )


def save(root: Path, recording_id: str, label: str, offset: int = 0) -> Path:
    return save_recording(make_recording(recording_id, label, offset), root)


def test_create_load_and_list_empty_immutable_dataset(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    dataset_root = tmp_path / "datasets"

    metadata = registry.create_dataset(dataset_root, "  July glove test  ")
    loaded = registry.load_dataset(dataset_root, metadata.dataset_id)
    catalog = registry.list_datasets(dataset_root).require_clean()

    assert metadata.display_name == "July glove test"
    assert metadata.source == "live_glove"
    assert metadata.labels == ("A", "B", "C")
    assert metadata.created_at.tzinfo is not None
    assert metadata.created_at.utcoffset().total_seconds() == 0
    assert loaded.metadata == metadata
    assert loaded.revision.dataset_id == metadata.dataset_id
    assert loaded.revision.parent_revision_id is None
    assert loaded.revision.recording_ids == ()
    assert loaded.revision.counts == (0, 0, 0)
    assert loaded.revision.data_fingerprint == scan_recording_ids(tmp_path, ()).fingerprint
    assert catalog.datasets == (loaded,)
    with pytest.raises(FrozenInstanceError):
        metadata.display_name = "changed"  # type: ignore[misc]

    dataset_path = dataset_root / metadata.dataset_id
    pointer = json.loads((dataset_path / "current.json").read_text(encoding="utf-8"))
    assert pointer["dataset_id"] == metadata.dataset_id
    assert pointer["revision_id"] == loaded.revision.revision_id
    assert pointer["revision_sha256"] == loaded.revision.revision_sha256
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
        registry.create_dataset(dataset_root, display_name)

    assert invalid.value.code == "invalid_display_name"
    assert not dataset_root.exists() or list(dataset_root.iterdir()) == []


def test_registry_rejects_relative_roots_symlink_components_and_unsafe_ids(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    with pytest.raises(registry.DatasetRegistryError) as relative:
        registry.create_dataset(Path("relative/datasets"), "Relative")
    assert relative.value.code == "invalid_dataset_root"

    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)
    with pytest.raises(registry.DatasetRegistryError) as symlink:
        registry.create_dataset(linked / "datasets", "Linked")
    assert symlink.value.code == "invalid_dataset_root"

    with pytest.raises(registry.DatasetRegistryError) as unsafe:
        registry.load_dataset(tmp_path / "datasets", "../escape")
    assert unsafe.value.code == "invalid_dataset_id"


def test_append_publishes_full_scoped_revision_and_preserves_history(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    dataset_root = tmp_path / "datasets"
    data_root = tmp_path / "recordings"
    metadata = registry.create_dataset(dataset_root, "Training set")
    metadata_bytes = (dataset_root / metadata.dataset_id / "metadata.json").read_bytes()
    save(data_root, "rec-b", "B", 900)
    save(data_root, "rec-a", "A", 0)

    first = registry.append_recording(
        dataset_root,
        data_root,
        metadata.dataset_id,
        "rec-b",
        LEAN_FULL_RANGE_ADC_PROFILE,
    )
    second = registry.append_recording(
        dataset_root,
        data_root,
        metadata.dataset_id,
        "rec-a",
        LEAN_FULL_RANGE_ADC_PROFILE,
    )

    assert first.parent_revision_id is not None
    assert first.recording_ids == ("rec-b",)
    assert first.counts == (0, 1, 0)
    assert second.parent_revision_id == first.revision_id
    assert second.recording_ids == ("rec-a", "rec-b")
    assert second.counts == (1, 1, 0)
    assert (
        second.data_fingerprint
        == scan_recording_ids(
            data_root,
            second.recording_ids,
        ).fingerprint
    )
    assert registry.load_dataset(dataset_root, metadata.dataset_id).revision == second
    revisions = dataset_root / metadata.dataset_id / "revisions"
    assert len(tuple(revisions.glob("*.json"))) == 3
    assert (dataset_root / metadata.dataset_id / "metadata.json").read_bytes() == metadata_bytes


def test_duplicate_append_is_no_clobber_and_does_not_move_pointer(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    dataset_root = tmp_path / "datasets"
    data_root = tmp_path / "recordings"
    metadata = registry.create_dataset(dataset_root, "No clobber")
    save(data_root, "rec-a", "A")
    registry.append_recording(
        dataset_root,
        data_root,
        metadata.dataset_id,
        "rec-a",
        LEAN_FULL_RANGE_ADC_PROFILE,
    )
    dataset_path = dataset_root / metadata.dataset_id
    pointer_before = (dataset_path / "current.json").read_bytes()
    revisions_before = sorted(path.name for path in (dataset_path / "revisions").iterdir())

    with pytest.raises(registry.DatasetRegistryError) as duplicate:
        registry.append_recording(
            dataset_root,
            data_root,
            metadata.dataset_id,
            "rec-a",
            LEAN_FULL_RANGE_ADC_PROFILE,
        )

    assert duplicate.value.code == "duplicate_recording"
    assert (dataset_path / "current.json").read_bytes() == pointer_before
    assert sorted(path.name for path in (dataset_path / "revisions").iterdir()) == revisions_before


def test_recording_ownership_is_historical_and_exclusive_across_datasets(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    dataset_root = tmp_path / "datasets"
    data_root = tmp_path / "recordings"
    first = registry.create_dataset(dataset_root, "First")
    second = registry.create_dataset(dataset_root, "Second")
    save(data_root, "rec-a", "A")
    registry.append_recording(
        dataset_root,
        data_root,
        first.dataset_id,
        "rec-a",
        LEAN_FULL_RANGE_ADC_PROFILE,
    )

    ownership = registry.inspect_recording_ownership(dataset_root)
    assert ownership.owner_for("rec-a") == first.dataset_id
    assert ownership.recording_ids_for(first.dataset_id) == ("rec-a",)
    assert ownership.recording_ids_for(second.dataset_id) == ()

    with pytest.raises(registry.DatasetRegistryError) as conflict:
        registry.append_recording(
            dataset_root,
            data_root,
            second.dataset_id,
            "rec-a",
            LEAN_FULL_RANGE_ADC_PROFILE,
        )
    assert conflict.value.code == "ownership_conflict"


def test_pointer_and_revision_hash_tampering_are_rejected(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    pointer_root = tmp_path / "pointer-datasets"
    pointer_metadata = registry.create_dataset(pointer_root, "Pointer")
    pointer_path = pointer_root / pointer_metadata.dataset_id / "current.json"
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    pointer["revision_sha256"] = "0" * 64
    pointer_path.write_text(json.dumps(pointer), encoding="utf-8")

    with pytest.raises(registry.DatasetRegistryError) as pointer_error:
        registry.load_dataset(pointer_root, pointer_metadata.dataset_id)
    assert pointer_error.value.code == "pointer_hash_mismatch"

    revision_root = tmp_path / "revision-datasets"
    revision_metadata = registry.create_dataset(revision_root, "Revision")
    loaded = registry.load_dataset(revision_root, revision_metadata.dataset_id)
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
        registry.load_dataset(revision_root, revision_metadata.dataset_id)
    assert revision_error.value.code == "revision_hash_mismatch"


def test_malformed_unexpected_and_symlink_registry_entries_are_visible(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    dataset_root = tmp_path / "datasets"
    metadata = registry.create_dataset(dataset_root, "Valid")
    valid_path = dataset_root / metadata.dataset_id
    (valid_path / "unexpected.txt").write_text("unexpected", encoding="utf-8")
    (dataset_root / "loose.txt").write_text("not a dataset", encoding="utf-8")
    (dataset_root / "linked-dataset").symlink_to(valid_path, target_is_directory=True)

    with pytest.raises(registry.DatasetRegistryError) as strict_load:
        registry.load_dataset(dataset_root, metadata.dataset_id)
    assert strict_load.value.code == "unexpected_entry"

    catalog = registry.list_datasets(dataset_root)
    assert catalog.is_clean is False
    assert {"symlink", "unexpected_entry"} <= {issue.code for issue in catalog.issues}
    with pytest.raises(registry.DatasetRegistryError):
        catalog.require_clean()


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
        metadata = registry.create_dataset(dataset_root, field)
        metadata_path = dataset_root / metadata.dataset_id / "metadata.json"
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        payload[field] = value
        metadata_path.write_text(json.dumps(payload), encoding="utf-8")

        with pytest.raises(registry.DatasetRegistryError) as invalid:
            registry.load_dataset(dataset_root, metadata.dataset_id)
        assert invalid.value.code == "invalid_metadata"


def test_list_detects_duplicate_dataset_identity_across_directories(
    tmp_path: Path,
    registry: ModuleType,
) -> None:
    dataset_root = tmp_path / "datasets"
    metadata = registry.create_dataset(dataset_root, "Original")
    shutil.copytree(
        dataset_root / metadata.dataset_id,
        dataset_root / "dataset-copy",
    )

    catalog = registry.list_datasets(dataset_root)

    assert catalog.is_clean is False
    assert {"dataset_id_mismatch", "duplicate_dataset_id"} & {
        issue.code for issue in catalog.issues
    }
