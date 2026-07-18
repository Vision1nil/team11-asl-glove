"""Immutable named datasets and hash-bound recording revisions."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import stat
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from asl_glove.calibration import CalibrationProfile
from asl_glove.dataset import DatasetCatalogError, scan_recording_ids
from asl_glove.features import LEAN_FULL_RANGE_ADC_PROFILE
from asl_glove.filesystem import atomic_publish_directory
from asl_glove.lean import ALLOWED_LABELS
from asl_glove.recordings import RECORDING_ID_PATTERN

DATASET_SCHEMA_VERSION = 1
DATASET_REVISION_SCHEMA_VERSION = 1
DATASET_POINTER_SCHEMA_VERSION = 1
ACTIVE_DATASET_POINTER_SCHEMA_VERSION = 1
DISPLAY_NAME_MAX_LENGTH = 80
DATASET_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
REVISION_ID_PATTERN = re.compile(r"^revision-([0-9]{6})-([0-9a-f]{12})$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class DatasetRegistryError(ValueError):
    """Raised when dataset registry state is unsafe or internally inconsistent."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class DatasetMetadata:
    dataset_id: str
    display_name: str
    created_at: datetime
    source: Literal["live_glove"]
    labels: tuple[str, str, str]


@dataclass(frozen=True, slots=True)
class DatasetRevision:
    dataset_id: str
    revision_id: str
    parent_revision_id: str | None
    created_at: datetime
    recording_ids: tuple[str, ...]
    counts: tuple[int, int, int]
    data_fingerprint: str
    revision_sha256: str


@dataclass(frozen=True, slots=True)
class LoadedDataset:
    metadata: DatasetMetadata
    revision: DatasetRevision


@dataclass(frozen=True, slots=True)
class DatasetRegistryIssue:
    path: str
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class DatasetRegistryCatalog:
    datasets: tuple[LoadedDataset, ...]
    issues: tuple[DatasetRegistryIssue, ...]

    @property
    def is_clean(self) -> bool:
        return not self.issues

    def require_clean(self) -> DatasetRegistryCatalog:
        if self.issues:
            count = len(self.issues)
            suffix = "" if count == 1 else "s"
            raise DatasetRegistryError(
                "registry_issues",
                f"Dataset registry contains {count} issue{suffix}",
            )
        return self


@dataclass(frozen=True, slots=True)
class RecordingOwnership:
    entries: tuple[tuple[str, str], ...]

    def owner_for(self, recording_id: str) -> str | None:
        return dict(self.entries).get(recording_id)

    def recording_ids_for(self, dataset_id: str) -> tuple[str, ...]:
        return tuple(recording_id for recording_id, owner in self.entries if owner == dataset_id)


@dataclass(frozen=True, slots=True)
class _DatasetState:
    metadata: DatasetMetadata
    revisions: tuple[DatasetRevision, ...]
    current: DatasetRevision


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _canonical_bytes(payload: object) -> bytes:
    return (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _sha256(payload: object) -> str:
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_new_json(path: Path, payload: object) -> None:
    data = _canonical_bytes(payload)
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _atomic_write_json(path: Path, payload: object) -> None:
    if path.is_symlink():
        raise DatasetRegistryError("symlink", f"Pointer cannot be a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}-",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(_canonical_bytes(payload))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_real_absolute_path(
    path: Path,
    *,
    code: str,
    create: bool,
) -> Path:
    if not path.is_absolute():
        raise DatasetRegistryError(code, f"{path} must be an absolute path")

    current = Path(path.anchor)
    for component in path.parts[1:]:
        current /= component
        try:
            mode = os.lstat(current).st_mode
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise DatasetRegistryError(code, f"Could not inspect {current}: {exc}") from exc
        if stat.S_ISLNK(mode):
            raise DatasetRegistryError(code, f"Symlink path components are not allowed: {current}")

    if create:
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise DatasetRegistryError(code, f"Could not create {path}: {exc}") from exc

    try:
        if path.exists() and not path.is_dir():
            raise DatasetRegistryError(code, f"{path} must be a directory")
    except OSError as exc:
        raise DatasetRegistryError(code, f"Could not inspect {path}: {exc}") from exc
    return path


def _dataset_root(root: str | Path, *, create: bool) -> Path:
    return _validate_real_absolute_path(
        Path(root),
        code="invalid_dataset_root",
        create=create,
    )


def _validate_dataset_id(dataset_id: object) -> str:
    if not isinstance(dataset_id, str) or DATASET_ID_PATTERN.fullmatch(dataset_id) is None:
        raise DatasetRegistryError(
            "invalid_dataset_id",
            "Dataset IDs must use 1-64 letters, numbers, underscores, or hyphens",
        )
    return dataset_id


def _validate_display_name(display_name: object) -> str:
    if not isinstance(display_name, str):
        raise DatasetRegistryError("invalid_display_name", "Dataset name must be text")
    normalized = display_name.strip()
    if (
        not normalized
        or len(normalized) > DISPLAY_NAME_MAX_LENGTH
        or any(ord(character) < 32 or ord(character) == 127 for character in normalized)
    ):
        raise DatasetRegistryError(
            "invalid_display_name",
            f"Dataset name must be 1-{DISPLAY_NAME_MAX_LENGTH} printable characters",
        )
    return normalized


def _parse_utc_timestamp(value: object, *, code: str) -> datetime:
    if not isinstance(value, str):
        raise DatasetRegistryError(code, "Timestamp must be ISO-8601 text")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise DatasetRegistryError(code, "Timestamp is not valid ISO-8601 text") from exc
    if (
        parsed.tzinfo is None
        or parsed.utcoffset() is None
        or parsed.utcoffset().total_seconds() != 0
    ):
        raise DatasetRegistryError(code, "Timestamp must be UTC-aware")
    return parsed


def _metadata_payload(metadata: DatasetMetadata) -> dict[str, object]:
    return {
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "dataset_id": metadata.dataset_id,
        "display_name": metadata.display_name,
        "created_at": metadata.created_at.isoformat(),
        "source": metadata.source,
        "labels": list(metadata.labels),
    }


def _parse_metadata(path: Path, expected_dataset_id: str) -> DatasetMetadata:
    payload = _read_json_object(path, "invalid_metadata")
    if set(payload) != {
        "dataset_schema_version",
        "dataset_id",
        "display_name",
        "created_at",
        "source",
        "labels",
    }:
        raise DatasetRegistryError("invalid_metadata", "Dataset metadata fields are invalid")
    if payload["dataset_schema_version"] != DATASET_SCHEMA_VERSION:
        raise DatasetRegistryError("invalid_metadata", "Unsupported dataset metadata schema")
    dataset_id = _validate_dataset_id(payload["dataset_id"])
    if dataset_id != expected_dataset_id:
        raise DatasetRegistryError(
            "dataset_id_mismatch",
            "Dataset directory does not match metadata dataset_id",
        )
    display_name = _validate_display_name(payload["display_name"])
    created_at = _parse_utc_timestamp(payload["created_at"], code="invalid_metadata")
    if payload["source"] != "live_glove":
        raise DatasetRegistryError("invalid_metadata", "Dataset source must be live_glove")
    if payload["labels"] != list(ALLOWED_LABELS):
        raise DatasetRegistryError("invalid_metadata", "Dataset labels must be exactly A, B, C")
    return DatasetMetadata(
        dataset_id=dataset_id,
        display_name=display_name,
        created_at=created_at,
        source="live_glove",
        labels=ALLOWED_LABELS,
    )


def _revision_content_payload(
    *,
    dataset_id: str,
    parent_revision_id: str | None,
    created_at: datetime,
    recording_ids: tuple[str, ...],
    counts: tuple[int, int, int],
    data_fingerprint: str,
) -> dict[str, object]:
    return {
        "dataset_revision_schema_version": DATASET_REVISION_SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "parent_revision_id": parent_revision_id,
        "created_at": created_at.isoformat(),
        "recording_ids": list(recording_ids),
        "counts": dict(zip(ALLOWED_LABELS, counts, strict=True)),
        "data_fingerprint": data_fingerprint,
    }


def _make_revision(
    *,
    dataset_id: str,
    sequence: int,
    parent_revision_id: str | None,
    created_at: datetime,
    recording_ids: tuple[str, ...],
    counts: tuple[int, int, int],
    data_fingerprint: str,
) -> DatasetRevision:
    content = _revision_content_payload(
        dataset_id=dataset_id,
        parent_revision_id=parent_revision_id,
        created_at=created_at,
        recording_ids=recording_ids,
        counts=counts,
        data_fingerprint=data_fingerprint,
    )
    revision_id = f"revision-{sequence:06d}-{_sha256(content)[:12]}"
    revision_sha256 = _sha256(content | {"revision_id": revision_id})
    return DatasetRevision(
        dataset_id=dataset_id,
        revision_id=revision_id,
        parent_revision_id=parent_revision_id,
        created_at=created_at,
        recording_ids=recording_ids,
        counts=counts,
        data_fingerprint=data_fingerprint,
        revision_sha256=revision_sha256,
    )


def _revision_payload(revision: DatasetRevision) -> dict[str, object]:
    content = _revision_content_payload(
        dataset_id=revision.dataset_id,
        parent_revision_id=revision.parent_revision_id,
        created_at=revision.created_at,
        recording_ids=revision.recording_ids,
        counts=revision.counts,
        data_fingerprint=revision.data_fingerprint,
    )
    return content | {
        "revision_id": revision.revision_id,
        "revision_sha256": revision.revision_sha256,
    }


def _parse_revision(path: Path, expected_dataset_id: str) -> DatasetRevision:
    payload = _read_json_object(path, "invalid_revision")
    expected_fields = {
        "dataset_revision_schema_version",
        "dataset_id",
        "revision_id",
        "parent_revision_id",
        "created_at",
        "recording_ids",
        "counts",
        "data_fingerprint",
        "revision_sha256",
    }
    if set(payload) != expected_fields:
        raise DatasetRegistryError("invalid_revision", "Dataset revision fields are invalid")
    if payload["dataset_revision_schema_version"] != DATASET_REVISION_SCHEMA_VERSION:
        raise DatasetRegistryError("invalid_revision", "Unsupported dataset revision schema")
    if payload["dataset_id"] != expected_dataset_id:
        raise DatasetRegistryError("dataset_id_mismatch", "Revision belongs to another dataset")
    revision_id = payload["revision_id"]
    match = REVISION_ID_PATTERN.fullmatch(revision_id) if isinstance(revision_id, str) else None
    if match is None:
        raise DatasetRegistryError("invalid_revision", "Revision ID is invalid")
    parent = payload["parent_revision_id"]
    if parent is not None and (
        not isinstance(parent, str) or REVISION_ID_PATTERN.fullmatch(parent) is None
    ):
        raise DatasetRegistryError("invalid_revision", "Parent revision ID is invalid")
    data_fingerprint = payload["data_fingerprint"]
    revision_sha256 = payload["revision_sha256"]
    if (
        not isinstance(data_fingerprint, str)
        or SHA256_PATTERN.fullmatch(data_fingerprint) is None
        or not isinstance(revision_sha256, str)
        or SHA256_PATTERN.fullmatch(revision_sha256) is None
    ):
        raise DatasetRegistryError("invalid_revision", "Revision hashes are invalid")
    content = {
        key: value
        for key, value in payload.items()
        if key not in {"revision_id", "revision_sha256"}
    }
    expected_prefix = _sha256(content)[:12]
    if match.group(2) != expected_prefix:
        raise DatasetRegistryError("revision_hash_mismatch", "Revision ID hash is invalid")
    expected_sha = _sha256(content | {"revision_id": revision_id})
    if revision_sha256 != expected_sha:
        raise DatasetRegistryError(
            "revision_hash_mismatch",
            "Revision content hash does not match",
        )

    created_at = _parse_utc_timestamp(payload["created_at"], code="invalid_revision")
    raw_ids = payload["recording_ids"]
    if (
        not isinstance(raw_ids, list)
        or any(
            not isinstance(item, str) or RECORDING_ID_PATTERN.fullmatch(item) is None
            for item in raw_ids
        )
        or raw_ids != sorted(set(raw_ids))
    ):
        raise DatasetRegistryError(
            "invalid_revision",
            "Revision recording IDs must be sorted, unique, and safe",
        )
    raw_counts = payload["counts"]
    if not isinstance(raw_counts, dict) or set(raw_counts) != set(ALLOWED_LABELS):
        raise DatasetRegistryError("invalid_revision", "Revision counts are invalid")
    counts = tuple(raw_counts[label] for label in ALLOWED_LABELS)
    if any(type(count) is not int or count < 0 for count in counts):
        raise DatasetRegistryError("invalid_revision", "Revision counts are invalid")
    if sum(counts) != len(raw_ids):
        raise DatasetRegistryError(
            "invalid_revision",
            "Revision counts do not match recording membership",
        )
    if path.name != f"{revision_id}.json":
        raise DatasetRegistryError(
            "revision_id_mismatch",
            "Revision filename does not match revision_id",
        )
    return DatasetRevision(
        dataset_id=expected_dataset_id,
        revision_id=revision_id,
        parent_revision_id=parent,
        created_at=created_at,
        recording_ids=tuple(raw_ids),
        counts=counts,  # type: ignore[arg-type]
        data_fingerprint=data_fingerprint,
        revision_sha256=revision_sha256,
    )


def _pointer_payload(revision: DatasetRevision) -> dict[str, object]:
    return {
        "dataset_pointer_schema_version": DATASET_POINTER_SCHEMA_VERSION,
        "dataset_id": revision.dataset_id,
        "revision_id": revision.revision_id,
        "revision_sha256": revision.revision_sha256,
    }


def _active_pointer_payload(revision: DatasetRevision) -> dict[str, object]:
    return {
        "active_dataset_pointer_schema_version": ACTIVE_DATASET_POINTER_SCHEMA_VERSION,
        "dataset_id": revision.dataset_id,
        "revision_id": revision.revision_id,
        "revision_sha256": revision.revision_sha256,
    }


def _read_json_object(path: Path, code: str) -> dict[str, object]:
    try:
        if path.is_symlink() or not path.is_file():
            raise DatasetRegistryError(code, f"Required JSON file is missing: {path.name}")
        payload = json.loads(path.read_text(encoding="utf-8"))
    except DatasetRegistryError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetRegistryError(code, f"Could not read {path.name}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DatasetRegistryError(code, f"{path.name} must contain a JSON object")
    return payload


def _load_dataset_state(root: Path, dataset_id: str) -> _DatasetState:
    dataset_path = root / dataset_id
    try:
        if dataset_path.is_symlink():
            raise DatasetRegistryError("symlink", "Dataset directories cannot be symlinks")
        if not dataset_path.is_dir():
            raise DatasetRegistryError("dataset_not_found", f"Unknown dataset: {dataset_id}")
        entries = {path.name: path for path in dataset_path.iterdir()}
    except DatasetRegistryError:
        raise
    except OSError as exc:
        raise DatasetRegistryError(
            "invalid_dataset",
            f"Could not inspect dataset {dataset_id}: {exc}",
        ) from exc
    if set(entries) != {"metadata.json", "current.json", "revisions"}:
        raise DatasetRegistryError(
            "unexpected_entry",
            f"Dataset {dataset_id} contains unexpected or missing entries",
        )
    revisions_path = entries["revisions"]
    if revisions_path.is_symlink() or not revisions_path.is_dir():
        raise DatasetRegistryError("invalid_revision", "Revisions path must be a real directory")

    metadata = _parse_metadata(entries["metadata.json"], dataset_id)
    try:
        revision_entries = sorted(revisions_path.iterdir(), key=lambda item: item.name)
    except OSError as exc:
        raise DatasetRegistryError(
            "invalid_revision",
            f"Could not inspect revisions: {exc}",
        ) from exc
    if not revision_entries:
        raise DatasetRegistryError("invalid_revision", "Dataset has no revisions")
    revisions: list[DatasetRevision] = []
    for revision_path in revision_entries:
        if (
            revision_path.is_symlink()
            or not revision_path.is_file()
            or revision_path.suffix != ".json"
        ):
            raise DatasetRegistryError(
                "unexpected_entry",
                f"Unexpected revision entry: {revision_path.name}",
            )
        revisions.append(_parse_revision(revision_path, dataset_id))
    revisions.sort(
        key=lambda revision: int(
            REVISION_ID_PATTERN.fullmatch(revision.revision_id).group(1)  # type: ignore[union-attr]
        )
    )
    for index, revision in enumerate(revisions, start=1):
        match = REVISION_ID_PATTERN.fullmatch(revision.revision_id)
        assert match is not None
        if int(match.group(1)) != index:
            raise DatasetRegistryError("wrong_parent", "Revision sequence is not contiguous")
        expected_parent = None if index == 1 else revisions[index - 2].revision_id
        if revision.parent_revision_id != expected_parent:
            raise DatasetRegistryError("wrong_parent", "Revision parent chain is invalid")

    pointer = _read_json_object(entries["current.json"], "invalid_pointer")
    if set(pointer) != {
        "dataset_pointer_schema_version",
        "dataset_id",
        "revision_id",
        "revision_sha256",
    }:
        raise DatasetRegistryError("invalid_pointer", "Dataset pointer fields are invalid")
    if (
        pointer["dataset_pointer_schema_version"] != DATASET_POINTER_SCHEMA_VERSION
        or pointer["dataset_id"] != dataset_id
    ):
        raise DatasetRegistryError("invalid_pointer", "Dataset pointer identity is invalid")
    current = next(
        (revision for revision in revisions if revision.revision_id == pointer["revision_id"]),
        None,
    )
    if current is None:
        raise DatasetRegistryError("invalid_pointer", "Dataset pointer revision is missing")
    if pointer["revision_sha256"] != current.revision_sha256:
        raise DatasetRegistryError(
            "pointer_hash_mismatch",
            "Dataset pointer revision hash does not match",
        )
    return _DatasetState(
        metadata=metadata,
        revisions=tuple(revisions),
        current=current,
    )


def _new_dataset_id(created_at: datetime) -> str:
    return f"dataset-{created_at:%Y%m%d}-{secrets.token_hex(4)}"


def create_dataset(root: Path, display_name: str) -> DatasetMetadata:
    root_path = _dataset_root(root, create=False)
    normalized_name = _validate_display_name(display_name)
    root_path = _dataset_root(root_path, create=True)
    created_at = _utc_now()
    dataset_id = _new_dataset_id(created_at)
    _validate_dataset_id(dataset_id)
    destination = root_path / dataset_id
    if destination.exists() or destination.is_symlink():
        raise DatasetRegistryError("dataset_exists", f"Dataset already exists: {dataset_id}")

    metadata = DatasetMetadata(
        dataset_id=dataset_id,
        display_name=normalized_name,
        created_at=created_at,
        source="live_glove",
        labels=ALLOWED_LABELS,
    )
    empty_catalog = scan_recording_ids(root_path, ())
    revision = _make_revision(
        dataset_id=dataset_id,
        sequence=1,
        parent_revision_id=None,
        created_at=created_at,
        recording_ids=(),
        counts=(0, 0, 0),
        data_fingerprint=empty_catalog.fingerprint,
    )

    staging = Path(tempfile.mkdtemp(prefix=f".{dataset_id}-", suffix=".tmp", dir=root_path))
    try:
        revisions_path = staging / "revisions"
        revisions_path.mkdir()
        _write_new_json(staging / "metadata.json", _metadata_payload(metadata))
        _write_new_json(
            revisions_path / f"{revision.revision_id}.json",
            _revision_payload(revision),
        )
        _write_new_json(staging / "current.json", _pointer_payload(revision))
        _fsync_directory(revisions_path)
        _fsync_directory(staging)
        atomic_publish_directory(staging, destination)
        _fsync_directory(root_path)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return metadata


def load_dataset(root: Path, dataset_id: str) -> LoadedDataset:
    root_path = _dataset_root(root, create=False)
    safe_id = _validate_dataset_id(dataset_id)
    state = _load_dataset_state(root_path, safe_id)
    return LoadedDataset(metadata=state.metadata, revision=state.current)


def load_dataset_revision(
    root: Path,
    dataset_id: str,
    revision_id: str,
) -> LoadedDataset:
    root_path = _dataset_root(root, create=False)
    safe_id = _validate_dataset_id(dataset_id)
    state = _load_dataset_state(root_path, safe_id)
    revision = next(
        (item for item in state.revisions if item.revision_id == revision_id),
        None,
    )
    if revision is None:
        raise DatasetRegistryError(
            "revision_not_found",
            f"Unknown revision for {safe_id}: {revision_id}",
        )
    return LoadedDataset(metadata=state.metadata, revision=revision)


def resolve_dataset_revision(
    root: Path,
    recording_ids: tuple[str, ...],
    data_fingerprint: str,
) -> LoadedDataset:
    root_path = _dataset_root(root, create=False)
    registry = list_datasets(root_path)
    registry.require_clean()
    matches: list[LoadedDataset] = []
    for loaded in registry.datasets:
        state = _load_dataset_state(root_path, loaded.metadata.dataset_id)
        matches.extend(
            LoadedDataset(metadata=state.metadata, revision=revision)
            for revision in state.revisions
            if revision.recording_ids == recording_ids
            and revision.data_fingerprint == data_fingerprint
        )
    if not matches:
        raise DatasetRegistryError(
            "revision_not_found",
            "No dataset revision matches the model provenance",
        )
    if len(matches) != 1:
        raise DatasetRegistryError(
            "ambiguous_revision",
            "Multiple dataset revisions match the model provenance",
        )
    return matches[0]


def dataset_recording_ids(root: Path, dataset_id: str) -> tuple[str, ...]:
    root_path = _dataset_root(root, create=False)
    safe_id = _validate_dataset_id(dataset_id)
    state = _load_dataset_state(root_path, safe_id)
    return tuple(
        sorted(
            {
                recording_id
                for revision in state.revisions
                for recording_id in revision.recording_ids
            }
        )
    )


def delete_dataset_storage(
    root: Path,
    data_root: Path,
    dataset_id: str,
) -> tuple[str, ...]:
    root_path = _dataset_root(root, create=False)
    safe_id = _validate_dataset_id(dataset_id)
    owned_ids = dataset_recording_ids(root_path, safe_id)
    recording_paths = [Path(data_root) / recording_id for recording_id in owned_ids]
    for path in recording_paths:
        if path.parent != Path(data_root) or path.is_symlink() or not path.is_dir():
            raise DatasetRegistryError(
                "invalid_recording",
                f"Owned recording is missing or unsafe: {path.name}",
            )
    destination = root_path / safe_id
    if destination.is_symlink() or not destination.is_dir():
        raise DatasetRegistryError("dataset_not_found", f"Unknown dataset: {safe_id}")
    for path in recording_paths:
        shutil.rmtree(path)
    shutil.rmtree(destination)
    _fsync_directory(Path(data_root))
    _fsync_directory(root_path)
    return owned_ids


def load_active_dataset(root: Path) -> LoadedDataset:
    root_path = _dataset_root(root, create=False)
    pointer = _read_json_object(root_path / "active.json", "active_dataset_missing")
    if set(pointer) != {
        "active_dataset_pointer_schema_version",
        "dataset_id",
        "revision_id",
        "revision_sha256",
    }:
        raise DatasetRegistryError(
            "invalid_active_pointer",
            "Active dataset pointer fields are invalid",
        )
    if pointer["active_dataset_pointer_schema_version"] != ACTIVE_DATASET_POINTER_SCHEMA_VERSION:
        raise DatasetRegistryError(
            "invalid_active_pointer",
            "Unsupported active dataset pointer schema",
        )
    dataset_id = _validate_dataset_id(pointer["dataset_id"])
    loaded = load_dataset(root_path, dataset_id)
    if (
        pointer["revision_id"] != loaded.revision.revision_id
        or pointer["revision_sha256"] != loaded.revision.revision_sha256
    ):
        raise DatasetRegistryError(
            "active_pointer_mismatch",
            "Active dataset pointer does not match its current revision",
        )
    return loaded


def activate_dataset(root: Path, dataset_id: str) -> LoadedDataset:
    root_path = _dataset_root(root, create=False)
    loaded = load_dataset(root_path, dataset_id)
    _atomic_write_json(root_path / "active.json", _active_pointer_payload(loaded.revision))
    return loaded


def list_datasets(root: Path) -> DatasetRegistryCatalog:
    root_path = _dataset_root(root, create=False)
    if not root_path.exists():
        return DatasetRegistryCatalog(datasets=(), issues=())
    datasets: list[LoadedDataset] = []
    issues: list[DatasetRegistryIssue] = []
    seen_ids: set[str] = set()
    try:
        entries = sorted(root_path.iterdir(), key=lambda item: item.name)
    except OSError as exc:
        return DatasetRegistryCatalog(
            datasets=(),
            issues=(
                DatasetRegistryIssue(
                    path=root_path.name or ".",
                    code="invalid_dataset_root",
                    message=str(exc),
                ),
            ),
        )
    for path in entries:
        if path.name == "active.json":
            if path.is_symlink() or not path.is_file():
                issues.append(
                    DatasetRegistryIssue(
                        path=path.name,
                        code="unexpected_entry",
                        message="active.json must be a regular file",
                    )
                )
            continue
        if path.is_symlink():
            issues.append(
                DatasetRegistryIssue(
                    path=path.name,
                    code="symlink",
                    message="Dataset directories cannot be symlinks",
                )
            )
            continue
        if not path.is_dir():
            issues.append(
                DatasetRegistryIssue(
                    path=path.name,
                    code="unexpected_entry",
                    message="Registry entries must be dataset directories",
                )
            )
            continue
        try:
            safe_id = _validate_dataset_id(path.name)
            loaded = load_dataset(root_path, safe_id)
            if loaded.metadata.dataset_id in seen_ids:
                raise DatasetRegistryError(
                    "duplicate_dataset_id",
                    f"Duplicate dataset ID: {loaded.metadata.dataset_id}",
                )
            seen_ids.add(loaded.metadata.dataset_id)
            datasets.append(loaded)
        except DatasetRegistryError as exc:
            issues.append(DatasetRegistryIssue(path=path.name, code=exc.code, message=str(exc)))
    return DatasetRegistryCatalog(
        datasets=tuple(sorted(datasets, key=lambda item: item.metadata.dataset_id)),
        issues=tuple(sorted(issues, key=lambda issue: (issue.path, issue.code, issue.message))),
    )


def inspect_recording_ownership(root: Path) -> RecordingOwnership:
    root_path = _dataset_root(root, create=False)
    if not root_path.exists():
        return RecordingOwnership(entries=())
    owners: dict[str, str] = {}
    catalog = list_datasets(root_path)
    catalog.require_clean()
    for loaded in catalog.datasets:
        state = _load_dataset_state(root_path, loaded.metadata.dataset_id)
        for revision in state.revisions:
            for recording_id in revision.recording_ids:
                existing = owners.get(recording_id)
                if existing is not None and existing != loaded.metadata.dataset_id:
                    raise DatasetRegistryError(
                        "ownership_conflict",
                        f"Recording {recording_id} belongs to both {existing} "
                        f"and {loaded.metadata.dataset_id}",
                    )
                owners[recording_id] = loaded.metadata.dataset_id
    return RecordingOwnership(entries=tuple(sorted(owners.items())))


def append_recording(
    dataset_root: Path,
    data_root: Path,
    dataset_id: str,
    recording_id: str,
    profile: CalibrationProfile = LEAN_FULL_RANGE_ADC_PROFILE,
) -> DatasetRevision:
    root_path = _dataset_root(dataset_root, create=False)
    safe_dataset_id = _validate_dataset_id(dataset_id)
    if not isinstance(recording_id, str) or RECORDING_ID_PATTERN.fullmatch(recording_id) is None:
        raise DatasetRegistryError("invalid_recording_id", "Recording ID is invalid")
    state = _load_dataset_state(root_path, safe_dataset_id)
    if state.current != state.revisions[-1]:
        raise DatasetRegistryError(
            "orphan_revision",
            "Dataset has revisions newer than its current pointer",
        )
    if recording_id in state.current.recording_ids:
        raise DatasetRegistryError(
            "duplicate_recording",
            f"Recording already belongs to the current revision: {recording_id}",
        )
    owner = inspect_recording_ownership(root_path).owner_for(recording_id)
    if owner is not None and owner != safe_dataset_id:
        raise DatasetRegistryError(
            "ownership_conflict",
            f"Recording {recording_id} already belongs to dataset {owner}",
        )

    proposed_ids = tuple(sorted((*state.current.recording_ids, recording_id)))
    catalog = scan_recording_ids(data_root, proposed_ids, profile)
    try:
        catalog.require_clean()
    except DatasetCatalogError as exc:
        raise DatasetRegistryError("invalid_recordings", str(exc)) from exc
    counts_map = catalog.counts
    counts = tuple(counts_map[label] for label in ALLOWED_LABELS)
    revision = _make_revision(
        dataset_id=safe_dataset_id,
        sequence=len(state.revisions) + 1,
        parent_revision_id=state.current.revision_id,
        created_at=_utc_now(),
        recording_ids=proposed_ids,
        counts=counts,  # type: ignore[arg-type]
        data_fingerprint=catalog.fingerprint,
    )

    dataset_path = root_path / safe_dataset_id
    revision_path = dataset_path / "revisions" / f"{revision.revision_id}.json"
    try:
        _write_new_json(revision_path, _revision_payload(revision))
    except FileExistsError as exc:
        raise DatasetRegistryError(
            "revision_exists",
            f"Revision already exists: {revision.revision_id}",
        ) from exc
    _fsync_directory(revision_path.parent)
    _atomic_write_json(dataset_path / "current.json", _pointer_payload(revision))
    return revision
