"""Retired schema-v1 dataset migration compatibility surface."""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import pairwise
from pathlib import Path

from asl_glove.dataset import DatasetCatalogError, scan_dataset, scan_recording_ids
from asl_glove.dataset_registry import (
    DatasetMetadata,
    DatasetRegistryError,
    DatasetRevision,
    _atomic_write_json,
    _dataset_root,
    _fsync_directory,
    _load_dataset_state,
    _make_revision,
    _metadata_payload,
    _pointer_payload,
    _revision_payload,
    _write_new_json,
)
from asl_glove.features import LEAN_FULL_RANGE_ADC_PROFILE
from asl_glove.filesystem import atomic_publish_directory
from asl_glove.lean import ALLOWED_LABELS
from asl_glove.model_artifacts import (
    MODEL_ARTIFACT_SCHEMA_VERSION,
    ModelArtifactError,
    ModelManifest,
    _json_object,
    _model_root,
    _parse_manifest,
    _read_model_bytes,
    _read_regular_file,
    _sha256,
    _validate_dataset,
)
from asl_glove.runtime_lock import RuntimeProcessLock

LEGACY_DATASET_ID = "legacy-abc"
LEGACY_DATASET_NAME = "Legacy A B C"
ACTIVE_DATASET_POINTER_SCHEMA_VERSION = 1


class DatasetMigrationError(ValueError):
    """Raised when legacy state cannot be mapped without guessing or data loss."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class MigrationRevision:
    revision_id: str
    recording_ids: tuple[str, ...]
    data_fingerprint: str


@dataclass(frozen=True, slots=True)
class MigrationModel:
    model_id: str
    revision_id: str
    recording_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MigrationReport:
    applied: bool
    changed: bool
    dataset_id: str
    recording_count: int
    model_count: int
    active_model_id: str
    revisions: tuple[MigrationRevision, ...]
    models: tuple[MigrationModel, ...]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class _DiscoveredModel:
    manifest: ModelManifest
    created_at: datetime


@dataclass(frozen=True, slots=True)
class _MigrationState:
    metadata: DatasetMetadata
    revisions: tuple[DatasetRevision, ...]
    models: tuple[_DiscoveredModel, ...]
    active_model_id: str


def _runtime_root(data_root: Path, dataset_root: Path, model_root: Path) -> Path:
    roots = (data_root, dataset_root, model_root)
    if any(not root.is_absolute() for root in roots):
        raise DatasetMigrationError("invalid_runtime_root", "All runtime roots must be absolute")
    parents = {root.parent for root in roots}
    if len(parents) != 1:
        raise DatasetMigrationError(
            "invalid_runtime_root",
            "Recording, dataset, and model roots must share one runtime directory",
        )
    return parents.pop()


def _parse_active_model_id(root: Path) -> str:
    pointer_path = root / "current.json"
    try:
        pointer_bytes = _read_regular_file(pointer_path, "current.json")
        pointer = _json_object(pointer_bytes, "current.json")
    except ModelArtifactError as exc:
        raise DatasetMigrationError("invalid_model_pointer", str(exc)) from exc
    if set(pointer) != {"artifact_schema_version", "manifest_sha256", "model_id"}:
        raise DatasetMigrationError(
            "invalid_model_pointer",
            "current.json fields do not match the artifact schema",
        )
    if pointer["artifact_schema_version"] != MODEL_ARTIFACT_SCHEMA_VERSION:
        raise DatasetMigrationError("invalid_model_pointer", "Unsupported model pointer schema")
    model_id = pointer["model_id"]
    manifest_hash = pointer["manifest_sha256"]
    if not isinstance(model_id, str) or not isinstance(manifest_hash, str):
        raise DatasetMigrationError("invalid_model_pointer", "Model pointer values are invalid")
    manifest_path = root / model_id / "manifest.json"
    try:
        manifest_bytes = _read_regular_file(manifest_path, "manifest.json")
    except ModelArtifactError as exc:
        raise DatasetMigrationError("invalid_model_pointer", str(exc)) from exc
    if _sha256(manifest_bytes) != manifest_hash:
        raise DatasetMigrationError(
            "invalid_model_pointer",
            "Active manifest hash does not match current.json",
        )
    return model_id


def _discover_models(model_root: Path, data_root: Path) -> tuple[tuple[_DiscoveredModel, ...], str]:
    try:
        root = _model_root(model_root, create=False)
        entries = sorted(root.iterdir(), key=lambda path: path.name)
    except (OSError, ModelArtifactError) as exc:
        raise DatasetMigrationError("invalid_model_root", str(exc)) from exc
    active_model_id = _parse_active_model_id(root)
    models: list[_DiscoveredModel] = []
    for entry in entries:
        if entry.name == "current.json":
            if entry.is_symlink() or not entry.is_file():
                raise DatasetMigrationError(
                    "invalid_model_root",
                    "current.json must be a regular file",
                )
            continue
        if entry.is_symlink() or not entry.is_dir():
            raise DatasetMigrationError(
                "invalid_model_root",
                f"Unexpected model-root entry: {entry.name}",
            )
        try:
            children = {child.name for child in entry.iterdir()}
        except OSError as exc:
            raise DatasetMigrationError("invalid_model_root", str(exc)) from exc
        if children != {"manifest.json", "model.joblib"}:
            raise DatasetMigrationError(
                "invalid_model_root",
                f"Model {entry.name} has unexpected or missing files",
            )
        try:
            manifest_bytes = _read_regular_file(entry / "manifest.json", "manifest.json")
            manifest = _parse_manifest(
                manifest_bytes,
                entry.name,
                LEAN_FULL_RANGE_ADC_PROFILE.calibration_id,
            )
            catalog = scan_recording_ids(
                data_root,
                manifest.dataset_recording_ids,
                LEAN_FULL_RANGE_ADC_PROFILE,
            )
            catalog.require_clean()
            if catalog.fingerprint != manifest.dataset_fingerprint:
                raise DatasetMigrationError(
                    "fingerprint_mismatch",
                    f"Model {entry.name} dataset fingerprint does not match its recordings",
                )
            _validate_dataset(manifest, catalog)
            _read_model_bytes(root, manifest)
            created_at = datetime.fromisoformat(manifest.created_at)
        except DatasetMigrationError:
            raise
        except DatasetCatalogError as exc:
            raise DatasetMigrationError(
                "invalid_recordings",
                f"Model {entry.name} references invalid recordings",
            ) from exc
        except ModelArtifactError as exc:
            code = "fingerprint_mismatch" if exc.code == "model_stale" else "invalid_model"
            raise DatasetMigrationError(code, f"Model {entry.name}: {exc}") from exc
        models.append(_DiscoveredModel(manifest=manifest, created_at=created_at))
    if not models:
        raise DatasetMigrationError("model_missing", "No legacy model artifacts were found")
    if active_model_id not in {item.manifest.model_id for item in models}:
        raise DatasetMigrationError(
            "invalid_model_pointer",
            "The active model is not present in the validated model set",
        )
    return (
        tuple(sorted(models, key=lambda item: (item.created_at, item.manifest.model_id))),
        active_model_id,
    )


def _build_state(data_root: Path, model_root: Path) -> _MigrationState:
    try:
        full_catalog = scan_dataset(data_root, LEAN_FULL_RANGE_ADC_PROFILE).require_clean()
    except DatasetCatalogError as exc:
        raise DatasetMigrationError("invalid_recordings", str(exc)) from exc
    if not full_catalog.recordings:
        raise DatasetMigrationError("empty_dataset", "No legacy recordings were found")
    models, active_model_id = _discover_models(model_root, data_root)
    full_ids = tuple(sorted(item.recording.recording_id for item in full_catalog.recordings))
    distinct_sets = {model.manifest.dataset_recording_ids for model in models}
    ordered_sets = sorted(distinct_sets, key=lambda ids: (len(ids), ids))
    for previous, current in pairwise(ordered_sets):
        if not set(previous) < set(current):
            raise DatasetMigrationError(
                "ambiguous_provenance",
                "Legacy model datasets are not a strictly nested history",
            )
    if ordered_sets and not set(ordered_sets[-1]).issubset(full_ids):
        raise DatasetMigrationError(
            "ambiguous_provenance",
            "A model references recordings outside the current legacy dataset",
        )
    if not ordered_sets or ordered_sets[-1] != full_ids:
        ordered_sets.append(full_ids)

    all_started = [item.recording.started_at for item in full_catalog.recordings]
    metadata = DatasetMetadata(
        dataset_id=LEGACY_DATASET_ID,
        display_name=LEGACY_DATASET_NAME,
        created_at=min(all_started),
        source="live_glove",
        labels=ALLOWED_LABELS,
    )
    revisions: list[DatasetRevision] = []
    parent: str | None = None
    for sequence, recording_ids in enumerate(ordered_sets, start=1):
        catalog = scan_recording_ids(
            data_root,
            recording_ids,
            LEAN_FULL_RANGE_ADC_PROFILE,
        )
        try:
            catalog.require_clean()
        except DatasetCatalogError as exc:
            raise DatasetMigrationError("invalid_recordings", str(exc)) from exc
        matching_times = [
            model.created_at
            for model in models
            if model.manifest.dataset_recording_ids == recording_ids
        ]
        created_at = min(matching_times) if matching_times else max(all_started)
        counts = tuple(catalog.counts[label] for label in ALLOWED_LABELS)
        revision = _make_revision(
            dataset_id=LEGACY_DATASET_ID,
            sequence=sequence,
            parent_revision_id=parent,
            created_at=created_at,
            recording_ids=recording_ids,
            counts=counts,
            data_fingerprint=catalog.fingerprint,
        )
        revisions.append(revision)
        parent = revision.revision_id
    return _MigrationState(
        metadata=metadata,
        revisions=tuple(revisions),
        models=models,
        active_model_id=active_model_id,
    )


def _same_published_dataset(root: Path, expected: _MigrationState) -> bool:
    destination = root / LEGACY_DATASET_ID
    if not destination.exists() and not destination.is_symlink():
        return False
    try:
        actual = _load_dataset_state(root, LEGACY_DATASET_ID)
    except DatasetRegistryError as exc:
        raise DatasetMigrationError(
            "registry_conflict",
            f"Existing legacy dataset is invalid: {exc}",
        ) from exc
    if (
        actual.metadata != expected.metadata
        or actual.revisions != expected.revisions
        or actual.current != expected.revisions[-1]
    ):
        raise DatasetMigrationError(
            "registry_conflict",
            "Existing legacy dataset does not match the discovered runtime",
        )
    return True


def _active_pointer_payload(revision: DatasetRevision) -> dict[str, object]:
    return {
        "active_dataset_pointer_schema_version": ACTIVE_DATASET_POINTER_SCHEMA_VERSION,
        "dataset_id": LEGACY_DATASET_ID,
        "revision_id": revision.revision_id,
        "revision_sha256": revision.revision_sha256,
    }


def _active_pointer_matches(root: Path, revision: DatasetRevision) -> bool:
    path = root / "active.json"
    if not path.exists() and not path.is_symlink():
        return False
    if path.is_symlink() or not path.is_file():
        raise DatasetMigrationError(
            "registry_conflict",
            "Existing active dataset pointer is unsafe",
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetMigrationError(
            "registry_conflict",
            "Existing active dataset pointer is invalid",
        ) from exc
    if payload != _active_pointer_payload(revision):
        raise DatasetMigrationError(
            "registry_conflict",
            "Existing active dataset pointer selects different state",
        )
    return True


def _publish_dataset(root: Path, state: _MigrationState) -> None:
    destination = root / LEGACY_DATASET_ID
    staging = Path(tempfile.mkdtemp(prefix=f".{LEGACY_DATASET_ID}-", suffix=".tmp", dir=root))
    try:
        revisions_path = staging / "revisions"
        revisions_path.mkdir()
        _write_new_json(staging / "metadata.json", _metadata_payload(state.metadata))
        for revision in state.revisions:
            _write_new_json(
                revisions_path / f"{revision.revision_id}.json",
                _revision_payload(revision),
            )
        _write_new_json(staging / "current.json", _pointer_payload(state.revisions[-1]))
        _fsync_directory(revisions_path)
        _fsync_directory(staging)
        atomic_publish_directory(staging, destination)
        _fsync_directory(root)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _write_active_pointer(root: Path, revision: DatasetRevision) -> None:
    _atomic_write_json(root / "active.json", _active_pointer_payload(revision))


def _report(state: _MigrationState, *, applied: bool, changed: bool) -> MigrationReport:
    revision_by_ids = {revision.recording_ids: revision for revision in state.revisions}
    return MigrationReport(
        applied=applied,
        changed=changed,
        dataset_id=LEGACY_DATASET_ID,
        recording_count=len(state.revisions[-1].recording_ids),
        model_count=len(state.models),
        active_model_id=state.active_model_id,
        revisions=tuple(
            MigrationRevision(
                revision_id=revision.revision_id,
                recording_ids=revision.recording_ids,
                data_fingerprint=revision.data_fingerprint,
            )
            for revision in state.revisions
        ),
        models=tuple(
            MigrationModel(
                model_id=model.manifest.model_id,
                revision_id=revision_by_ids[model.manifest.dataset_recording_ids].revision_id,
                recording_ids=model.manifest.dataset_recording_ids,
            )
            for model in state.models
        ),
    )


def migrate_legacy_runtime(
    *,
    data_root: Path,
    dataset_root: Path,
    model_root: Path,
    apply: bool,
) -> MigrationReport:
    """Reject every retired schema-v1 migration request without inspecting paths."""
    raise DatasetMigrationError(
        "legacy_migration_retired",
        "Legacy schema-v1 migration is retired; use isolated unified-v2 storage",
    )
    data_path = Path(data_root)
    dataset_path = Path(dataset_root)
    model_path = Path(model_root)
    runtime_root = _runtime_root(data_path, dataset_path, model_path)
    with RuntimeProcessLock.acquire(runtime_root / ".asl-glove.lock", "dataset migration"):
        state = _build_state(data_path, model_path)
        root_exists = dataset_path.exists()
        if root_exists:
            root = _dataset_root(dataset_path, create=False)
            dataset_matches = _same_published_dataset(root, state)
            pointer_matches = (
                _active_pointer_matches(root, state.revisions[-1]) if dataset_matches else False
            )
        else:
            dataset_matches = False
            pointer_matches = False
        changed = not (dataset_matches and pointer_matches)
        if not apply:
            return _report(state, applied=False, changed=changed)

        root = _dataset_root(dataset_path, create=True)
        if not dataset_matches:
            _publish_dataset(root, state)
        if not pointer_matches:
            _write_active_pointer(root, state.revisions[-1])
        return _report(state, applied=True, changed=changed)
