"""Deterministic catalog of valid lean-prototype recording directories."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from asl_glove.calibration import CalibrationError, CalibrationProfile
from asl_glove.features import (
    LEAN_FULL_RANGE_ADC_PROFILE,
    FeatureError,
    RecordingFeatures,
    extract_recording_features,
)
from asl_glove.lean import ALLOWED_LABELS, REQUIRED_SAMPLES
from asl_glove.recordings import (
    RECORDING_ID_PATTERN,
    RECORDING_SCHEMA_VERSION,
    Recording,
    RecordingError,
    load_recording,
)

LEAN_RECORDING_SAMPLE_COUNT = REQUIRED_SAMPLES
DATASET_FINGERPRINT_SCHEMA_VERSION = 1


class DatasetCatalogError(ValueError):
    """Raised when a consumer requires a clean dataset but issues are present."""


@dataclass(frozen=True, slots=True)
class DatasetRecording:
    path: Path
    recording: Recording
    features: RecordingFeatures


@dataclass(frozen=True, slots=True)
class DatasetIssue:
    path: str
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class DatasetCatalog:
    recordings: tuple[DatasetRecording, ...]
    issues: tuple[DatasetIssue, ...]
    fingerprint: str

    @property
    def counts(self) -> dict[str, int]:
        """Return a fresh fixed-key count map so callers cannot mutate catalog state."""
        counts = {label: 0 for label in ALLOWED_LABELS}
        for item in self.recordings:
            counts[item.recording.label] += 1
        return counts

    @property
    def is_clean(self) -> bool:
        return not self.issues

    def require_clean(self) -> DatasetCatalog:
        """Reject any catalog with visible invalid or incompatible entries."""
        if self.issues:
            count = len(self.issues)
            suffix = "" if count == 1 else "s"
            raise DatasetCatalogError(
                f"Dataset contains {count} dataset issue{suffix}; "
                "fix or remove them before training"
            )
        return self


def _issue(path: Path, code: str, message: str) -> DatasetIssue:
    return DatasetIssue(path=path.name, code=code, message=message)


def _semantic_recording(item: DatasetRecording) -> dict[str, object]:
    recording = item.recording
    return {
        "recording_schema_version": RECORDING_SCHEMA_VERSION,
        "recording_id": recording.recording_id,
        "session_id": recording.session_id,
        "label": recording.label,
        "calibration_id": recording.calibration_id,
        "started_at": recording.started_at.isoformat(),
        "samples": [
            {
                "schema_version": packet.schema_version,
                "boot_id": packet.boot_id,
                "sequence": packet.sequence,
                "timestamp_ms": packet.timestamp_ms,
                "flex": list(packet.flex),
            }
            for packet in recording.packets
        ],
    }


def _fingerprint(recordings: tuple[DatasetRecording, ...]) -> str:
    payload = {
        "dataset_fingerprint_schema_version": DATASET_FINGERPRINT_SCHEMA_VERSION,
        "recordings": [_semantic_recording(item) for item in recordings],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _entries_or_issue(root: Path) -> tuple[list[Path], DatasetIssue | None]:
    try:
        if not root.exists():
            return [], None
        if not root.is_dir():
            return [], DatasetIssue(
                path=root.name or ".",
                code="invalid_root",
                message="Dataset root is not a directory",
            )
        return sorted(root.iterdir(), key=lambda path: path.name), None
    except OSError as exc:
        return [], DatasetIssue(
            path=root.name or ".",
            code="unreadable_root",
            message=f"Could not read dataset root: {exc}",
        )


def _load_recording_path(
    path: Path,
    profile: CalibrationProfile,
) -> DatasetRecording | DatasetIssue:
    try:
        if path.is_symlink():
            return _issue(path, "symlink", "Symlink entries are not accepted as recordings")
        if not path.exists():
            return _issue(path, "missing_recording", "Referenced recording does not exist")
        if not path.is_dir():
            return _issue(
                path,
                "unexpected_entry",
                "Dataset entries must be recording directories",
            )
    except OSError as exc:
        return _issue(path, "invalid_recording", f"Could not inspect entry: {exc}")

    try:
        recording = load_recording(path)
    except (OSError, RecordingError) as exc:
        return _issue(path, "invalid_recording", str(exc))

    if recording.label not in ALLOWED_LABELS:
        return _issue(path, "unknown_label", "Lean dataset labels must be exactly A, B, or C")
    if recording.calibration_id != profile.calibration_id:
        return _issue(
            path,
            "calibration_mismatch",
            "Recording calibration_id does not match the selected lean profile",
        )
    if len(recording.packets) != LEAN_RECORDING_SAMPLE_COUNT:
        return _issue(
            path,
            "sample_count",
            f"Lean recordings require exactly {LEAN_RECORDING_SAMPLE_COUNT} samples",
        )

    try:
        features = extract_recording_features(recording, profile)
    except (CalibrationError, FeatureError) as exc:
        return _issue(path, "feature_error", str(exc))

    return DatasetRecording(path=path, recording=recording, features=features)


def _catalog(
    valid: list[DatasetRecording],
    issues: list[DatasetIssue],
) -> DatasetCatalog:
    recordings = tuple(
        sorted(valid, key=lambda item: (item.recording.recording_id, item.path.name))
    )
    ordered_issues = tuple(sorted(issues, key=lambda item: (item.path, item.code, item.message)))
    return DatasetCatalog(
        recordings=recordings,
        issues=ordered_issues,
        fingerprint=_fingerprint(recordings),
    )


def _is_safe_recording_id(recording_id: object) -> bool:
    return (
        isinstance(recording_id, str) and RECORDING_ID_PATTERN.fullmatch(recording_id) is not None
    )


def scan_recording_ids(
    data_root: str | Path,
    recording_ids: Sequence[str],
    profile: CalibrationProfile = LEAN_FULL_RANGE_ADC_PROFILE,
) -> DatasetCatalog:
    """Load only the exact recording IDs referenced by one immutable revision."""
    root = Path(data_root)
    try:
        if root.exists() and not root.is_dir():
            return _catalog(
                [],
                [
                    DatasetIssue(
                        path=root.name or ".",
                        code="invalid_root",
                        message="Dataset root is not a directory",
                    )
                ],
            )
    except OSError as exc:
        return _catalog(
            [],
            [
                DatasetIssue(
                    path=root.name or ".",
                    code="unreadable_root",
                    message=f"Could not read dataset root: {exc}",
                )
            ],
        )

    valid: list[DatasetRecording] = []
    issues: list[DatasetIssue] = []
    seen: set[str] = set()
    for requested_id in recording_ids:
        if not _is_safe_recording_id(requested_id):
            issues.append(
                DatasetIssue(
                    path=str(requested_id),
                    code="invalid_recording_id",
                    message="Recording IDs must be single safe path components",
                )
            )
            continue
        if requested_id in seen:
            issues.append(
                DatasetIssue(
                    path=requested_id,
                    code="duplicate_recording_id",
                    message="A recording cannot appear twice in one dataset revision",
                )
            )
            continue
        seen.add(requested_id)

        result = _load_recording_path(root / requested_id, profile)
        if isinstance(result, DatasetIssue):
            issues.append(result)
        else:
            valid.append(result)

    return _catalog(valid, issues)


def scan_dataset(
    root: str | Path,
    profile: CalibrationProfile = LEAN_FULL_RANGE_ADC_PROFILE,
) -> DatasetCatalog:
    """Load valid A/B/C recordings and report every rejected filesystem entry."""
    root_path = Path(root)
    entries, root_issue = _entries_or_issue(root_path)
    issues: list[DatasetIssue] = [] if root_issue is None else [root_issue]
    valid: list[DatasetRecording] = []

    for path in entries:
        if path.name == ".gitkeep":
            continue
        result = _load_recording_path(path, profile)
        if isinstance(result, DatasetIssue):
            issues.append(result)
        else:
            valid.append(result)

    return _catalog(valid, issues)
