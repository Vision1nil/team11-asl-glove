"""Deterministic catalog of immutable wrist-motion recordings."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from asl_glove.motion import MOTION_LABELS
from asl_glove.motion_features import (
    MotionFeatureError,
    MotionRecordingFeatures,
    extract_motion_recording_features,
)
from asl_glove.motion_recordings import (
    MotionRecording,
    MotionRecordingError,
    load_motion_recording,
)

MOTION_DATASET_FINGERPRINT_SCHEMA_VERSION = 1


class MotionDatasetError(ValueError):
    """Raised when a consumer requires a clean motion dataset."""


@dataclass(frozen=True, slots=True)
class MotionDatasetRecording:
    path: Path
    recording: MotionRecording
    features: MotionRecordingFeatures
    raw_sha256: str


@dataclass(frozen=True, slots=True)
class MotionDatasetIssue:
    path: str
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class MotionDatasetCatalog:
    recordings: tuple[MotionDatasetRecording, ...]
    issues: tuple[MotionDatasetIssue, ...]
    fingerprint: str

    @property
    def counts(self) -> dict[str, int]:
        counts = {label: 0 for label in MOTION_LABELS}
        for item in self.recordings:
            counts[item.recording.label] += 1
        return counts

    @property
    def is_clean(self) -> bool:
        return not self.issues

    def require_clean(self) -> MotionDatasetCatalog:
        if self.issues:
            count = len(self.issues)
            suffix = "" if count == 1 else "s"
            raise MotionDatasetError(
                f"Motion dataset contains {count} issue{suffix}; fix or remove them before training"
            )
        return self


def _issue(path: Path, code: str, message: str) -> MotionDatasetIssue:
    return MotionDatasetIssue(path=path.name, code=code, message=message)


def _raw_recording_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for name in ("metadata.json", "samples.csv"):
        raw = (path / name).read_bytes()
        encoded_name = name.encode("utf-8")
        digest.update(len(encoded_name).to_bytes(4, "big"))
        digest.update(encoded_name)
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def _fingerprint(recordings: tuple[MotionDatasetRecording, ...]) -> str:
    digest = hashlib.sha256()
    digest.update(f"motion-dataset:{MOTION_DATASET_FINGERPRINT_SCHEMA_VERSION}\n".encode())
    for item in sorted(recordings, key=lambda value: value.recording.recording_id):
        recording_id = item.recording.recording_id.encode("utf-8")
        digest.update(len(recording_id).to_bytes(4, "big"))
        digest.update(recording_id)
        digest.update(bytes.fromhex(item.raw_sha256))
    return digest.hexdigest()


def _load_entry(path: Path) -> MotionDatasetRecording | MotionDatasetIssue:
    try:
        if path.is_symlink():
            return _issue(path, "symlink", "Symlink entries are not motion recordings")
        if not path.is_dir():
            return _issue(
                path,
                "unexpected_entry",
                "Motion dataset entries must be recording directories",
            )
    except OSError as exc:
        return _issue(path, "invalid_recording", f"Could not inspect entry: {exc}")

    try:
        recording = load_motion_recording(path)
        features = extract_motion_recording_features(recording)
        raw_sha256 = _raw_recording_hash(path)
    except (OSError, MotionFeatureError, MotionRecordingError) as exc:
        return _issue(path, "invalid_recording", str(exc))
    return MotionDatasetRecording(
        path=path,
        recording=recording,
        features=features,
        raw_sha256=raw_sha256,
    )


def scan_motion_dataset(root: str | Path) -> MotionDatasetCatalog:
    """Load valid motion recordings while reporting every rejected entry."""
    root_path = Path(root)
    issues: list[MotionDatasetIssue] = []
    valid: list[MotionDatasetRecording] = []
    try:
        if not root_path.exists():
            entries: list[Path] = []
        elif not root_path.is_dir():
            entries = []
            issues.append(
                MotionDatasetIssue(
                    path=root_path.name or ".",
                    code="invalid_root",
                    message="Motion dataset root is not a directory",
                )
            )
        else:
            entries = sorted(root_path.iterdir(), key=lambda path: path.name)
    except OSError as exc:
        entries = []
        issues.append(
            MotionDatasetIssue(
                path=root_path.name or ".",
                code="unreadable_root",
                message=f"Could not read motion dataset root: {exc}",
            )
        )

    for path in entries:
        if path.name == ".gitkeep":
            continue
        result = _load_entry(path)
        if isinstance(result, MotionDatasetIssue):
            issues.append(result)
        else:
            valid.append(result)

    recordings = tuple(
        sorted(valid, key=lambda item: (item.recording.recording_id, item.path.name))
    )
    ordered_issues = tuple(sorted(issues, key=lambda item: (item.path, item.code, item.message)))
    return MotionDatasetCatalog(
        recordings=recordings,
        issues=ordered_issues,
        fingerprint=_fingerprint(recordings),
    )


__all__ = [
    "MotionDatasetCatalog",
    "MotionDatasetError",
    "MotionDatasetIssue",
    "MotionDatasetRecording",
    "scan_motion_dataset",
]
