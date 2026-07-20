"""Deterministic catalog of immutable wrist-motion recordings."""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from asl_glove.calibration import CalibrationProfile
from asl_glove.motion import MOTION_LABELS
from asl_glove.motion_features import (
    MotionFeatureError,
    MotionRecordingFeatures,
    extract_motion_recording_features,
)
from asl_glove.motion_recordings import (
    MotionRecording,
    MotionRecordingError,
    MotionRecordingSymlinkError,
    load_motion_recording_bytes,
    read_motion_recording_bytes,
)
from asl_glove.recordings import RECORDING_ID_PATTERN

MOTION_DATASET_FINGERPRINT_SCHEMA_VERSION = 2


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
    calibration_id: str
    imu_profile_id: str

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


def _raw_recording_hash(metadata_bytes: bytes, samples_bytes: bytes) -> str:
    digest = hashlib.sha256()
    for name, raw in (
        ("metadata.json", metadata_bytes),
        ("samples.csv", samples_bytes),
    ):
        encoded_name = name.encode("utf-8")
        digest.update(len(encoded_name).to_bytes(4, "big"))
        digest.update(encoded_name)
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def _fingerprint(
    recordings: tuple[MotionDatasetRecording, ...],
    calibration_id: str,
    imu_profile_id: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(f"motion-dataset:{MOTION_DATASET_FINGERPRINT_SCHEMA_VERSION}\n".encode())
    for value in (calibration_id, imu_profile_id):
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
    for item in sorted(recordings, key=lambda value: value.recording.recording_id):
        recording_id = item.recording.recording_id.encode("utf-8")
        digest.update(len(recording_id).to_bytes(4, "big"))
        digest.update(recording_id)
        digest.update(bytes.fromhex(item.raw_sha256))
    return digest.hexdigest()


def _load_entry(
    root_fd: int,
    root_path: Path,
    entry_name: str,
    profile: CalibrationProfile,
    imu_profile_id: str,
) -> MotionDatasetRecording | MotionDatasetIssue:
    path = root_path / entry_name
    try:
        entry_stat = os.stat(entry_name, dir_fd=root_fd, follow_symlinks=False)
        if stat.S_ISLNK(entry_stat.st_mode):
            return _issue(path, "symlink", "Symlink entries are not motion recordings")
        if not stat.S_ISDIR(entry_stat.st_mode):
            return _issue(
                path,
                "unexpected_entry",
                "Motion dataset entries must be recording directories",
            )
    except OSError as exc:
        return _issue(path, "invalid_recording", f"Could not inspect entry: {exc}")

    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        recording_fd = os.open(entry_name, directory_flags, dir_fd=root_fd)
    except OSError as exc:
        return _issue(
            path,
            "invalid_recording",
            f"Could not safely open recording directory: {exc}",
        )
    try:
        opened_entry = os.fstat(recording_fd)
        if not stat.S_ISDIR(opened_entry.st_mode):
            return _issue(
                path,
                "invalid_recording",
                "Motion recording entry must be a directory",
            )
        if (opened_entry.st_dev, opened_entry.st_ino) != (
            entry_stat.st_dev,
            entry_stat.st_ino,
        ):
            return _issue(
                path,
                "invalid_recording",
                "Motion recording entry changed while it was being opened",
            )
        metadata_bytes, samples_bytes = read_motion_recording_bytes(recording_fd)
    except MotionRecordingSymlinkError as exc:
        return _issue(path, "symlink", str(exc))
    except (OSError, MotionRecordingError) as exc:
        return _issue(path, "invalid_recording", str(exc))
    finally:
        os.close(recording_fd)

    try:
        recording = load_motion_recording_bytes(
            entry_name,
            metadata_bytes,
            samples_bytes,
        )
        if recording.calibration_id != profile.calibration_id:
            return _issue(
                path,
                "calibration_mismatch",
                "Recording calibration_id does not match the active calibration",
            )
        if recording.imu_profile_id != imu_profile_id:
            return _issue(
                path,
                "imu_profile_mismatch",
                "Recording IMU profile does not match the expected IMU profile",
            )
        features = extract_motion_recording_features(
            recording,
            profile,
            expected_imu_profile_id=imu_profile_id,
        )
        raw_sha256 = _raw_recording_hash(metadata_bytes, samples_bytes)
    except (OSError, MotionFeatureError, MotionRecordingError) as exc:
        return _issue(path, "invalid_recording", str(exc))
    return MotionDatasetRecording(
        path=path,
        recording=recording,
        features=features,
        raw_sha256=raw_sha256,
    )


def _catalog(
    valid: list[MotionDatasetRecording],
    issues: list[MotionDatasetIssue],
    profile: CalibrationProfile,
    imu_profile_id: str,
) -> MotionDatasetCatalog:
    recordings = tuple(
        sorted(valid, key=lambda item: (item.recording.recording_id, item.path.name))
    )
    ordered_issues = tuple(sorted(issues, key=lambda item: (item.path, item.code, item.message)))
    return MotionDatasetCatalog(
        recordings=recordings,
        issues=ordered_issues,
        fingerprint=_fingerprint(recordings, profile.calibration_id, imu_profile_id),
        calibration_id=profile.calibration_id,
        imu_profile_id=imu_profile_id,
    )


def _validate_imu_profile_id(imu_profile_id: str) -> None:
    if (
        not isinstance(imu_profile_id, str)
        or RECORDING_ID_PATTERN.fullmatch(imu_profile_id) is None
    ):
        raise MotionDatasetError(
            "imu_profile_id must use 1-64 letters, numbers, underscores, or hyphens"
        )


def _open_dataset_root(
    root_path: Path,
) -> tuple[int | None, MotionDatasetIssue | None]:
    try:
        root_stat = root_path.lstat()
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        return None, MotionDatasetIssue(
            path=root_path.name or ".",
            code="unreadable_root",
            message=f"Could not inspect motion dataset root: {exc}",
        )
    if stat.S_ISLNK(root_stat.st_mode):
        return None, MotionDatasetIssue(
            path=root_path.name or ".",
            code="symlink_root",
            message="Motion dataset root must not be a symlink",
        )
    if not stat.S_ISDIR(root_stat.st_mode):
        return None, MotionDatasetIssue(
            path=root_path.name or ".",
            code="invalid_root",
            message="Motion dataset root is not a directory",
        )

    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        if root_path.name:
            parent_fd = os.open(root_path.parent, directory_flags)
            try:
                root_fd = os.open(
                    root_path.name,
                    directory_flags,
                    dir_fd=parent_fd,
                )
            finally:
                os.close(parent_fd)
        else:
            root_fd = os.open(root_path, directory_flags)
    except OSError as exc:
        return None, MotionDatasetIssue(
            path=root_path.name or ".",
            code="unreadable_root",
            message=f"Could not safely open motion dataset root: {exc}",
        )
    ownership_transferred = False
    try:
        opened_root = os.fstat(root_fd)
        if not stat.S_ISDIR(opened_root.st_mode):
            return None, MotionDatasetIssue(
                path=root_path.name or ".",
                code="invalid_root",
                message="Motion dataset root is not a directory",
            )
        if (opened_root.st_dev, opened_root.st_ino) != (
            root_stat.st_dev,
            root_stat.st_ino,
        ):
            return None, MotionDatasetIssue(
                path=root_path.name or ".",
                code="unreadable_root",
                message="Motion dataset root changed while it was being opened",
            )
        ownership_transferred = True
        return root_fd, None
    except OSError as exc:
        return None, MotionDatasetIssue(
            path=root_path.name or ".",
            code="unreadable_root",
            message=f"Could not verify motion dataset root: {exc}",
        )
    finally:
        if not ownership_transferred:
            os.close(root_fd)


def scan_motion_recording_ids(
    root: str | Path,
    recording_ids: Sequence[str],
    profile: CalibrationProfile,
    *,
    imu_profile_id: str,
) -> MotionDatasetCatalog:
    """Load exactly the unique whole recordings selected by one dataset revision."""
    _validate_imu_profile_id(imu_profile_id)
    root_path = Path(root)
    root_fd, root_issue = _open_dataset_root(root_path)
    if root_issue is not None:
        return _catalog(
            [],
            [root_issue],
            profile,
            imu_profile_id,
        )

    valid: list[MotionDatasetRecording] = []
    issues: list[MotionDatasetIssue] = []
    seen: set[str] = set()
    try:
        for requested_id in recording_ids:
            if (
                not isinstance(requested_id, str)
                or RECORDING_ID_PATTERN.fullmatch(requested_id) is None
            ):
                issues.append(
                    MotionDatasetIssue(
                        path=str(requested_id),
                        code="invalid_recording_id",
                        message="Recording IDs must be single safe path components",
                    )
                )
                continue
            if requested_id in seen:
                issues.append(
                    MotionDatasetIssue(
                        path=requested_id,
                        code="duplicate_recording_id",
                        message="A recording cannot appear twice in one dataset revision",
                    )
                )
                continue
            seen.add(requested_id)
            if root_fd is None:
                issues.append(
                    MotionDatasetIssue(
                        path=requested_id,
                        code="missing_recording",
                        message="Requested motion recording does not exist",
                    )
                )
                continue
            try:
                os.stat(requested_id, dir_fd=root_fd, follow_symlinks=False)
            except FileNotFoundError:
                issues.append(
                    MotionDatasetIssue(
                        path=requested_id,
                        code="missing_recording",
                        message="Requested motion recording does not exist",
                    )
                )
                continue
            except OSError as exc:
                issues.append(
                    MotionDatasetIssue(
                        path=requested_id,
                        code="invalid_recording",
                        message=f"Could not inspect entry: {exc}",
                    )
                )
                continue
            result = _load_entry(
                root_fd,
                root_path,
                requested_id,
                profile,
                imu_profile_id,
            )
            if isinstance(result, MotionDatasetIssue):
                issues.append(result)
            else:
                valid.append(result)
    finally:
        if root_fd is not None:
            os.close(root_fd)
    return _catalog(valid, issues, profile, imu_profile_id)


def scan_motion_dataset(
    root: str | Path,
    profile: CalibrationProfile,
    *,
    imu_profile_id: str,
) -> MotionDatasetCatalog:
    """Load valid motion recordings while reporting every rejected entry."""
    _validate_imu_profile_id(imu_profile_id)
    root_path = Path(root)
    issues: list[MotionDatasetIssue] = []
    valid: list[MotionDatasetRecording] = []
    root_fd, root_issue = _open_dataset_root(root_path)
    if root_issue is not None:
        issues.append(root_issue)
    entries: list[str] = []
    try:
        if root_fd is not None:
            entries = sorted(os.listdir(root_fd))
    except OSError as exc:
        issues.append(
            MotionDatasetIssue(
                path=root_path.name or ".",
                code="unreadable_root",
                message=f"Could not read motion dataset root: {exc}",
            )
        )

    try:
        for entry_name in entries:
            if entry_name == ".gitkeep":
                continue
            if root_fd is None:
                issues.append(
                    MotionDatasetIssue(
                        path=entry_name,
                        code="unreadable_root",
                        message="Motion dataset root is unavailable",
                    )
                )
                continue
            result = _load_entry(
                root_fd,
                root_path,
                entry_name,
                profile,
                imu_profile_id,
            )
            if isinstance(result, MotionDatasetIssue):
                issues.append(result)
            else:
                valid.append(result)
    finally:
        if root_fd is not None:
            os.close(root_fd)

    return _catalog(valid, issues, profile, imu_profile_id)


__all__ = [
    "MotionDatasetCatalog",
    "MotionDatasetError",
    "MotionDatasetIssue",
    "MotionDatasetRecording",
    "scan_motion_dataset",
    "scan_motion_recording_ids",
]
