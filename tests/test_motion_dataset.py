from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import pytest
from motion_fixtures import TEST_CALIBRATION, TEST_IMU_PROFILE_ID, motion_recording

import asl_glove.motion_dataset as motion_dataset_module
from asl_glove.calibration import CalibrationProfile
from asl_glove.motion import MOTION_LABELS
from asl_glove.motion_dataset import scan_motion_dataset, scan_motion_recording_ids
from asl_glove.motion_recordings import save_motion_recording


def test_invalid_entries_are_reported_without_hiding_valid_recordings(tmp_path: Path) -> None:
    save_motion_recording(motion_recording(), tmp_path)
    corrupt = tmp_path / "corrupt-recording"
    corrupt.mkdir()
    (corrupt / "metadata.json").write_text("{not-json", encoding="utf-8")
    (tmp_path / "unexpected.txt").write_text("not a recording", encoding="utf-8")

    catalog = scan_motion_dataset(
        tmp_path,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )

    assert tuple(item.recording.recording_id for item in catalog.recordings) == ("milk-00",)
    assert catalog.counts == {
        "A": 0,
        "B": 0,
        "C": 0,
        "MILK": 1,
        "NEUTRAL": 0,
        "OTHER": 0,
    }
    assert catalog.calibration_id == TEST_CALIBRATION.calibration_id
    assert catalog.imu_profile_id == TEST_IMU_PROFILE_ID
    assert [(issue.path, issue.code) for issue in catalog.issues] == [
        ("corrupt-recording", "invalid_recording"),
        ("unexpected.txt", "unexpected_entry"),
    ]
    assert catalog.is_clean is False


def test_fingerprint_is_order_independent_and_bound_to_raw_v2_content(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    recordings = [
        motion_recording(
            recording_id=f"{label.lower()}-00",
            label=label,
            flex_offset=index * 70,
            motion_offset=index * 500,
            capture_id=41 + index,
        )
        for index, label in enumerate(MOTION_LABELS)
    ]
    for recording in recordings:
        save_motion_recording(recording, first)
    for recording in reversed(recordings):
        save_motion_recording(recording, second)

    original = scan_motion_dataset(
        first,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )

    assert (
        scan_motion_dataset(
            second,
            TEST_CALIBRATION,
            imu_profile_id=TEST_IMU_PROFILE_ID,
        ).fingerprint
        == original.fingerprint
    )
    samples_path = first / "milk-00" / "samples.csv"
    with samples_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        rows = list(reader)
    rows[0]["thumb"] = str(int(rows[0]["thumb"]) + 1)
    with samples_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    assert (
        scan_motion_dataset(
            first,
            TEST_CALIBRATION,
            imu_profile_id=TEST_IMU_PROFILE_ID,
        ).fingerprint
        != original.fingerprint
    )


def test_profile_mismatches_are_reported_and_excluded(tmp_path: Path) -> None:
    save_motion_recording(
        replace(motion_recording(), recording_id="wrong-cal", calibration_id="different"),
        tmp_path,
    )
    save_motion_recording(
        replace(motion_recording(), recording_id="wrong-imu", imu_profile_id="different"),
        tmp_path,
    )

    catalog = scan_motion_dataset(
        tmp_path,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )

    assert catalog.recordings == ()
    assert [(issue.path, issue.code) for issue in catalog.issues] == [
        ("wrong-cal", "calibration_mismatch"),
        ("wrong-imu", "imu_profile_mismatch"),
    ]


def test_empty_fingerprint_is_bound_to_both_profile_ids(tmp_path: Path) -> None:
    first = scan_motion_dataset(
        tmp_path,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )
    changed_calibration = CalibrationProfile.from_references(
        straight=(200, 900, 1000, 1700, 1800),
        bent=(1200, 100, 2000, 700, 2800),
    )
    second = scan_motion_dataset(
        tmp_path,
        changed_calibration,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )
    third = scan_motion_dataset(
        tmp_path,
        TEST_CALIBRATION,
        imu_profile_id="lsm6ds0-0x6a-500dps-2g",
    )

    assert len({first.fingerprint, second.fingerprint, third.fingerprint}) == 3


def test_selective_scan_uses_exact_unique_safe_whole_recording_ids(tmp_path: Path) -> None:
    save_motion_recording(motion_recording(recording_id="milk-00"), tmp_path)
    save_motion_recording(
        motion_recording(recording_id="other-00", label="OTHER", capture_id=42),
        tmp_path,
    )

    selected = scan_motion_recording_ids(
        tmp_path,
        ("milk-00",),
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )
    invalid = scan_motion_recording_ids(
        tmp_path,
        ("milk-00", "milk-00", "missing", "../unsafe"),
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )

    assert tuple(item.recording.recording_id for item in selected.recordings) == ("milk-00",)
    assert selected.is_clean
    assert [(issue.path, issue.code) for issue in invalid.issues] == [
        ("../unsafe", "invalid_recording_id"),
        ("milk-00", "duplicate_recording_id"),
        ("missing", "missing_recording"),
    ]
    assert tuple(item.recording.recording_id for item in invalid.recordings) == ("milk-00",)


def test_selective_scan_fingerprint_is_deterministic_for_requested_set(tmp_path: Path) -> None:
    for index, label in enumerate(("MILK", "OTHER")):
        save_motion_recording(
            motion_recording(
                recording_id=f"{label.lower()}-00",
                label=label,
                capture_id=41 + index,
            ),
            tmp_path,
        )

    forward = scan_motion_recording_ids(
        tmp_path,
        ("milk-00", "other-00"),
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )
    reverse = scan_motion_recording_ids(
        tmp_path,
        ("other-00", "milk-00"),
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )

    assert forward.fingerprint == reverse.fingerprint


def test_scan_rejects_symlinked_dataset_root(tmp_path: Path) -> None:
    real_root = tmp_path / "real"
    save_motion_recording(motion_recording(), real_root)
    linked_root = tmp_path / "linked"
    linked_root.symlink_to(real_root, target_is_directory=True)

    catalog = scan_motion_dataset(
        linked_root,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )

    assert catalog.recordings == ()
    assert [(issue.path, issue.code) for issue in catalog.issues] == [("linked", "symlink_root")]


@pytest.mark.parametrize("filename", ["metadata.json", "samples.csv"])
def test_scan_rejects_symlinked_raw_recording_files(
    tmp_path: Path,
    filename: str,
) -> None:
    saved = save_motion_recording(motion_recording(), tmp_path / "recordings")
    raw_path = saved / filename
    external = tmp_path / f"external-{filename}"
    external.write_bytes(raw_path.read_bytes())
    raw_path.unlink()
    raw_path.symlink_to(external)

    catalog = scan_motion_dataset(
        tmp_path / "recordings",
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )

    assert catalog.recordings == ()
    assert [(issue.path, issue.code) for issue in catalog.issues] == [("milk-00", "symlink")]


def test_scan_parses_and_hashes_the_same_single_raw_file_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stable_root = tmp_path / "stable"
    race_root = tmp_path / "race"
    replacement_root = tmp_path / "replacement"
    original = motion_recording()
    replacement = motion_recording(flex_offset=50)
    save_motion_recording(original, stable_root)
    save_motion_recording(original, race_root)
    replacement_path = save_motion_recording(replacement, replacement_root)
    expected = scan_motion_dataset(
        stable_root,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )
    replacement_samples = (replacement_path / "samples.csv").read_bytes()
    original_read = motion_dataset_module.read_motion_recording_bytes
    calls = 0

    def replace_files_after_read(recording_fd: int) -> tuple[bytes, bytes]:
        nonlocal calls
        calls += 1
        raw = original_read(recording_fd)
        (race_root / "milk-00" / "samples.csv").write_bytes(replacement_samples)
        return raw

    monkeypatch.setattr(
        motion_dataset_module,
        "read_motion_recording_bytes",
        replace_files_after_read,
    )

    raced = scan_motion_dataset(
        race_root,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )

    assert calls == 1
    assert raced.is_clean
    assert raced.fingerprint == expected.fingerprint
    assert raced.recordings[0].raw_sha256 == expected.recordings[0].raw_sha256
    assert raced.recordings[0].features == expected.recordings[0].features
    assert (race_root / "milk-00" / "samples.csv").read_bytes() == replacement_samples


def test_root_fstat_failure_closes_every_opened_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_open = motion_dataset_module.os.open
    real_close = motion_dataset_module.os.close
    opened: list[int] = []
    closed: list[int] = []

    def tracking_open(*args: object, **kwargs: object) -> int:
        descriptor = real_open(*args, **kwargs)
        opened.append(descriptor)
        return descriptor

    def tracking_close(descriptor: int) -> None:
        closed.append(descriptor)
        real_close(descriptor)

    monkeypatch.setattr(motion_dataset_module.os, "open", tracking_open)
    monkeypatch.setattr(motion_dataset_module.os, "close", tracking_close)
    monkeypatch.setattr(
        motion_dataset_module.os,
        "fstat",
        lambda descriptor: (_ for _ in ()).throw(OSError("forced fstat failure")),
    )

    catalog = scan_motion_dataset(
        tmp_path,
        TEST_CALIBRATION,
        imu_profile_id=TEST_IMU_PROFILE_ID,
    )

    assert [(issue.code, issue.message) for issue in catalog.issues] == [
        ("unreadable_root", "Could not verify motion dataset root: forced fstat failure")
    ]
    assert opened
    assert sorted(opened) == sorted(closed)
