from __future__ import annotations

import csv
from pathlib import Path

from motion_fixtures import motion_recording

from asl_glove.motion import MOTION_LABELS
from asl_glove.motion_dataset import scan_motion_dataset
from asl_glove.motion_recordings import save_motion_recording


def test_invalid_entries_are_reported_without_hiding_valid_recordings(tmp_path: Path) -> None:
    save_motion_recording(motion_recording(), tmp_path)
    corrupt = tmp_path / "corrupt-recording"
    corrupt.mkdir()
    (corrupt / "metadata.json").write_text("{not-json", encoding="utf-8")
    (tmp_path / "unexpected.txt").write_text("not a recording", encoding="utf-8")

    catalog = scan_motion_dataset(tmp_path)

    assert tuple(item.recording.recording_id for item in catalog.recordings) == ("milk-00",)
    assert catalog.counts == {"MILK": 1, "NEUTRAL": 0, "OTHER": 0}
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
            flex_offset=index * 500,
            motion_offset=index * 500,
            capture_id=41 + index,
        )
        for index, label in enumerate(MOTION_LABELS)
    ]
    for recording in recordings:
        save_motion_recording(recording, first)
    for recording in reversed(recordings):
        save_motion_recording(recording, second)

    original = scan_motion_dataset(first)

    assert scan_motion_dataset(second).fingerprint == original.fingerprint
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

    assert scan_motion_dataset(first).fingerprint != original.fingerprint
