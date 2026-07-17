import csv
import json
import shutil
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from pathlib import Path

import pytest
from legacy_runtime_fixtures import build_legacy_runtime, load_legacy_expectations

import asl_glove.dataset as dataset_module
from asl_glove.dataset import DatasetCatalogError, scan_dataset
from asl_glove.features import FEATURE_NAMES, LEAN_FULL_RANGE_ADC_PROFILE, FeatureError
from asl_glove.protocol import SensorPacket
from asl_glove.recordings import Recording, save_recording

V1_RECORDING_FIXTURE = Path(__file__).parent / "fixtures" / "v1_recording"


def make_recording(
    recording_id: str,
    label: str,
    *,
    offset: int = 0,
    sample_count: int = 30,
    calibration_id: str | None = None,
) -> Recording:
    packets = tuple(
        SensorPacket(
            schema_version=1,
            boot_id=7,
            sequence=index,
            timestamp_ms=index * 100,
            flex=tuple(500 + channel * 300 + offset + index for channel in range(5)),
        )
        for index in range(sample_count)
    )
    return Recording(
        recording_id=recording_id,
        session_id="session-001",
        label=label,
        calibration_id=calibration_id or LEAN_FULL_RANGE_ADC_PROFILE.calibration_id,
        started_at=datetime(2026, 7, 16, 20, 0, tzinfo=UTC),
        packets=packets,
    )


def save(root: Path, recording_id: str, label: str, **kwargs: object) -> Path:
    return save_recording(make_recording(recording_id, label, **kwargs), root)


def test_golden_v1_recording_freezes_the_semantic_dataset_fingerprint(
    tmp_path: Path,
) -> None:
    shutil.copytree(V1_RECORDING_FIXTURE, tmp_path / "v1_recording")

    catalog = scan_dataset(tmp_path)

    assert catalog.is_clean is True
    assert catalog.counts == {"A": 1, "B": 0, "C": 0}
    assert catalog.fingerprint == "f76e7c0247bbcba70a0aa69622d90775cf54c46435985e7af00ac1986219596e"


def test_empty_and_missing_roots_have_stable_zero_counts_and_fingerprint(tmp_path: Path) -> None:
    missing = scan_dataset(tmp_path / "missing")
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    (empty_root / ".gitkeep").touch()
    empty = scan_dataset(empty_root)

    assert missing.recordings == ()
    assert missing.issues == ()
    assert missing.counts == {"A": 0, "B": 0, "C": 0}
    assert empty.counts == {"A": 0, "B": 0, "C": 0}
    assert missing.fingerprint == empty.fingerprint


def test_valid_recordings_are_ordered_and_counts_do_not_leak_mutable_state(
    tmp_path: Path,
) -> None:
    save(tmp_path, "rec-c", "C", offset=30)
    save(tmp_path, "rec-a", "A", offset=10)
    save(tmp_path, "rec-b", "B", offset=20)

    catalog = scan_dataset(tmp_path)

    assert tuple(item.recording.recording_id for item in catalog.recordings) == (
        "rec-a",
        "rec-b",
        "rec-c",
    )
    assert tuple(item.features.label for item in catalog.recordings) == ("A", "B", "C")
    assert catalog.counts == {"A": 1, "B": 1, "C": 1}
    exposed_counts = catalog.counts
    exposed_counts["A"] = 999
    assert catalog.counts == {"A": 1, "B": 1, "C": 1}
    with pytest.raises(FrozenInstanceError):
        catalog.fingerprint = "changed"  # type: ignore[misc]


def test_invalid_entries_are_visible_ordered_issues_and_excluded_from_counts(
    tmp_path: Path,
) -> None:
    save(tmp_path, "rec-valid", "A")
    save(tmp_path, "rec-unknown", "D")
    save(
        tmp_path,
        "rec-calibration",
        "B",
        calibration_id="different-calibration",
    )
    save(tmp_path, "rec-short", "C", sample_count=29)
    corrupt = tmp_path / "rec-corrupt"
    corrupt.mkdir()
    (corrupt / "metadata.json").write_text("{not-json", encoding="utf-8")
    symlink = tmp_path / "rec-symlink"
    symlink.symlink_to(tmp_path / "rec-valid", target_is_directory=True)
    (tmp_path / "unexpected.txt").write_text("not a recording", encoding="utf-8")

    catalog = scan_dataset(tmp_path)

    assert catalog.counts == {"A": 1, "B": 0, "C": 0}
    assert tuple(issue.path for issue in catalog.issues) == tuple(
        sorted(issue.path for issue in catalog.issues)
    )
    assert {issue.code for issue in catalog.issues} == {
        "calibration_mismatch",
        "invalid_recording",
        "sample_count",
        "symlink",
        "unexpected_entry",
        "unknown_label",
    }
    assert catalog.is_clean is False
    with pytest.raises(DatasetCatalogError, match=r"6 dataset issue"):
        catalog.require_clean()


def test_feature_failures_are_reported_instead_of_silently_skipped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save(tmp_path, "rec-a", "A")

    def fail_features(*args: object, **kwargs: object) -> object:
        raise FeatureError("feature extraction failed")

    monkeypatch.setattr(dataset_module, "extract_recording_features", fail_features)

    catalog = scan_dataset(tmp_path)

    assert catalog.recordings == ()
    assert catalog.counts == {"A": 0, "B": 0, "C": 0}
    assert [(issue.code, issue.path) for issue in catalog.issues] == [("feature_error", "rec-a")]


def test_schema_and_unreadable_recordings_are_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    schema_path = save(tmp_path, "rec-schema", "A")
    metadata_path = schema_path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["recording_schema_version"] = 999
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    save(tmp_path, "rec-unreadable", "B")
    real_load = dataset_module.load_recording

    def sometimes_unreadable(path: str | Path) -> Recording:
        if Path(path).name == "rec-unreadable":
            raise PermissionError("permission denied")
        return real_load(path)

    monkeypatch.setattr(dataset_module, "load_recording", sometimes_unreadable)

    catalog = scan_dataset(tmp_path)

    assert catalog.counts == {"A": 0, "B": 0, "C": 0}
    assert [(issue.path, issue.code) for issue in catalog.issues] == [
        ("rec-schema", "invalid_recording"),
        ("rec-unreadable", "invalid_recording"),
    ]


def test_invalid_text_and_csv_are_deterministic_issues_without_stopping_the_scan(
    tmp_path: Path,
) -> None:
    save(tmp_path, "rec-valid", "A")
    bad_metadata = save(tmp_path, "rec-bad-metadata", "B")
    (bad_metadata / "metadata.json").write_bytes(b"\xff\xfe")
    bad_samples = save(tmp_path, "rec-bad-samples", "C")
    (bad_samples / "samples.csv").write_bytes(b"\xff\xfe")
    bad_csv = save(tmp_path, "rec-bad-csv", "B")
    with (bad_csv / "samples.csv").open("a", encoding="utf-8") as handle:
        handle.write("7,30,3000," + "9" * 256 + ",200,300,400,500\n")

    previous_limit = csv.field_size_limit()
    try:
        csv.field_size_limit(64)
        first = scan_dataset(tmp_path)
        second = scan_dataset(tmp_path)
    finally:
        csv.field_size_limit(previous_limit)

    assert first == second
    assert first.counts == {"A": 1, "B": 0, "C": 0}
    assert [(issue.path, issue.code) for issue in first.issues] == [
        ("rec-bad-csv", "invalid_recording"),
        ("rec-bad-metadata", "invalid_recording"),
        ("rec-bad-samples", "invalid_recording"),
    ]


def test_extra_csv_cell_is_an_invalid_recording_without_stopping_the_scan(
    tmp_path: Path,
) -> None:
    save(tmp_path, "rec-valid", "A")
    bad = save(tmp_path, "rec-extra-cell", "B")
    samples_path = bad / "samples.csv"
    lines = samples_path.read_text(encoding="utf-8").splitlines()
    lines[1] += ",unexpected-extra-cell"
    samples_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    catalog = scan_dataset(tmp_path)

    assert catalog.counts == {"A": 1, "B": 0, "C": 0}
    assert [(issue.path, issue.code) for issue in catalog.issues] == [
        ("rec-extra-cell", "invalid_recording")
    ]


def test_fingerprint_is_semantic_order_independent_and_changes_with_valid_raw_data(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    save(first, "rec-a", "A", offset=10)
    save(first, "rec-b", "B", offset=20)
    save(second, "rec-b", "B", offset=20)
    save(second, "rec-a", "A", offset=10)

    original = scan_dataset(first).fingerprint

    assert scan_dataset(second).fingerprint == original

    samples_path = first / "rec-a" / "samples.csv"
    with samples_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        rows = list(reader)
    rows[0]["thumb"] = str(int(rows[0]["thumb"]) + 1)
    with samples_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    changed = scan_dataset(first).fingerprint
    assert changed != original

    save(first, "rec-c", "C", offset=30)
    added = scan_dataset(first).fingerprint
    assert added != changed

    shutil.rmtree(first / "rec-c")
    assert scan_dataset(first).fingerprint == changed


def test_legacy_runtime_pins_all_recording_fingerprint_and_feature_contract(
    tmp_path: Path,
) -> None:
    runtime = build_legacy_runtime(tmp_path / "legacy-runtime")
    expected = load_legacy_expectations()
    catalog = scan_dataset(runtime.recording_root)

    assert catalog.fingerprint == expected["fingerprints"]["all_recordings"]
    assert list(FEATURE_NAMES) == expected["feature_names"]
    assert len(FEATURE_NAMES) == expected["feature_count"] == 10

    features_by_id = {
        item.recording.recording_id: item.features.values for item in catalog.recordings
    }
    for recording_id, expected_values in expected["feature_values"].items():
        assert features_by_id[recording_id] == pytest.approx(expected_values, rel=0, abs=1e-15)


def test_scoped_scanner_loads_exact_ids_with_compatible_deterministic_fingerprint(
    tmp_path: Path,
) -> None:
    save(tmp_path, "rec-c", "C", offset=30)
    save(tmp_path, "rec-a", "A", offset=10)
    save(tmp_path, "rec-b", "B", offset=20)

    full = scan_dataset(tmp_path)
    selected_all = dataset_module.scan_recording_ids(
        tmp_path,
        ("rec-c", "rec-a", "rec-b"),
    )
    selected_subset = dataset_module.scan_recording_ids(tmp_path, ("rec-c", "rec-a"))

    assert selected_all == full
    assert tuple(item.recording.recording_id for item in selected_subset.recordings) == (
        "rec-a",
        "rec-c",
    )
    assert selected_subset.counts == {"A": 1, "B": 0, "C": 1}

    original_subset_fingerprint = selected_subset.fingerprint
    save(tmp_path, "rec-unrelated", "B", offset=90)

    assert (
        dataset_module.scan_recording_ids(tmp_path, ("rec-a", "rec-c")).fingerprint
        == original_subset_fingerprint
    )


def test_scoped_scanner_rejects_duplicate_unsafe_missing_and_symlink_ids(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "recordings"
    save(data_root, "rec-a", "A")
    save(tmp_path, "rec-outside", "B")
    (data_root / "rec-link").symlink_to(
        data_root / "rec-a",
        target_is_directory=True,
    )

    catalog = dataset_module.scan_recording_ids(
        data_root,
        (
            "rec-a",
            "rec-a",
            "../rec-outside",
            "/absolute-recording",
            "rec-missing",
            "rec-link",
        ),
    )

    assert tuple(item.recording.recording_id for item in catalog.recordings) == ("rec-a",)
    assert [(issue.path, issue.code) for issue in catalog.issues] == sorted(
        [
            ("../rec-outside", "invalid_recording_id"),
            ("/absolute-recording", "invalid_recording_id"),
            ("rec-a", "duplicate_recording_id"),
            ("rec-link", "symlink"),
            ("rec-missing", "missing_recording"),
        ]
    )


def test_scoped_scanner_reports_each_referenced_recording_validation_failure(
    tmp_path: Path,
) -> None:
    save(tmp_path, "rec-valid", "A")
    save(tmp_path, "rec-unknown", "D")
    save(
        tmp_path,
        "rec-calibration",
        "B",
        calibration_id="different-calibration",
    )
    save(tmp_path, "rec-short", "C", sample_count=29)
    corrupt = tmp_path / "rec-corrupt"
    corrupt.mkdir()
    (corrupt / "metadata.json").write_text("{not-json", encoding="utf-8")

    requested = (
        "rec-short",
        "rec-valid",
        "rec-corrupt",
        "rec-unknown",
        "rec-calibration",
    )
    first = dataset_module.scan_recording_ids(tmp_path, requested)
    second = dataset_module.scan_recording_ids(tmp_path, tuple(reversed(requested)))

    assert first == second
    assert tuple(item.recording.recording_id for item in first.recordings) == ("rec-valid",)
    assert [(issue.path, issue.code) for issue in first.issues] == [
        ("rec-calibration", "calibration_mismatch"),
        ("rec-corrupt", "invalid_recording"),
        ("rec-short", "sample_count"),
        ("rec-unknown", "unknown_label"),
    ]
