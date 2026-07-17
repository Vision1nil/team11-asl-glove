import csv
import ctypes
import errno
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

import asl_glove.filesystem as filesystem_module
import asl_glove.recordings as recordings_module
from asl_glove.protocol import SensorPacket
from asl_glove.recordings import (
    CSV_FIELDS,
    RECORDING_SCHEMA_VERSION,
    Recording,
    RecordingError,
    load_recording,
    save_recording,
)

V1_RECORDING_FIXTURE = Path(__file__).parent / "fixtures" / "v1_recording"


def packet(sequence: int, timestamp_ms: int, offset: int = 0, *, boot_id: int = 7) -> SensorPacket:
    return SensorPacket(
        schema_version=1,
        boot_id=boot_id,
        sequence=sequence,
        timestamp_ms=timestamp_ms,
        flex=(100 + offset, 200 + offset, 300 + offset, 400 + offset, 500 + offset),
    )


def recording(
    recording_id: str = "rec-001",
    *,
    session_id: str = "session-a",
) -> Recording:
    return Recording(
        recording_id=recording_id,
        session_id=session_id,
        label="hello",
        calibration_id="calibration-1234",
        started_at=datetime(2026, 7, 16, 20, 0, tzinfo=UTC),
        packets=(packet(10, 100), packet(11, 120, 1), packet(12, 140, 2)),
    )


def test_golden_v1_recording_fixture_round_trips_without_migration(tmp_path: Path) -> None:
    fixture = load_recording(V1_RECORDING_FIXTURE)
    source_csv = V1_RECORDING_FIXTURE / "samples.csv"
    source_metadata = V1_RECORDING_FIXTURE / "metadata.json"
    csv_header = source_csv.read_text(encoding="utf-8").splitlines()[0]

    assert csv_header == "boot_id,sequence,timestamp_ms,thumb,index,middle,ring,pinky"
    assert csv_header == ",".join(CSV_FIELDS)
    assert fixture.recording_id == "v1_recording"
    assert fixture.session_id == "session-golden"
    assert fixture.label == "A"
    assert fixture.calibration_id == "85500886ceb222ed"
    assert fixture.started_at == datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
    assert len(fixture.packets) == 30
    assert fixture.packets[0] == SensorPacket(
        schema_version=1,
        boot_id=305419896,
        sequence=100,
        timestamp_ms=10000,
        flex=(1000, 2000, 3000, 4000, 500),
    )
    assert fixture.packets[-1].sequence == 129
    assert fixture.packets[-1].timestamp_ms == 12900

    saved_path = save_recording(fixture, tmp_path)

    assert load_recording(saved_path) == fixture
    assert (saved_path / "metadata.json").read_bytes() == source_metadata.read_bytes()
    assert (saved_path / "samples.csv").read_bytes() == source_csv.read_bytes()


def test_save_writes_sidecar_metadata_and_unmodified_raw_csv(tmp_path: Path) -> None:
    saved_path = save_recording(recording(), tmp_path)

    metadata = json.loads((saved_path / "metadata.json").read_text(encoding="utf-8"))
    with (saved_path / "samples.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert saved_path == tmp_path / "rec-001"
    assert metadata == {
        "recording_schema_version": RECORDING_SCHEMA_VERSION,
        "recording_id": "rec-001",
        "session_id": "session-a",
        "label": "hello",
        "calibration_id": "calibration-1234",
        "started_at": "2026-07-16T20:00:00+00:00",
        "sample_count": 3,
        "boot_id": 7,
        "first_sequence": 10,
        "last_sequence": 12,
        "duration_ms": 40,
        "channels": ["thumb", "index", "middle", "ring", "pinky"],
    }
    assert rows[0] == {
        "boot_id": "7",
        "sequence": "10",
        "timestamp_ms": "100",
        "thumb": "100",
        "index": "200",
        "middle": "300",
        "ring": "400",
        "pinky": "500",
    }
    assert rows[-1]["pinky"] == "502"


def test_existing_recording_is_never_overwritten(tmp_path: Path) -> None:
    saved_path = save_recording(recording(), tmp_path)
    original = (saved_path / "samples.csv").read_bytes()

    with pytest.raises(FileExistsError):
        save_recording(recording(), tmp_path)

    assert (saved_path / "samples.csv").read_bytes() == original


@pytest.mark.parametrize("recording_id", ["../escape", "two words", "/absolute", ""])
def test_recording_identifier_cannot_escape_its_root(recording_id: str, tmp_path: Path) -> None:
    with pytest.raises(RecordingError, match="recording_id"):
        save_recording(recording(recording_id), tmp_path)


@pytest.mark.parametrize(
    "session_id",
    ["../escape", "two words", "/absolute", "", "x" * 65],
)
def test_session_identifier_uses_the_same_safe_contract(session_id: str) -> None:
    with pytest.raises(RecordingError, match=r"session_id.*1-64"):
        recording(session_id=session_id)


def test_load_round_trip_preserves_recording(tmp_path: Path) -> None:
    path = save_recording(recording(), tmp_path)

    assert load_recording(path) == recording()


def test_recording_requires_nonempty_session_label_and_packets() -> None:
    base = recording()

    with pytest.raises(RecordingError, match="session_id"):
        Recording(
            recording_id=base.recording_id,
            session_id=" ",
            label=base.label,
            calibration_id=base.calibration_id,
            started_at=base.started_at,
            packets=base.packets,
        )
    with pytest.raises(RecordingError, match="label"):
        Recording(
            recording_id=base.recording_id,
            session_id=base.session_id,
            label="",
            calibration_id=base.calibration_id,
            started_at=base.started_at,
            packets=base.packets,
        )
    with pytest.raises(RecordingError, match="at least one packet"):
        Recording(
            recording_id=base.recording_id,
            session_id=base.session_id,
            label=base.label,
            calibration_id=base.calibration_id,
            started_at=base.started_at,
            packets=(),
        )


def test_packets_must_remain_in_capture_order() -> None:
    base = recording()

    with pytest.raises(RecordingError, match="strictly increasing"):
        Recording(
            recording_id=base.recording_id,
            session_id=base.session_id,
            label=base.label,
            calibration_id=base.calibration_id,
            started_at=base.started_at,
            packets=(packet(10, 100), packet(9, 120)),
        )


def test_recording_cannot_span_an_esp32_reboot() -> None:
    base = recording()

    with pytest.raises(RecordingError, match="boot_id"):
        Recording(
            recording_id=base.recording_id,
            session_id=base.session_id,
            label=base.label,
            calibration_id=base.calibration_id,
            started_at=base.started_at,
            packets=(packet(10, 100, boot_id=7), packet(11, 120, boot_id=8)),
        )


def test_load_detects_metadata_sample_count_tampering(tmp_path: Path) -> None:
    path = save_recording(recording(), tmp_path)
    metadata_path = path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["sample_count"] = 999
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(RecordingError, match="sample_count"):
        load_recording(path)


@pytest.mark.parametrize(
    ("filename", "message"),
    [("metadata.json", "metadata"), ("samples.csv", "samples")],
)
def test_load_wraps_invalid_utf8_as_an_actionable_recording_error(
    tmp_path: Path,
    filename: str,
    message: str,
) -> None:
    path = save_recording(recording(), tmp_path)
    (path / filename).write_bytes(b"\xff\xfe\xfd")

    with pytest.raises(RecordingError, match=rf"recording {message}"):
        load_recording(path)


def test_load_wraps_csv_parser_errors_as_an_actionable_recording_error(
    tmp_path: Path,
) -> None:
    path = save_recording(recording(), tmp_path)
    samples_path = path / "samples.csv"
    with samples_path.open("a", encoding="utf-8") as handle:
        handle.write("7,13,160," + "9" * 256 + ",200,300,400,500\n")

    previous_limit = csv.field_size_limit()
    try:
        csv.field_size_limit(64)
        with pytest.raises(RecordingError, match="recording samples"):
            load_recording(path)
    finally:
        csv.field_size_limit(previous_limit)


def test_load_rejects_a_csv_row_with_an_extra_cell(tmp_path: Path) -> None:
    path = save_recording(recording(), tmp_path)
    samples_path = path / "samples.csv"
    lines = samples_path.read_text(encoding="utf-8").splitlines()
    lines[1] += ",unexpected-extra-cell"
    samples_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(RecordingError, match="unexpected extra columns"):
        load_recording(path)


def test_save_validates_staging_before_same_filesystem_atomic_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    real_load = recordings_module.load_recording
    real_publish = recordings_module._atomic_publish_directory

    def tracking_load(path: str | Path) -> Recording:
        staging_recording = Path(path)
        assert staging_recording.parent.parent == tmp_path
        assert staging_recording.parent.name.startswith(".rec-001-")
        assert (staging_recording / "metadata.json").is_file()
        assert (staging_recording / "samples.csv").is_file()
        events.append("validated")
        return real_load(staging_recording)

    def tracking_publish(source: Path, destination: Path) -> None:
        source_path = Path(source)
        destination_path = Path(destination)
        assert source_path.parent.parent == tmp_path
        assert destination_path == tmp_path / "rec-001"
        assert source_path.stat().st_dev == tmp_path.stat().st_dev
        assert events == ["validated"]
        events.append("published")
        real_publish(source, destination)

    monkeypatch.setattr(recordings_module, "load_recording", tracking_load)
    monkeypatch.setattr(recordings_module, "_atomic_publish_directory", tracking_publish)

    result = save_recording(recording(), tmp_path)

    assert result == tmp_path / "rec-001"
    assert events == ["validated", "published"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["rec-001"]


def test_atomic_publication_never_clobbers_a_destination_created_during_the_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_publish = recordings_module._atomic_publish_directory

    def create_destination_then_publish(source: Path, destination: Path) -> None:
        destination.mkdir()
        (destination / "external-marker.txt").write_text("do not replace", encoding="utf-8")
        real_publish(source, destination)

    monkeypatch.setattr(
        recordings_module,
        "_atomic_publish_directory",
        create_destination_then_publish,
    )

    with pytest.raises(FileExistsError):
        save_recording(recording(), tmp_path)

    destination = tmp_path / "rec-001"
    assert (destination / "external-marker.txt").read_text(encoding="utf-8") == "do not replace"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["rec-001"]


@pytest.mark.parametrize(
    ("platform", "symbol", "expected_args", "expected_argtypes"),
    [
        (
            "darwin",
            "renamex_np",
            (b"/tmp/staged", b"/tmp/published", 0x4),
            [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint],
        ),
        (
            "linux",
            "renameat2",
            (-100, b"/tmp/staged", -100, b"/tmp/published", 0x1),
            [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint],
        ),
    ],
)
def test_atomic_publication_uses_platform_no_clobber_rename(
    platform: str,
    symbol: str,
    expected_args: tuple[object, ...],
    expected_argtypes: list[object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeNativeFunction:
        argtypes: list[object] | None = None
        restype: object | None = None

        def __init__(self) -> None:
            self.calls: list[tuple[object, ...]] = []

        def __call__(self, *args: object) -> int:
            self.calls.append(args)
            return 0

    native = FakeNativeFunction()
    libc = type("FakeLibc", (), {symbol: native})()
    load_calls: list[tuple[object, bool]] = []

    def load_libc(name: object, *, use_errno: bool) -> object:
        load_calls.append((name, use_errno))
        return libc

    monkeypatch.setattr(filesystem_module.sys, "platform", platform)
    monkeypatch.setattr(filesystem_module.ctypes, "CDLL", load_libc)

    filesystem_module.atomic_publish_directory(
        Path("/tmp/staged"),
        Path("/tmp/published"),
    )

    assert load_calls == [(None, True)]
    assert native.calls == [expected_args]
    assert native.argtypes == expected_argtypes
    assert native.restype is ctypes.c_int


def test_atomic_publication_converts_native_errno_and_rejects_unsupported_platforms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingNativeFunction:
        argtypes: list[object] | None = None
        restype: object | None = None

        def __call__(self, *args: object) -> int:
            return -1

    libc = type("FakeLibc", (), {"renameat2": FailingNativeFunction()})()
    monkeypatch.setattr(filesystem_module.sys, "platform", "linux")
    monkeypatch.setattr(filesystem_module.ctypes, "CDLL", lambda *args, **kwargs: libc)
    monkeypatch.setattr(filesystem_module.ctypes, "get_errno", lambda: errno.EEXIST)

    with pytest.raises(FileExistsError) as conflict:
        filesystem_module.atomic_publish_directory(Path("source"), Path("destination"))
    assert conflict.value.errno == errno.EEXIST

    monkeypatch.setattr(filesystem_module.sys, "platform", "win32")
    with pytest.raises(OSError) as unsupported:
        filesystem_module.atomic_publish_directory(Path("source"), Path("destination"))
    assert unsupported.value.errno == errno.ENOSYS

    monkeypatch.setattr(filesystem_module.sys, "platform", "linux")
    monkeypatch.setattr(filesystem_module.ctypes, "CDLL", lambda *args, **kwargs: object())
    with pytest.raises(OSError) as missing_symbol:
        filesystem_module.atomic_publish_directory(Path("source"), Path("destination"))
    assert missing_symbol.value.errno == errno.ENOSYS


def test_write_failure_leaves_no_visible_recording_or_staging_debris(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_dump(*args: object, **kwargs: object) -> None:
        raise OSError("disk write failed")

    monkeypatch.setattr(recordings_module.json, "dump", fail_dump)

    with pytest.raises(OSError, match="disk write failed"):
        save_recording(recording(), tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_cleanup_failure_is_explicit_and_never_leaves_a_partial_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_cleanup = recordings_module.tempfile.TemporaryDirectory.cleanup

    def cleanup_then_fail(directory: object) -> None:
        real_cleanup(directory)  # type: ignore[arg-type]
        raise OSError("staging cleanup failed")

    monkeypatch.setattr(
        recordings_module.tempfile.TemporaryDirectory,
        "cleanup",
        cleanup_then_fail,
    )

    with pytest.raises(OSError, match="staging cleanup failed"):
        save_recording(recording(), tmp_path)

    destination = tmp_path / "rec-001"
    assert load_recording(destination) == recording()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["rec-001"]


def test_cleanup_failure_preserves_a_primary_write_failure_as_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_cleanup = recordings_module.tempfile.TemporaryDirectory.cleanup

    def fail_dump(*args: object, **kwargs: object) -> None:
        raise OSError("primary disk write failed")

    def cleanup_then_fail(directory: object) -> None:
        real_cleanup(directory)  # type: ignore[arg-type]
        raise OSError("secondary staging cleanup failed")

    monkeypatch.setattr(recordings_module.json, "dump", fail_dump)
    monkeypatch.setattr(
        recordings_module.tempfile.TemporaryDirectory,
        "cleanup",
        cleanup_then_fail,
    )

    with pytest.raises(OSError, match="secondary staging cleanup failed") as cleanup_error:
        save_recording(recording(), tmp_path)

    assert isinstance(cleanup_error.value.__context__, OSError)
    assert "primary disk write failed" in str(cleanup_error.value.__context__)
    assert list(tmp_path.iterdir()) == []


def test_validation_failure_leaves_no_visible_recording_or_staging_debris(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_validation(path: str | Path) -> Recording:
        raise RecordingError("staged recording failed validation")

    monkeypatch.setattr(recordings_module, "load_recording", fail_validation)

    with pytest.raises(RecordingError, match="failed validation"):
        save_recording(recording(), tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_failed_second_save_keeps_existing_destination_and_cleans_staging(
    tmp_path: Path,
) -> None:
    destination = save_recording(recording(), tmp_path)
    original_files = {
        path.name: path.read_bytes() for path in destination.iterdir() if path.is_file()
    }

    with pytest.raises(FileExistsError):
        save_recording(recording(), tmp_path)

    assert {
        path.name: path.read_bytes() for path in destination.iterdir() if path.is_file()
    } == original_files
    assert sorted(path.name for path in tmp_path.iterdir()) == ["rec-001"]
