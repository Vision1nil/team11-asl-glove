from __future__ import annotations

import hashlib
import io
import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pytest
from legacy_runtime_fixtures import (
    build_legacy_runtime,
    load_legacy_expectations,
    mutate_referenced_recording,
    remove_referenced_recording,
)
from sklearn.ensemble import RandomForestClassifier

import asl_glove.model_artifacts as artifacts_module
from asl_glove.dataset import DatasetCatalog, DatasetIssue, scan_dataset
from asl_glove.features import FEATURE_NAMES, LEAN_FULL_RANGE_ADC_PROFILE
from asl_glove.lean import ALLOWED_LABELS, REQUIRED_SAMPLES
from asl_glove.model_artifacts import (
    MODEL_ARTIFACT_SCHEMA_VERSION,
    ModelActivationGate,
    ModelArtifactError,
    inspect_current_model,
    load_current_model,
    publish_model,
)
from asl_glove.modeling import (
    PREDICTION_CONFIDENCE_THRESHOLD,
    TrainingResult,
    predict_window,
    train_model,
)
from asl_glove.protocol import SensorPacket
from asl_glove.recordings import Recording, save_recording


def packets(offset: int) -> tuple[SensorPacket, ...]:
    return tuple(
        SensorPacket(
            schema_version=1,
            boot_id=9,
            sequence=index,
            timestamp_ms=index * 100,
            flex=tuple(250 + channel * 250 + offset + index for channel in range(5)),
        )
        for index in range(REQUIRED_SAMPLES)
    )


@pytest.fixture(scope="module")
def trained(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[DatasetCatalog, TrainingResult]:
    root = tmp_path_factory.mktemp("artifact-dataset")
    offsets = {"A": 0, "B": 900, "C": 1800}
    for label in ALLOWED_LABELS:
        for index in range(5):
            save_recording(
                Recording(
                    recording_id=f"{label.lower()}-{index:02d}",
                    session_id=f"session-{label.lower()}",
                    label=label,
                    calibration_id=LEAN_FULL_RANGE_ADC_PROFILE.calibration_id,
                    started_at=datetime(2026, 7, 16, 20, index, tzinfo=UTC),
                    packets=packets(offsets[label] + index * 5),
                ),
                root,
            )
    catalog = scan_dataset(root)
    return catalog, train_model(catalog)


def publish(
    result: TrainingResult,
    root: Path,
    *,
    model_id: str = "model-001",
    activation_gate: ModelActivationGate | None = None,
) -> object:
    kwargs: dict[str, object] = {
        "model_id": model_id,
        "created_at": datetime(2026, 7, 16, 21, 0, tzinfo=UTC),
    }
    if activation_gate is not None:
        kwargs["activation_gate"] = activation_gate
    return publish_model(result, root, **kwargs)


def rewrite_manifest(root: Path, model_id: str, mutate: object) -> dict[str, object]:
    manifest_path = root / model_id / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    mutate(payload)
    manifest_bytes = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    manifest_path.write_bytes(manifest_bytes)
    pointer = {
        "artifact_schema_version": MODEL_ARTIFACT_SCHEMA_VERSION,
        "model_id": model_id,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }
    (root / "current.json").write_text(
        json.dumps(pointer, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


def replace_model_bytes(root: Path, model_id: str, value: object) -> None:
    buffer = io.BytesIO()
    joblib.dump(value, buffer)
    model_bytes = buffer.getvalue()
    (root / model_id / "model.joblib").write_bytes(model_bytes)

    def update(payload: dict[str, object]) -> None:
        payload["model_sha256"] = hashlib.sha256(model_bytes).hexdigest()

    rewrite_manifest(root, model_id, update)


def test_publication_layout_manifest_and_hashes_are_complete(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
) -> None:
    catalog, result = trained

    manifest = publish(result, tmp_path)

    assert manifest.model_id == "model-001"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["current.json", "model-001"]
    assert sorted(path.name for path in (tmp_path / "model-001").iterdir()) == [
        "manifest.json",
        "model.joblib",
    ]
    pointer = json.loads((tmp_path / "current.json").read_text(encoding="utf-8"))
    manifest_bytes = (tmp_path / "model-001" / "manifest.json").read_bytes()
    model_bytes = (tmp_path / "model-001" / "model.joblib").read_bytes()
    payload = json.loads(manifest_bytes)
    assert pointer == {
        "artifact_schema_version": 1,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "model_id": "model-001",
    }
    assert payload["artifact_schema_version"] == 1
    assert payload["model_sha256"] == hashlib.sha256(model_bytes).hexdigest()
    assert payload["labels"] == list(ALLOWED_LABELS)
    assert payload["feature_names"] == list(FEATURE_NAMES)
    assert payload["calibration_id"] == LEAN_FULL_RANGE_ADC_PROFILE.calibration_id
    assert payload["prediction_confidence_threshold"] == PREDICTION_CONFIDENCE_THRESHOLD
    assert payload["dataset"]["fingerprint"] == catalog.fingerprint
    assert payload["dataset"]["counts"] == {"A": 5, "B": 5, "C": 5}
    assert payload["dataset"]["recording_ids"] == list(result.all_recording_ids)
    assert len(payload["split"]["holdout_ids"]) == 6
    assert len(payload["split"]["train_ids"]) == 9
    assert payload["metrics"]["labels"] == list(ALLOWED_LABELS)
    assert set(payload["runtime"]) == {"joblib", "numpy", "python", "scikit_learn"}


def test_custom_display_name_is_mutable_without_changing_model_artifact(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
) -> None:
    _, result = trained

    publish_model(
        result,
        tmp_path,
        model_id="model-named",
        created_at=datetime(2026, 7, 16, 21, 0, tzinfo=UTC),
        display_name="Friday baseline",
    )
    model_path = tmp_path / "model-named"
    manifest_before = (model_path / "manifest.json").read_bytes()
    model_before = (model_path / "model.joblib").read_bytes()

    assert artifacts_module.read_model_display_name(model_path) == "Friday baseline"

    artifacts_module.set_model_display_name(
        tmp_path,
        "model-named",
        "Best glove fit",
    )

    assert artifacts_module.read_model_display_name(model_path) == "Best glove fit"
    assert (model_path / "manifest.json").read_bytes() == manifest_before
    assert (model_path / "model.joblib").read_bytes() == model_before


def test_model_display_name_rejects_blank_and_control_text(tmp_path: Path) -> None:
    model_path = tmp_path / "model-existing"
    model_path.mkdir()

    assert artifacts_module.read_model_display_name(model_path) == "model-existing"
    with pytest.raises(ModelArtifactError) as blank:
        artifacts_module.set_model_display_name(tmp_path, "model-existing", "   ")
    with pytest.raises(ModelArtifactError) as control:
        artifacts_module.set_model_display_name(tmp_path, "model-existing", "bad\nname")

    assert blank.value.code == "invalid_model_name"
    assert control.value.code == "invalid_model_name"


def test_ready_status_is_inspectable_without_unpickling(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog, result = trained
    publish(result, tmp_path)
    monkeypatch.setattr(
        artifacts_module.joblib,
        "load",
        lambda value: pytest.fail("metadata inspection must not unpickle a model"),
    )

    status = inspect_current_model(tmp_path, catalog, LEAN_FULL_RANGE_ADC_PROFILE)

    assert status.status == "ready"
    assert status.code == "model_ready"
    assert status.model_id == "model-001"
    assert status.stale is False
    assert status.metrics is not None


def test_strict_load_verifies_bytes_then_uses_one_in_memory_buffer(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog, result = trained
    publish(result, tmp_path)
    real_load = joblib.load
    received: list[object] = []

    def tracking_load(value: object) -> object:
        received.append(value)
        return real_load(value)

    monkeypatch.setattr(artifacts_module.joblib, "load", tracking_load)

    loaded = load_current_model(tmp_path, catalog, LEAN_FULL_RANGE_ADC_PROFILE)

    assert type(loaded.model) is RandomForestClassifier
    assert len(received) == 1
    assert isinstance(received[0], io.BytesIO)


@pytest.mark.parametrize("dirty", [False, True])
def test_stale_or_dirty_dataset_blocks_before_joblib_load(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
    monkeypatch: pytest.MonkeyPatch,
    dirty: bool,
) -> None:
    catalog, result = trained
    publish(result, tmp_path)
    changed = DatasetCatalog(
        recordings=catalog.recordings,
        issues=(DatasetIssue("bad", "invalid_recording", "broken"),) if dirty else (),
        fingerprint=catalog.fingerprint if dirty else "0" * 64,
    )
    monkeypatch.setattr(
        artifacts_module.joblib,
        "load",
        lambda value: pytest.fail("stale or dirty data must block before unpickling"),
    )

    with pytest.raises(ModelArtifactError) as blocked:
        load_current_model(tmp_path, changed, LEAN_FULL_RANGE_ADC_PROFILE)

    assert blocked.value.code == ("dataset_issues" if dirty else "model_stale")


def test_exact_recording_ids_are_part_of_staleness_check(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
) -> None:
    catalog, result = trained
    publish(result, tmp_path)
    changed = DatasetCatalog(
        recordings=catalog.recordings[:-1],
        issues=(),
        fingerprint=catalog.fingerprint,
    )

    with pytest.raises(ModelArtifactError) as stale:
        load_current_model(tmp_path, changed, LEAN_FULL_RANGE_ADC_PROFILE)
    assert stale.value.code == "model_stale"


@pytest.mark.parametrize("target", ["manifest", "model"])
def test_hash_tampering_blocks_before_unpickling(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
    monkeypatch: pytest.MonkeyPatch,
    target: str,
) -> None:
    catalog, result = trained
    publish(result, tmp_path)
    path = tmp_path / "model-001" / ("manifest.json" if target == "manifest" else "model.joblib")
    path.write_bytes(path.read_bytes() + b"tampered")
    monkeypatch.setattr(
        artifacts_module.joblib,
        "load",
        lambda value: pytest.fail("bad hashes must block before unpickling"),
    )

    with pytest.raises(ModelArtifactError) as invalid:
        load_current_model(tmp_path, catalog, LEAN_FULL_RANGE_ADC_PROFILE)
    assert invalid.value.code == "model_incompatible"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("artifact_schema_version", True),
        ("labels", ["C", "B", "A"]),
        ("feature_names", ["wrong"] * 10),
        ("feature_schema_version", True),
        ("calibration_id", "wrong-calibration"),
        ("prediction_confidence_threshold", 0.8),
    ],
)
def test_manifest_contract_mismatches_block_before_unpickling(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
) -> None:
    catalog, result = trained
    publish(result, tmp_path)
    rewrite_manifest(tmp_path, "model-001", lambda payload: payload.__setitem__(field, value))
    monkeypatch.setattr(
        artifacts_module.joblib,
        "load",
        lambda model: pytest.fail("manifest mismatch must block before unpickling"),
    )

    with pytest.raises(ModelArtifactError) as invalid:
        load_current_model(tmp_path, catalog, LEAN_FULL_RANGE_ADC_PROFILE)
    assert invalid.value.code == "model_incompatible"


def test_runtime_version_mismatch_blocks_before_unpickling(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog, result = trained
    publish(result, tmp_path)

    def change_runtime(payload: dict[str, object]) -> None:
        payload["runtime"]["numpy"] = "0.0.0"

    rewrite_manifest(tmp_path, "model-001", change_runtime)
    monkeypatch.setattr(
        artifacts_module.joblib,
        "load",
        lambda model: pytest.fail("runtime mismatch must block before unpickling"),
    )

    with pytest.raises(ModelArtifactError) as invalid:
        load_current_model(tmp_path, catalog, LEAN_FULL_RANGE_ADC_PROFILE)
    assert invalid.value.code == "model_incompatible"


def test_extreme_metric_integer_is_normalized_before_unpickling(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog, result = trained
    publish(result, tmp_path)

    def change_metric(payload: dict[str, object]) -> None:
        payload["metrics"]["accuracy"] = int("9" * 400)

    rewrite_manifest(tmp_path, "model-001", change_metric)
    monkeypatch.setattr(
        artifacts_module.joblib,
        "load",
        lambda model: pytest.fail("bad numeric metadata must block before unpickling"),
    )

    with pytest.raises(ModelArtifactError) as invalid:
        load_current_model(tmp_path, catalog, LEAN_FULL_RANGE_ADC_PROFILE)
    assert invalid.value.code == "model_incompatible"


def test_deep_json_is_reported_as_incompatible_instead_of_escaping(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
) -> None:
    catalog, _ = trained
    nested = b'{"nested":' + b"[" * 2000 + b"0" + b"]" * 2000 + b"}"
    (tmp_path / "current.json").write_bytes(nested)

    status = inspect_current_model(tmp_path, catalog, LEAN_FULL_RANGE_ADC_PROFILE)

    assert (status.status, status.code) == ("incompatible", "model_incompatible")


def test_boolean_current_pointer_schema_is_rejected_before_unpickling(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog, result = trained
    publish(result, tmp_path)
    pointer_path = tmp_path / "current.json"
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    pointer["artifact_schema_version"] = True
    pointer_path.write_text(json.dumps(pointer), encoding="utf-8")
    monkeypatch.setattr(
        artifacts_module.joblib,
        "load",
        lambda model: pytest.fail("boolean schema must block before unpickling"),
    )

    with pytest.raises(ModelArtifactError) as invalid:
        load_current_model(tmp_path, catalog, LEAN_FULL_RANGE_ADC_PROFILE)
    assert invalid.value.code == "model_incompatible"


@pytest.mark.parametrize("replacement", [object(), RandomForestClassifier()])
def test_loaded_estimator_internals_are_validated(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
    replacement: object,
) -> None:
    catalog, result = trained
    publish(result, tmp_path)
    replace_model_bytes(tmp_path, "model-001", replacement)

    with pytest.raises(ModelArtifactError) as invalid:
        load_current_model(tmp_path, catalog, LEAN_FULL_RANGE_ADC_PROFILE)
    assert invalid.value.code == "model_incompatible"


def test_collision_never_clobbers_existing_model_or_pointer(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
) -> None:
    _, result = trained
    publish(result, tmp_path)
    pointer_before = (tmp_path / "current.json").read_bytes()
    manifest_before = (tmp_path / "model-001" / "manifest.json").read_bytes()

    with pytest.raises(ModelArtifactError) as collision:
        publish(result, tmp_path)

    assert collision.value.code == "model_exists"
    assert (tmp_path / "current.json").read_bytes() == pointer_before
    assert (tmp_path / "model-001" / "manifest.json").read_bytes() == manifest_before
    assert not any(path.name.startswith(".") for path in tmp_path.iterdir())


def test_regular_files_are_opened_nonblocking(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog, result = trained
    publish(result, tmp_path)
    real_open = os.open

    def checked_open(path: object, flags: int) -> int:
        assert flags & os.O_NONBLOCK
        return real_open(path, flags)

    monkeypatch.setattr(artifacts_module.os, "open", checked_open)

    load_current_model(tmp_path, catalog, LEAN_FULL_RANGE_ADC_PROFILE)


def test_destination_created_during_publication_race_survives_untouched(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, result = trained
    real_publish = artifacts_module.atomic_publish_directory

    def race(source: Path, destination: Path) -> None:
        destination.mkdir()
        (destination / "external-marker.txt").write_text("keep", encoding="utf-8")
        real_publish(source, destination)

    monkeypatch.setattr(artifacts_module, "atomic_publish_directory", race)

    with pytest.raises(ModelArtifactError) as collision:
        publish(result, tmp_path)

    assert collision.value.code == "model_exists"
    assert (tmp_path / "model-001" / "external-marker.txt").read_text() == "keep"
    assert not (tmp_path / "current.json").exists()
    assert not any(path.name.startswith(".") for path in tmp_path.iterdir())


def test_activation_guard_prevents_current_pointer_switch(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
) -> None:
    _, result = trained
    publish(result, tmp_path)
    pointer_before = (tmp_path / "current.json").read_bytes()
    activation_gate = ModelActivationGate()
    assert activation_gate.cancel() is True

    with pytest.raises(ModelArtifactError) as cancelled:
        publish(result, tmp_path, model_id="model-002", activation_gate=activation_gate)

    assert cancelled.value.code == "model_activation_cancelled"
    assert (tmp_path / "current.json").read_bytes() == pointer_before
    assert (tmp_path / "model-002").is_dir()


def test_activation_and_cancellation_have_one_atomic_winner(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, result = trained
    publish(result, tmp_path)
    activation_gate = ModelActivationGate()
    entered_replace = threading.Event()
    release_replace = threading.Event()
    cancellation_finished = threading.Event()
    publish_errors: list[BaseException] = []
    cancellation_results: list[bool] = []
    real_replace = artifacts_module._atomic_replace_pointer

    def gated_replace(root: Path, pointer_bytes: bytes) -> None:
        entered_replace.set()
        assert release_replace.wait(timeout=2)
        real_replace(root, pointer_bytes)

    def run_publish() -> None:
        try:
            publish(
                result,
                tmp_path,
                model_id="model-002",
                activation_gate=activation_gate,
            )
        except BaseException as exc:
            publish_errors.append(exc)

    def cancel() -> None:
        cancellation_results.append(activation_gate.cancel())
        cancellation_finished.set()

    monkeypatch.setattr(artifacts_module, "_atomic_replace_pointer", gated_replace)
    publisher = threading.Thread(target=run_publish)
    publisher.start()
    assert entered_replace.wait(timeout=2)
    canceller = threading.Thread(target=cancel)
    canceller.start()
    assert cancellation_finished.wait(timeout=0.05) is False
    release_replace.set()
    publisher.join(timeout=2)
    canceller.join(timeout=2)

    assert publish_errors == []
    assert cancellation_results == [False]
    assert activation_gate.activated is True
    assert json.loads((tmp_path / "current.json").read_text())["model_id"] == "model-002"


def test_pointer_replace_failure_preserves_previous_current_model(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, result = trained
    publish(result, tmp_path)
    pointer_before = (tmp_path / "current.json").read_bytes()

    def fail_replace(source: object, destination: object) -> None:
        raise OSError("pointer replace failed")

    monkeypatch.setattr(artifacts_module.os, "replace", fail_replace)

    with pytest.raises(OSError, match="pointer replace failed"):
        publish(result, tmp_path, model_id="model-002")

    assert (tmp_path / "current.json").read_bytes() == pointer_before
    assert (tmp_path / "model-002").is_dir()
    assert not any(path.name.startswith(".current-") for path in tmp_path.iterdir())


def test_relative_root_traversal_and_symlinks_are_rejected(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
) -> None:
    catalog, result = trained
    with pytest.raises(ModelArtifactError) as relative:
        publish_model(result, Path("relative-models"), model_id="model-001")
    assert relative.value.code == "invalid_model_root"

    lexical_escape = tmp_path / "owned" / ".." / "escaped"
    with pytest.raises(ModelArtifactError) as parent_reference:
        publish_model(result, lexical_escape, model_id="model-001")
    assert parent_reference.value.code == "invalid_model_root"

    with pytest.raises(ModelArtifactError) as traversal:
        publish_model(result, tmp_path, model_id="../escape")
    assert traversal.value.code == "invalid_model_id"

    real_root = tmp_path / "real"
    real_root.mkdir()
    linked_root = tmp_path / "linked"
    linked_root.symlink_to(real_root, target_is_directory=True)
    with pytest.raises(ModelArtifactError) as symlink_root:
        publish_model(result, linked_root, model_id="model-001")
    assert symlink_root.value.code == "invalid_model_root"

    ancestor_target = tmp_path / "ancestor-target"
    ancestor_target.mkdir()
    ancestor_link = tmp_path / "ancestor-link"
    ancestor_link.symlink_to(ancestor_target, target_is_directory=True)
    with pytest.raises(ModelArtifactError) as symlink_ancestor:
        publish_model(result, ancestor_link / "models", model_id="model-001")
    assert symlink_ancestor.value.code == "invalid_model_root"

    publish(result, real_root)
    pointer = real_root / "current.json"
    external = tmp_path / "external-pointer.json"
    external.write_bytes(pointer.read_bytes())
    pointer.unlink()
    pointer.symlink_to(external)
    with pytest.raises(ModelArtifactError) as symlink_pointer:
        load_current_model(real_root, catalog, LEAN_FULL_RANGE_ADC_PROFILE)
    assert symlink_pointer.value.code == "model_incompatible"


def test_artifact_directory_and_model_file_symlinks_are_rejected(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
) -> None:
    catalog, result = trained
    source_root = tmp_path / "source"
    publish(result, source_root)

    linked_root = tmp_path / "linked-artifact"
    linked_root.mkdir()
    (linked_root / "current.json").write_bytes((source_root / "current.json").read_bytes())
    (linked_root / "model-001").symlink_to(
        source_root / "model-001",
        target_is_directory=True,
    )
    with pytest.raises(ModelArtifactError) as linked_directory:
        load_current_model(linked_root, catalog, LEAN_FULL_RANGE_ADC_PROFILE)
    assert linked_directory.value.code == "model_incompatible"

    model_path = source_root / "model-001" / "model.joblib"
    external_model = tmp_path / "external-model.joblib"
    model_path.replace(external_model)
    model_path.symlink_to(external_model)
    with pytest.raises(ModelArtifactError) as linked_file:
        load_current_model(source_root, catalog, LEAN_FULL_RANGE_ADC_PROFILE)
    assert linked_file.value.code == "model_incompatible"


def test_traversal_in_current_pointer_is_an_incompatible_artifact(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
) -> None:
    catalog, _ = trained
    (tmp_path / "current.json").write_text(
        json.dumps(
            {
                "artifact_schema_version": 1,
                "manifest_sha256": "0" * 64,
                "model_id": "../escape",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ModelArtifactError) as traversal:
        load_current_model(tmp_path, catalog, LEAN_FULL_RANGE_ADC_PROFILE)
    assert traversal.value.code == "model_incompatible"


def test_manifest_holdout_must_match_the_deterministic_per_class_split(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog, result = trained
    publish(result, tmp_path)

    def forge_split(payload: dict[str, object]) -> None:
        all_ids = payload["dataset"]["recording_ids"]
        forged_holdout = sorted([*all_ids[:5], all_ids[5]])
        payload["split"]["holdout_ids"] = forged_holdout
        payload["split"]["train_ids"] = sorted(set(all_ids) - set(forged_holdout))

    rewrite_manifest(tmp_path, "model-001", forge_split)
    monkeypatch.setattr(
        artifacts_module.joblib,
        "load",
        lambda model: pytest.fail("forged split must block before unpickling"),
    )

    with pytest.raises(ModelArtifactError) as invalid:
        load_current_model(tmp_path, catalog, LEAN_FULL_RANGE_ADC_PROFILE)
    assert invalid.value.code == "model_incompatible"


def test_missing_stale_and_incompatible_models_have_metadata_only_statuses(
    tmp_path: Path,
    trained: tuple[DatasetCatalog, TrainingResult],
) -> None:
    catalog, result = trained
    missing = inspect_current_model(tmp_path, catalog, LEAN_FULL_RANGE_ADC_PROFILE)
    assert (missing.status, missing.code, missing.model_id) == (
        "missing",
        "model_missing",
        None,
    )

    publish(result, tmp_path)
    stale_catalog = DatasetCatalog(
        recordings=catalog.recordings,
        issues=(),
        fingerprint="0" * 64,
    )
    stale = inspect_current_model(tmp_path, stale_catalog, LEAN_FULL_RANGE_ADC_PROFILE)
    assert (stale.status, stale.code, stale.stale) == ("stale", "model_stale", True)

    (tmp_path / "current.json").write_text("{broken", encoding="utf-8")
    incompatible = inspect_current_model(tmp_path, catalog, LEAN_FULL_RANGE_ADC_PROFILE)
    assert (incompatible.status, incompatible.code) == (
        "incompatible",
        "model_incompatible",
    )


def test_legacy_v1_active_model_pins_nested_recording_sets_status_and_prediction(
    tmp_path: Path,
) -> None:
    runtime = build_legacy_runtime(tmp_path / "legacy-runtime")
    expected = load_legacy_expectations()
    catalog = scan_dataset(runtime.recording_root)
    pointer = json.loads((runtime.model_root / "current.json").read_text(encoding="utf-8"))
    manifest = json.loads(
        (runtime.model_root / pointer["model_id"] / "manifest.json").read_text(encoding="utf-8")
    )

    assert pointer["artifact_schema_version"] == 1
    assert pointer["model_id"] == expected["model"]["model_id"]
    assert manifest["artifact_schema_version"] == 1
    assert manifest["dataset"]["recording_ids"] == expected["model"]["recording_ids"]
    assert manifest["split"]["train_ids"] == expected["model"]["train_ids"]
    assert manifest["split"]["holdout_ids"] == expected["model"]["holdout_ids"]

    status = inspect_current_model(
        runtime.model_root,
        catalog,
        LEAN_FULL_RANGE_ADC_PROFILE,
    )
    assert [status.status, status.code, status.model_id, status.stale] == expected["model"][
        "ready_status"
    ]

    loaded = load_current_model(
        runtime.model_root,
        catalog,
        LEAN_FULL_RANGE_ADC_PROFILE,
    )
    prediction = predict_window(
        loaded.model,
        runtime.prediction_packets,
        LEAN_FULL_RANGE_ADC_PROFILE,
    )
    assert prediction.label == expected["prediction"]["label"]
    assert prediction.best_label == expected["prediction"]["best_label"]
    assert prediction.confidence == pytest.approx(
        expected["prediction"]["confidence"], rel=0, abs=1e-15
    )
    assert prediction.probability_map == pytest.approx(
        expected["prediction"]["probabilities"], rel=0, abs=1e-15
    )


@pytest.mark.parametrize(
    ("change", "fingerprint_key"),
    (("missing", "missing_recording"), ("mutated", "mutated_recording")),
)
def test_legacy_v1_model_rejects_a_missing_or_mutated_referenced_recording(
    tmp_path: Path,
    change: str,
    fingerprint_key: str,
) -> None:
    runtime = build_legacy_runtime(tmp_path / "legacy-runtime")
    expected = load_legacy_expectations()
    if change == "missing":
        remove_referenced_recording(runtime)
    else:
        mutate_referenced_recording(runtime)
    catalog = scan_dataset(runtime.recording_root)

    assert catalog.fingerprint == expected["fingerprints"][fingerprint_key]
    status = inspect_current_model(runtime.model_root, catalog, LEAN_FULL_RANGE_ADC_PROFILE)
    assert (status.status, status.code, status.stale) == ("stale", "model_stale", True)
    with pytest.raises(ModelArtifactError) as blocked:
        load_current_model(runtime.model_root, catalog, LEAN_FULL_RANGE_ADC_PROFILE)
    assert blocked.value.code == "model_stale"
