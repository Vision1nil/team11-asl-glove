from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
from motion_fixtures import save_motion_classes
from sklearn.ensemble import RandomForestClassifier

import asl_glove.motion_model_store as store_module
from asl_glove.features import FEATURE_NAMES as STATIC_FEATURE_NAMES
from asl_glove.motion import MOTION_FEATURE_COUNT, MOTION_LABELS
from asl_glove.motion_dataset import MotionDatasetCatalog
from asl_glove.motion_features import MOTION_FEATURE_NAMES
from asl_glove.motion_model_store import (
    MOTION_MODEL_ARTIFACT_SCHEMA_VERSION,
    MotionModelStoreError,
    load_current_motion_model,
    publish_motion_model,
)
from asl_glove.motion_modeling import MotionTrainingResult, train_motion_model


@pytest.fixture(scope="module")
def trained_motion(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[MotionDatasetCatalog, MotionTrainingResult]:
    catalog = save_motion_classes(tmp_path_factory.mktemp("motion-model-dataset"))
    return catalog, train_motion_model(catalog)


def publish(result: MotionTrainingResult, root: Path) -> object:
    return publish_motion_model(
        result,
        root,
        model_id="motion-model-001",
        created_at=datetime(2026, 7, 18, 13, 0, tzinfo=UTC),
    )


def rewrite_manifest(root: Path, mutate: object) -> None:
    manifest_path = root / "motion-model-001" / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    mutate(payload)
    manifest_bytes = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    manifest_path.write_bytes(manifest_bytes)
    pointer = {
        "artifact_schema_version": MOTION_MODEL_ARTIFACT_SCHEMA_VERSION,
        "model_id": "motion-model-001",
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }
    (root / "current.json").write_text(
        json.dumps(pointer, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def test_publication_hash_binds_exact_motion_contract_and_atomically_points_current(
    tmp_path: Path,
    trained_motion: tuple[MotionDatasetCatalog, MotionTrainingResult],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog, result = trained_motion
    real_replace = os.replace
    pointer_replacements: list[tuple[Path, Path]] = []

    def tracking_replace(source: str | Path, destination: str | Path) -> None:
        source_path = Path(source)
        destination_path = Path(destination)
        if destination_path == tmp_path / "current.json":
            assert source_path.parent == tmp_path
            pointer_replacements.append((source_path, destination_path))
        real_replace(source, destination)

    monkeypatch.setattr(store_module.os, "replace", tracking_replace)

    manifest = publish(result, tmp_path)

    model_dir = tmp_path / "motion-model-001"
    manifest_bytes = (model_dir / "manifest.json").read_bytes()
    model_bytes = (model_dir / "model.joblib").read_bytes()
    payload = json.loads(manifest_bytes)
    pointer = json.loads((tmp_path / "current.json").read_text(encoding="utf-8"))
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "current.json",
        "motion-model-001",
    ]
    assert sorted(path.name for path in model_dir.iterdir()) == ["manifest.json", "model.joblib"]
    assert pointer == {
        "artifact_schema_version": MOTION_MODEL_ARTIFACT_SCHEMA_VERSION,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "model_id": "motion-model-001",
    }
    assert payload["model_sha256"] == hashlib.sha256(model_bytes).hexdigest()
    assert payload["labels"] == list(MOTION_LABELS)
    assert payload["feature_names"] == list(MOTION_FEATURE_NAMES)
    assert len(payload["feature_names"]) == MOTION_FEATURE_COUNT
    assert manifest.model_id == "motion-model-001"
    assert len(pointer_replacements) == 1
    loaded = load_current_motion_model(tmp_path, catalog)
    assert type(loaded.model) is RandomForestClassifier
    assert loaded.model.n_features_in_ == MOTION_FEATURE_COUNT


@pytest.mark.parametrize("target", ["manifest.json", "model.joblib"])
def test_hash_tampering_is_rejected_before_unpickling(
    tmp_path: Path,
    trained_motion: tuple[MotionDatasetCatalog, MotionTrainingResult],
    monkeypatch: pytest.MonkeyPatch,
    target: str,
) -> None:
    catalog, result = trained_motion
    publish(result, tmp_path)
    path = tmp_path / "motion-model-001" / target
    path.write_bytes(path.read_bytes() + b"tampered")
    monkeypatch.setattr(
        store_module.joblib,
        "load",
        lambda value: pytest.fail("hash failures must block before joblib.load"),
    )

    with pytest.raises(MotionModelStoreError) as incompatible:
        load_current_motion_model(tmp_path, catalog)

    assert incompatible.value.code == "model_incompatible"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("feature_names", list(STATIC_FEATURE_NAMES)),
        ("labels", ["MILK", "OTHER", "NEUTRAL"]),
    ],
)
def test_static_feature_or_wrong_label_artifacts_are_rejected_before_unpickling(
    tmp_path: Path,
    trained_motion: tuple[MotionDatasetCatalog, MotionTrainingResult],
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
) -> None:
    catalog, result = trained_motion
    publish(result, tmp_path)
    rewrite_manifest(tmp_path, lambda payload: payload.__setitem__(field, value))
    monkeypatch.setattr(
        store_module.joblib,
        "load",
        lambda model: pytest.fail("contract mismatches must block before joblib.load"),
    )

    with pytest.raises(MotionModelStoreError) as incompatible:
        load_current_motion_model(tmp_path, catalog)

    assert incompatible.value.code == "model_incompatible"


def test_existing_model_directory_and_pointer_are_never_overwritten(
    tmp_path: Path,
    trained_motion: tuple[MotionDatasetCatalog, MotionTrainingResult],
) -> None:
    _, result = trained_motion
    publish(result, tmp_path)
    pointer_before = (tmp_path / "current.json").read_bytes()
    model_before = (tmp_path / "motion-model-001" / "model.joblib").read_bytes()

    with pytest.raises(MotionModelStoreError) as collision:
        publish(result, tmp_path)

    assert collision.value.code == "model_exists"
    assert (tmp_path / "current.json").read_bytes() == pointer_before
    assert (tmp_path / "motion-model-001" / "model.joblib").read_bytes() == model_before
