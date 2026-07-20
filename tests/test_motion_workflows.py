from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from asl_glove.hub import SensorHub
from asl_glove.motion_workflows import MotionWorkflowCoordinator, MotionWorkflowError


class PathTrap:
    def __init__(self) -> None:
        self.touched = False

    def __fspath__(self) -> str:
        self.touched = True
        raise AssertionError("retired workflow inspected a caller-provided path")


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@pytest.mark.anyio
async def test_retired_motion_workflow_fails_before_hub_or_path_touch() -> None:
    hub = SensorHub()
    before = await hub.snapshot()
    data_root = PathTrap()
    model_root = PathTrap()

    with pytest.raises(MotionWorkflowError) as retired:
        MotionWorkflowCoordinator(
            hub=hub,
            capture=object(),  # type: ignore[arg-type]
            data_root=data_root,  # type: ignore[arg-type]
            model_root=model_root,  # type: ignore[arg-type]
        )

    assert retired.value.code == "motion_workflow_retired"
    assert data_root.touched is False
    assert model_root.touched is False
    assert await hub.snapshot() == before


@pytest.mark.anyio
async def test_retired_motion_workflow_leaves_existing_roots_byte_identical(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "recordings"
    model_root = tmp_path / "models"
    (data_root / "legacy-a").mkdir(parents=True)
    (data_root / "legacy-a" / "samples.csv").write_bytes(b"legacy samples\n")
    (model_root / "legacy-model").mkdir(parents=True)
    (model_root / "legacy-model" / "model.joblib").write_bytes(b"legacy model")
    hub = SensorHub()
    hub_before = await hub.snapshot()
    data_before = _tree_hashes(data_root)
    model_before = _tree_hashes(model_root)

    with pytest.raises(MotionWorkflowError) as retired:
        MotionWorkflowCoordinator(
            hub=hub,
            capture=object(),  # type: ignore[arg-type]
            data_root=data_root,
            model_root=model_root,
        )

    assert retired.value.code == "motion_workflow_retired"
    assert _tree_hashes(data_root) == data_before
    assert _tree_hashes(model_root) == model_before
    assert await hub.snapshot() == hub_before
