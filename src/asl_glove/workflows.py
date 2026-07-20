"""Unified flex-and-motion capture, training, and prediction coordinator."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from asl_glove.calibration import CalibrationProfile
from asl_glove.capture import (
    CaptureController,
    CaptureProgress,
    CaptureWindow,
)
from asl_glove.dataset_registry import (
    DatasetMetadata,
    DatasetRegistryError,
    LoadedDataset,
    activate_dataset,
    append_recording,
    create_dataset,
    dataset_recording_ids,
    delete_dataset_storage,
    list_datasets,
    load_active_dataset,
    load_dataset,
)
from asl_glove.hub import SensorHub
from asl_glove.model_artifacts import (
    ModelActivationGate,
    ModelArtifactError,
    ModelCatalog,
    ModelStatus,
    activate_model,
    delete_model_artifact,
    list_models,
    load_current_registry_model,
    publish_model,
    set_model_display_name,
    validate_model_display_name,
)
from asl_glove.motion import MOTION_LABELS, MOTION_REQUIRED_SAMPLES
from asl_glove.motion_dataset import (
    MotionDatasetCatalog,
    scan_motion_dataset,
    scan_motion_recording_ids,
)
from asl_glove.motion_modeling import (
    MIN_RECORDINGS_PER_CLASS,
    predict_motion_window,
    train_motion_model,
)
from asl_glove.motion_recordings import MotionRecording, save_motion_recording

_BOOTSTRAP_DATASET_NAME = "Unified flex + gyro"
_UNIFIED_STORAGE_UNSAFE_MESSAGE = (
    "Isolated unified storage is ambiguous, non-empty, or invalid; refusing automatic bootstrap"
)


class WindowCapture(Protocol):
    async def capture_window(
        self,
        on_progress: Callable[[CaptureProgress], Awaitable[None]] | None = None,
    ) -> CaptureWindow: ...


class WorkflowError(RuntimeError):
    """Stable API-facing workflow failure."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        active_operation_id: str | None = None,
    ) -> None:
        self.code = code
        self.active_operation_id = active_operation_id
        super().__init__(message)


def _token() -> str:
    return uuid.uuid4().hex[:12]


def _metrics_payload(status: ModelStatus) -> dict[str, object] | None:
    metrics = status.metrics
    if metrics is None:
        return None
    return {
        "accuracy": metrics.accuracy,
        "macro_f1": metrics.macro_f1,
        "labels": list(metrics.labels),
        "per_class": [
            {
                "label": item.label,
                "precision": item.precision,
                "recall": item.recall,
                "f1": item.f1,
                "support": item.support,
            }
            for item in metrics.per_class
        ],
        "confusion_matrix": [list(row) for row in metrics.confusion_matrix],
    }


class WorkflowCoordinator:
    """Own one operation at a time and publish progress through the shared hub."""

    def __init__(
        self,
        *,
        hub: SensorHub,
        capture: WindowCapture | CaptureController,
        data_root: str | Path,
        dataset_root: str | Path,
        model_root: str | Path,
        profile: CalibrationProfile,
        imu_profile_id: str,
    ) -> None:
        self.hub = hub
        self._capture = capture
        self._data_root = Path(data_root)
        self._dataset_root = Path(dataset_root)
        self._model_root = Path(model_root)
        self._profile = profile
        self._imu_profile_id = imu_profile_id
        self._active_dataset: LoadedDataset | None = None
        self._guard = asyncio.Lock()
        self._active_task: asyncio.Task[None] | None = None
        self._active_operation_id: str | None = None
        self._closed = False
        self._session_id: str | None = None
        self._session_dataset_id: str | None = None
        self._catalog = scan_motion_recording_ids(
            self._data_root,
            (),
            self._profile,
            imu_profile_id=self._imu_profile_id,
        )
        self._model_status = ModelStatus(
            status="missing",
            code="model_missing",
            message="No trained model is active",
            model_id=None,
            stale=False,
            metrics=None,
        )
        self._model_catalog = ModelCatalog(models=())

    async def initialize(self) -> None:
        await self._initialize_dataset_registry()
        await self._refresh_catalog()
        await self.hub.patch_sections(
            calibration={
                "status": "ready",
                "calibration_id": self._profile.calibration_id,
                "imu_profile_id": self._imu_profile_id,
                "scaling": "full_range_adc_0_4095",
                "message": "Full-range 0-4095 ADC scaling is active",
            },
            workflow={
                "available": True,
                "status": "idle",
                "operation": None,
                "operation_id": None,
                "phase": None,
                "sample_count": 0,
                "required_count": MOTION_REQUIRED_SAMPLES,
                "remaining_ms": 0,
                "message": "Ready",
                "error_code": None,
            },
        )

    def dataset_payload(self) -> dict[str, object]:
        counts = self._catalog.counts
        ready = not self._catalog.issues and all(
            counts[label] >= MIN_RECORDINGS_PER_CLASS for label in MOTION_LABELS
        )
        payload: dict[str, object] = {
            "counts": counts,
            "total": sum(counts.values()),
            "fingerprint": self._catalog.fingerprint,
            "issues": [
                {"path": issue.path, "code": issue.code, "message": issue.message}
                for issue in self._catalog.issues
            ],
            "minimum_per_class": MIN_RECORDINGS_PER_CLASS,
            "ready_for_training": ready,
        }
        if self._active_dataset is not None:
            payload.update(
                {
                    "dataset_id": self._active_dataset.metadata.dataset_id,
                    "display_name": self._active_dataset.metadata.display_name,
                    "revision_id": self._active_dataset.revision.revision_id,
                }
            )
        return payload

    def datasets_payload(self) -> dict[str, object]:
        if self._active_dataset is None:
            raise WorkflowError(
                "dataset_registry_unavailable",
                "Named datasets are not configured",
            )
        catalog = list_datasets(
            self._dataset_root,
            self._profile,
            imu_profile_id=self._imu_profile_id,
        )
        try:
            catalog.require_clean()
        except DatasetRegistryError as exc:
            raise WorkflowError(exc.code, str(exc)) from exc
        active_id = self._active_dataset.metadata.dataset_id
        items = sorted(
            catalog.datasets,
            key=lambda item: (
                item.metadata.created_at,
                item.metadata.dataset_id,
            ),
            reverse=True,
        )
        return {
            "active_dataset_id": active_id,
            "datasets": [
                {
                    "dataset_id": item.metadata.dataset_id,
                    "display_name": item.metadata.display_name,
                    "created_at": item.metadata.created_at.isoformat(),
                    "revision_id": item.revision.revision_id,
                    "counts": dict(zip(MOTION_LABELS, item.revision.counts, strict=True)),
                    "total": len(item.revision.recording_ids),
                    "active": item.metadata.dataset_id == active_id,
                }
                for item in items
            ],
        }

    async def create_named_dataset(self, display_name: object) -> dict[str, object]:
        if not isinstance(display_name, str):
            raise WorkflowError("invalid_display_name", "Dataset name must be text")
        async with self._guard:
            self._ensure_open()
            if self._active_task is not None:
                raise self._busy_error()
            try:
                metadata = await asyncio.to_thread(
                    create_dataset,
                    self._dataset_root,
                    display_name,
                    self._profile,
                    imu_profile_id=self._imu_profile_id,
                )
                active = await asyncio.to_thread(
                    activate_dataset,
                    self._dataset_root,
                    metadata.dataset_id,
                    self._profile,
                    imu_profile_id=self._imu_profile_id,
                )
            except DatasetRegistryError as exc:
                raise WorkflowError(exc.code, str(exc)) from exc
            self._active_dataset = active
            self._session_id = None
            self._session_dataset_id = None
            await self._refresh_catalog_locked(clear_collection=True)
            return self._dataset_summary(active)

    async def activate_named_dataset(self, dataset_id: object) -> dict[str, object]:
        if not isinstance(dataset_id, str):
            raise WorkflowError("invalid_dataset_id", "Dataset ID must be text")
        async with self._guard:
            self._ensure_open()
            if self._active_task is not None:
                raise self._busy_error()
            try:
                active = await asyncio.to_thread(
                    activate_dataset,
                    self._dataset_root,
                    dataset_id,
                    self._profile,
                    imu_profile_id=self._imu_profile_id,
                )
            except DatasetRegistryError as exc:
                raise WorkflowError(exc.code, str(exc)) from exc
            self._active_dataset = active
            self._session_id = None
            self._session_dataset_id = None
            await self._refresh_catalog_locked(clear_collection=True)
            return self._dataset_summary(active)

    def _dataset_summary(self, dataset: LoadedDataset) -> dict[str, object]:
        return {
            "dataset_id": dataset.metadata.dataset_id,
            "display_name": dataset.metadata.display_name,
            "revision_id": dataset.revision.revision_id,
            "counts": dict(zip(MOTION_LABELS, dataset.revision.counts, strict=True)),
            "active": (
                self._active_dataset is not None
                and self._active_dataset.metadata.dataset_id == dataset.metadata.dataset_id
            ),
        }

    def model_payload(self) -> dict[str, object]:
        status = self._model_status
        return {
            "status": status.status,
            "code": status.code,
            "model_id": status.model_id,
            "stale": status.stale,
            "message": status.message,
            "metrics": _metrics_payload(status),
        }

    def models_payload(self) -> dict[str, object]:
        catalog = list_models(
            self._model_root,
            self._dataset_root,
            self._data_root,
            self._profile,
            imu_profile_id=self._imu_profile_id,
        )
        self._model_catalog = catalog
        return {
            "active_model_id": next(
                (item.model_id for item in catalog.models if item.active),
                None,
            ),
            "models": [
                {
                    "model_id": item.model_id,
                    "display_name": item.display_name,
                    "created_at": item.created_at,
                    "active": item.active,
                    "status": item.status,
                    "code": item.code,
                    "message": item.message,
                    "activation_allowed": item.activation_allowed,
                    "dataset_id": item.dataset_id,
                    "dataset_revision_id": item.dataset_revision_id,
                    "counts": (
                        dict(zip(MOTION_LABELS, item.dataset_counts, strict=True))
                        if item.dataset_counts is not None
                        else None
                    ),
                    "metrics": (
                        _metrics_payload(
                            ModelStatus(
                                status=item.status,
                                code=item.code,
                                message=item.message,
                                model_id=item.model_id,
                                stale=item.status == "stale",
                                metrics=item.metrics,
                            )
                        )
                        if item.metrics is not None
                        else None
                    ),
                }
                for item in catalog.models
            ],
        }

    async def activate_saved_model(self, model_id: object) -> dict[str, object]:
        if not isinstance(model_id, str):
            raise WorkflowError("invalid_model_id", "Model ID must be text")
        async with self._guard:
            self._ensure_open()
            if self._active_task is not None:
                raise self._busy_error()
            try:
                entry = await asyncio.to_thread(
                    activate_model,
                    self._model_root,
                    model_id,
                    self._dataset_root,
                    self._data_root,
                    self._profile,
                    imu_profile_id=self._imu_profile_id,
                )
            except ModelArtifactError as exc:
                code = "saved_model_not_found" if exc.code == "model_missing" else exc.code
                raise WorkflowError(code, str(exc)) from exc
            await self._refresh_catalog_locked()
            return {
                "model_id": entry.model_id,
                "active": True,
                "status": entry.status,
                "dataset_id": entry.dataset_id,
                "dataset_revision_id": entry.dataset_revision_id,
            }

    async def rename_saved_model(
        self,
        model_id: object,
        display_name: object,
    ) -> dict[str, str]:
        if not isinstance(model_id, str):
            raise WorkflowError("invalid_model_id", "Model ID must be text")
        try:
            normalized_name = validate_model_display_name(display_name)
        except ModelArtifactError as exc:
            raise WorkflowError(exc.code, str(exc)) from exc
        async with self._guard:
            self._ensure_open()
            if self._active_task is not None:
                raise self._busy_error()
            try:
                await asyncio.to_thread(
                    set_model_display_name,
                    self._model_root,
                    model_id,
                    normalized_name,
                )
            except ModelArtifactError as exc:
                code = "saved_model_not_found" if exc.code == "model_missing" else exc.code
                raise WorkflowError(code, str(exc)) from exc
            return {"model_id": model_id, "display_name": normalized_name}

    async def delete_saved_model(
        self,
        model_id: object,
        confirmation_model_id: object,
    ) -> dict[str, str]:
        if not isinstance(model_id, str) or not isinstance(confirmation_model_id, str):
            raise WorkflowError("invalid_model_id", "Model ID must be text")
        if confirmation_model_id != model_id:
            raise WorkflowError(
                "confirmation_mismatch",
                "Type the exact model ID to confirm deletion",
            )
        async with self._guard:
            self._ensure_open()
            if self._active_task is not None:
                raise self._busy_error()
            try:
                await asyncio.to_thread(
                    delete_model_artifact,
                    self._model_root,
                    model_id,
                    self._profile,
                    imu_profile_id=self._imu_profile_id,
                )
            except ModelArtifactError as exc:
                code = "saved_model_not_found" if exc.code == "model_missing" else exc.code
                raise WorkflowError(code, str(exc)) from exc
            await self._refresh_catalog_locked()
            return {"deleted_model_id": model_id}

    async def delete_named_dataset(
        self,
        dataset_id: object,
        confirmation_display_name: object,
    ) -> dict[str, object]:
        if not isinstance(dataset_id, str) or not isinstance(
            confirmation_display_name,
            str,
        ):
            raise WorkflowError("invalid_dataset_id", "Dataset deletion values must be text")
        async with self._guard:
            self._ensure_open()
            if self._active_task is not None:
                raise self._busy_error()
            if self._active_dataset is None:
                raise WorkflowError(
                    "dataset_registry_unavailable",
                    "Named datasets are not configured",
                )
            try:
                target = await asyncio.to_thread(
                    load_dataset,
                    self._dataset_root,
                    dataset_id,
                    self._profile,
                    imu_profile_id=self._imu_profile_id,
                )
            except DatasetRegistryError as exc:
                raise WorkflowError(exc.code, str(exc)) from exc
            if confirmation_display_name != target.metadata.display_name:
                raise WorkflowError(
                    "confirmation_mismatch",
                    "Type the exact dataset name to confirm deletion",
                )
            owned_ids = await asyncio.to_thread(
                dataset_recording_ids,
                self._dataset_root,
                dataset_id,
                self._profile,
                imu_profile_id=self._imu_profile_id,
            )
            model_catalog = await asyncio.to_thread(
                list_models,
                self._model_root,
                self._dataset_root,
                self._data_root,
                self._profile,
                imu_profile_id=self._imu_profile_id,
            )
            dependent_models = tuple(
                item.model_id for item in model_catalog.models if item.dataset_id == dataset_id
            )
            was_active = self._active_dataset.metadata.dataset_id == dataset_id
            replacement: LoadedDataset | None = None
            if was_active:
                metadata = await asyncio.to_thread(
                    create_dataset,
                    self._dataset_root,
                    _BOOTSTRAP_DATASET_NAME,
                    self._profile,
                    imu_profile_id=self._imu_profile_id,
                )
                replacement = await asyncio.to_thread(
                    activate_dataset,
                    self._dataset_root,
                    metadata.dataset_id,
                    self._profile,
                    imu_profile_id=self._imu_profile_id,
                )
            for model_id in dependent_models:
                await asyncio.to_thread(
                    delete_model_artifact,
                    self._model_root,
                    model_id,
                    self._profile,
                    imu_profile_id=self._imu_profile_id,
                )
            try:
                await asyncio.to_thread(
                    delete_dataset_storage,
                    self._dataset_root,
                    self._data_root,
                    dataset_id,
                    self._profile,
                    imu_profile_id=self._imu_profile_id,
                )
            except DatasetRegistryError as exc:
                raise WorkflowError(exc.code, str(exc)) from exc
            if replacement is not None:
                self._active_dataset = replacement
            self._session_id = None
            self._session_dataset_id = None
            await self._refresh_catalog_locked(clear_collection=True)
            return {
                "deleted_dataset_id": dataset_id,
                "replacement_dataset_id": (
                    replacement.metadata.dataset_id if replacement is not None else None
                ),
                "deleted_recording_count": len(owned_ids),
                "deleted_model_count": len(dependent_models),
            }

    async def create_session(self) -> str:
        async with self._guard:
            self._ensure_open()
            if self._active_task is not None:
                raise self._busy_error()
            self._session_id = f"session-{_token()}"
            self._session_dataset_id = (
                self._active_dataset.metadata.dataset_id
                if self._active_dataset is not None
                else None
            )
            session_id = self._session_id
            await self.hub.patch_sections(
                collection={
                    "active": False,
                    "label": None,
                    "session_id": session_id,
                    "sample_count": 0,
                }
            )
            return session_id

    async def start_training_capture(self, session_id: object, label: object) -> str:
        if not isinstance(label, str) or label not in MOTION_LABELS:
            raise WorkflowError(
                "invalid_label",
                f"Label must be one of {', '.join(MOTION_LABELS)}",
            )
        if (
            not isinstance(session_id, str)
            or session_id != self._session_id
            or (
                self._active_dataset is not None
                and self._session_dataset_id != self._active_dataset.metadata.dataset_id
            )
        ):
            raise WorkflowError("session_mismatch", "Create or select the current session first")
        return await self._start(
            "training_capture",
            lambda operation_id: self._run_training_capture(
                operation_id,
                session_id,
                label,
            ),
            required_session_id=session_id,
        )

    async def start_model_training(self, display_name: object | None = None) -> str:
        await self._ensure_not_busy()
        normalized_name: str | None = None
        if display_name is not None:
            try:
                normalized_name = validate_model_display_name(display_name)
            except ModelArtifactError as exc:
                raise WorkflowError(exc.code, str(exc)) from exc
        if self._catalog.issues:
            raise WorkflowError(
                "dataset_issues",
                "Fix invalid recordings before training the model",
            )
        counts = self._catalog.counts
        if any(counts[label] < MIN_RECORDINGS_PER_CLASS for label in MOTION_LABELS):
            raise WorkflowError(
                "insufficient_recordings",
                f"Record at least {MIN_RECORDINGS_PER_CLASS} examples of "
                + ", ".join(MOTION_LABELS),
            )
        if self._active_dataset is None:
            raise WorkflowError(
                "dataset_registry_unavailable",
                "Named datasets are not configured",
            )
        catalog = self._catalog
        dataset_id = self._active_dataset.metadata.dataset_id
        dataset_revision_id = self._active_dataset.revision.revision_id
        return await self._start(
            "model_training",
            lambda operation_id: self._run_model_training(
                operation_id,
                catalog,
                dataset_id,
                dataset_revision_id,
                normalized_name,
            ),
        )

    async def start_prediction(self) -> str:
        await self._ensure_not_busy()
        if self._model_status.status != "ready":
            raise WorkflowError(self._model_status.code, self._model_status.message)
        return await self._start(
            "prediction",
            self._run_prediction,
        )

    async def _start(
        self,
        operation: str,
        runner: Callable[[str], Awaitable[None]],
        *,
        required_session_id: str | None = None,
    ) -> str:
        async with self._guard:
            self._ensure_open()
            if self._active_task is not None:
                raise self._busy_error()
            if required_session_id is not None and (
                required_session_id != self._session_id
                or (
                    self._active_dataset is not None
                    and self._session_dataset_id != self._active_dataset.metadata.dataset_id
                )
            ):
                raise WorkflowError(
                    "session_mismatch",
                    "Create or select the current session first",
                )
            operation_id = f"op-{_token()}"
            self._active_operation_id = operation_id
            await self.hub.patch_sections(
                workflow={
                    "status": "running",
                    "operation": operation,
                    "operation_id": operation_id,
                    "phase": "starting",
                    "sample_count": 0,
                    "required_count": MOTION_REQUIRED_SAMPLES,
                    "remaining_ms": 0,
                    "message": "Starting",
                    "error_code": None,
                }
            )
            task = asyncio.create_task(
                self._execute(operation_id, runner),
                name=f"asl-glove-{operation}",
            )
            self._active_task = task
            return operation_id

    async def _execute(
        self,
        operation_id: str,
        runner: Callable[[str], Awaitable[None]],
    ) -> None:
        try:
            await runner(operation_id)
        except asyncio.CancelledError:
            await self.hub.patch_sections(
                collection={"active": False},
                workflow={
                    "status": "cancelled",
                    "phase": None,
                    "message": "Operation cancelled",
                    "error_code": "operation_cancelled",
                },
            )
            raise
        except Exception as exc:
            code = getattr(exc, "code", "workflow_failed")
            await self.hub.patch_sections(
                collection={"active": False},
                workflow={
                    "status": "error",
                    "phase": None,
                    "message": str(exc),
                    "error_code": code,
                },
            )
        else:
            await self.hub.patch_sections(
                collection={"active": False},
                workflow={
                    "status": "success",
                    "phase": "complete",
                    "remaining_ms": 0,
                    "message": "Complete",
                    "error_code": None,
                },
            )
        finally:
            async with self._guard:
                if self._active_operation_id == operation_id:
                    self._active_task = None
                    self._active_operation_id = None

    async def _run_training_capture(
        self,
        operation_id: str,
        session_id: str,
        label: str,
    ) -> None:
        started_at = datetime.now(UTC)

        async def progress(update: CaptureProgress) -> None:
            await self.hub.patch_sections(
                collection={
                    "active": True,
                    "label": label,
                    "session_id": session_id,
                    "sample_count": update.sample_count,
                },
                workflow={
                    "operation_id": operation_id,
                    "phase": update.phase,
                    "sample_count": update.sample_count,
                    "required_count": update.required_count,
                    "remaining_ms": update.remaining_ms,
                    "message": "Perform the selected gesture",
                },
            )

        captured = await self._capture.capture_window(progress)
        recording = MotionRecording(
            recording_id=f"rec-{started_at.astimezone(UTC):%Y%m%dT%H%M%S}-{_token()[:8]}",
            session_id=session_id,
            label=label,
            calibration_id=self._profile.calibration_id,
            imu_profile_id=self._imu_profile_id,
            started_at=started_at,
            packets=captured.packets,
        )
        await self.hub.patch_sections(workflow={"phase": "saving", "message": "Saving recording"})
        await asyncio.to_thread(save_motion_recording, recording, self._data_root)
        if self._active_dataset is None:
            raise WorkflowError(
                "dataset_registry_unavailable",
                "Named datasets are not configured",
            )
        revision = await asyncio.to_thread(
            append_recording,
            self._dataset_root,
            self._data_root,
            self._active_dataset.metadata.dataset_id,
            recording.recording_id,
            self._profile,
            imu_profile_id=self._imu_profile_id,
        )
        self._active_dataset = LoadedDataset(
            metadata=self._active_dataset.metadata,
            revision=revision,
        )
        await self._refresh_catalog()

    async def _run_model_training(
        self,
        operation_id: str,
        catalog: MotionDatasetCatalog,
        dataset_id: str,
        dataset_revision_id: str,
        display_name: str | None,
    ) -> None:
        await self.hub.patch_sections(
            model={"status": "training", "message": "Training Random Forest"},
            workflow={
                "operation_id": operation_id,
                "phase": "training",
                "message": "Training model",
            },
        )
        activation_gate = ModelActivationGate()

        def train_and_publish() -> object:
            result = train_motion_model(catalog)
            return publish_model(
                result,
                self._model_root,
                dataset_id=dataset_id,
                dataset_revision_id=dataset_revision_id,
                activation_gate=activation_gate,
                display_name=display_name,
            )

        worker = asyncio.create_task(asyncio.to_thread(train_and_publish))
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError:
            cancellation_won = activation_gate.cancel()
            try:
                await asyncio.shield(worker)
            except ModelArtifactError as exc:
                if exc.code != "model_activation_cancelled":
                    raise
            if cancellation_won:
                raise
        await self._refresh_catalog()

    async def _run_prediction(
        self,
        operation_id: str,
    ) -> None:
        async def progress(update: CaptureProgress) -> None:
            await self.hub.patch_sections(
                workflow={
                    "operation_id": operation_id,
                    "phase": update.phase,
                    "sample_count": update.sample_count,
                    "required_count": update.required_count,
                    "remaining_ms": update.remaining_ms,
                    "message": "Perform one gesture",
                }
            )

        captured = await self._capture.capture_window(progress)
        await self.hub.patch_sections(
            workflow={"phase": "classifying", "message": "Classifying gesture"}
        )
        loaded = await asyncio.to_thread(
            load_current_registry_model,
            self._model_root,
            self._dataset_root,
            self._data_root,
            self._profile,
            imu_profile_id=self._imu_profile_id,
        )
        prediction = await asyncio.to_thread(
            predict_motion_window,
            loaded.model,
            captured.packets,
            self._profile,
        )
        await self.hub.patch_sections(
            prediction={
                "candidate": prediction.best_label,
                "score": prediction.confidence,
                "confirmed": prediction.label,
                "probabilities": prediction.probability_map,
                "stable_count": MOTION_REQUIRED_SAMPLES,
                "required_count": MOTION_REQUIRED_SAMPLES,
            }
        )

    async def _refresh_catalog(self) -> None:
        async with self._guard:
            await self._refresh_catalog_locked()

    async def _refresh_catalog_locked(self, *, clear_collection: bool = False) -> None:
        if self._active_dataset is None:
            recording_ids: tuple[str, ...] = ()
        else:
            recording_ids = self._active_dataset.revision.recording_ids
        self._catalog = await asyncio.to_thread(
            scan_motion_recording_ids,
            self._data_root,
            recording_ids,
            self._profile,
            imu_profile_id=self._imu_profile_id,
        )
        self._model_catalog = await asyncio.to_thread(
            list_models,
            self._model_root,
            self._dataset_root,
            self._data_root,
            self._profile,
            imu_profile_id=self._imu_profile_id,
        )
        active = next(
            (item for item in self._model_catalog.models if item.active),
            None,
        )
        if active is None:
            self._model_status = ModelStatus(
                status="missing",
                code="model_missing",
                message="No trained model is active",
                model_id=None,
                stale=False,
                metrics=None,
            )
        else:
            self._model_status = ModelStatus(
                status=active.status,
                code=active.code,
                message=active.message,
                model_id=active.model_id,
                stale=active.status == "stale",
                metrics=active.metrics,
            )
        if clear_collection:
            await self.hub.patch_sections(
                dataset=self.dataset_payload(),
                model=self.model_payload(),
                collection={
                    "active": False,
                    "label": None,
                    "session_id": None,
                    "sample_count": 0,
                },
            )
        else:
            await self.hub.patch_sections(
                dataset=self.dataset_payload(),
                model=self.model_payload(),
            )

    async def _initialize_dataset_registry(self) -> None:
        try:
            self._active_dataset = await asyncio.to_thread(
                load_active_dataset,
                self._dataset_root,
                self._profile,
                imu_profile_id=self._imu_profile_id,
            )
            return
        except DatasetRegistryError as exc:
            if exc.code not in {"active_dataset_missing", "invalid_dataset_root"}:
                raise WorkflowError(exc.code, str(exc)) from exc
        registry = await asyncio.to_thread(
            list_datasets,
            self._dataset_root,
            self._profile,
            imu_profile_id=self._imu_profile_id,
        )
        unmanaged = await asyncio.to_thread(
            scan_motion_dataset,
            self._data_root,
            self._profile,
            imu_profile_id=self._imu_profile_id,
        )
        recoverable = (
            not registry.issues
            and len(registry.datasets) == 1
            and registry.datasets[0].metadata.display_name == _BOOTSTRAP_DATASET_NAME
            and registry.datasets[0].metadata.calibration_id == self._profile.calibration_id
            and registry.datasets[0].metadata.imu_profile_id == self._imu_profile_id
            and not registry.datasets[0].revision.recording_ids
            and not any(registry.datasets[0].revision.counts)
            and not unmanaged.recordings
            and not unmanaged.issues
        )
        if recoverable:
            try:
                self._active_dataset = await asyncio.to_thread(
                    activate_dataset,
                    self._dataset_root,
                    registry.datasets[0].metadata.dataset_id,
                    self._profile,
                    imu_profile_id=self._imu_profile_id,
                )
            except DatasetRegistryError as exc:
                raise WorkflowError(exc.code, str(exc)) from exc
            return
        if registry.datasets or registry.issues or unmanaged.recordings or unmanaged.issues:
            raise WorkflowError(
                "unified_storage_unsafe",
                _UNIFIED_STORAGE_UNSAFE_MESSAGE,
            )
        try:
            metadata: DatasetMetadata = await asyncio.to_thread(
                create_dataset,
                self._dataset_root,
                _BOOTSTRAP_DATASET_NAME,
                self._profile,
                imu_profile_id=self._imu_profile_id,
            )
            self._active_dataset = await asyncio.to_thread(
                activate_dataset,
                self._dataset_root,
                metadata.dataset_id,
                self._profile,
                imu_profile_id=self._imu_profile_id,
            )
        except DatasetRegistryError as exc:
            raise WorkflowError(exc.code, str(exc)) from exc

    async def wait_until_idle(self) -> None:
        while True:
            async with self._guard:
                task = self._active_task
            if task is None:
                return
            with suppress(asyncio.CancelledError):
                await asyncio.shield(task)

    async def shutdown(self) -> None:
        async with self._guard:
            self._closed = True
            task = self._active_task
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    def _busy_error(self) -> WorkflowError:
        return WorkflowError(
            "workflow_busy",
            "Another glove operation is already running",
            active_operation_id=self._active_operation_id,
        )

    async def _ensure_not_busy(self) -> None:
        async with self._guard:
            self._ensure_open()
            if self._active_task is not None:
                raise self._busy_error()

    def _ensure_open(self) -> None:
        if self._closed:
            raise WorkflowError("workflow_closed", "The dashboard is shutting down")


__all__ = ["WorkflowCoordinator", "WorkflowError"]
