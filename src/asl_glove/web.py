"""FastAPI application for the R4 local sensor dashboard."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Literal, cast

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi import status as http_status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from asl_glove.captions import CaptionController, CaptionControllerError
from asl_glove.capture import CaptureController
from asl_glove.hub import DashboardSensorSource, SensorHub, run_sensor_source
from asl_glove.motion_workflows import MotionWorkflowCoordinator, MotionWorkflowError
from asl_glove.packet_feed import PacketFeed
from asl_glove.workflows import WorkflowCoordinator, WorkflowError

DEFAULT_STATIC_ROOT = Path(__file__).with_name("static")


class TrainingCaptureRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    session_id: str
    label: Literal["A", "B", "C"]


class MotionTrainingCaptureRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    session_id: str
    label: Literal["MILK", "NEUTRAL", "OTHER"]


class CaptionListeningRequest(BaseModel):
    """One explicit desired caption state; never an inversion command."""

    model_config = ConfigDict(extra="forbid", strict=True)

    enabled: bool


class CreateDatasetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    display_name: str


class ActivateDatasetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    dataset_id: str


class ActivateModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    model_id: str


class TrainModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    display_name: str | None = None


class RenameModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    display_name: str


class DeleteModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    confirmation_model_id: str


class DeleteDatasetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    confirmation_display_name: str


def create_app(
    *,
    hub: SensorHub | None = None,
    source: DashboardSensorSource | None = None,
    packet_feed: PacketFeed | None = None,
    static_root: str | Path = DEFAULT_STATIC_ROOT,
    workflow: WorkflowCoordinator | None = None,
    motion_workflow: MotionWorkflowCoordinator | None = None,
    caption_controller: CaptionController | None = None,
    data_root: str | Path | None = None,
    model_root: str | Path | None = None,
    dataset_root: str | Path | None = None,
) -> FastAPI:
    motion_hub = getattr(motion_workflow, "hub", None) if motion_workflow is not None else None
    if hub is not None and caption_controller is not None and caption_controller.hub is not hub:
        raise ValueError("caption_controller and create_app must use the same SensorHub")
    if hub is not None and motion_hub is not None and motion_hub is not hub:
        raise ValueError("motion_workflow and create_app must use the same SensorHub")
    if (
        hub is None
        and caption_controller is not None
        and motion_hub is not None
        and motion_hub is not caption_controller.hub
    ):
        raise ValueError("caption_controller and motion_workflow must use the same SensorHub")
    if hub is not None:
        sensor_hub = hub
    elif caption_controller is not None:
        sensor_hub = cast(SensorHub, caption_controller.hub)
    elif motion_hub is not None:
        sensor_hub = cast(SensorHub, motion_hub)
    else:
        sensor_hub = SensorHub()
    sensor_packets = packet_feed if packet_feed is not None else PacketFeed()
    assets = Path(static_root)
    if (data_root is None) != (model_root is None):
        raise ValueError("data_root and model_root must be configured together")
    workflow_coordinator = workflow
    if workflow_coordinator is None and data_root is not None and model_root is not None:
        workflow_coordinator = WorkflowCoordinator(
            hub=sensor_hub,
            capture=CaptureController(sensor_packets, sensor_hub),
            data_root=data_root,
            model_root=model_root,
            dataset_root=dataset_root,
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        task: asyncio.Task[None] | None = None
        if workflow_coordinator is not None:
            await workflow_coordinator.initialize()
        if motion_workflow is not None:
            await motion_workflow.initialize()
        try:
            if caption_controller is not None:
                await caption_controller.startup()
            if source is not None:
                task = asyncio.create_task(run_sensor_source(source, sensor_hub, sensor_packets))
            yield
        finally:
            try:
                if caption_controller is not None:
                    await caption_controller.shutdown()
            finally:
                try:
                    if workflow_coordinator is not None:
                        await workflow_coordinator.shutdown()
                finally:
                    try:
                        if motion_workflow is not None:
                            await motion_workflow.shutdown()
                    finally:
                        try:
                            if task is not None:
                                task.cancel()
                                with suppress(asyncio.CancelledError):
                                    await task
                        finally:
                            await sensor_packets.close()

    app = FastAPI(title="Team 11 ASL Glove", lifespan=lifespan)
    app.state.hub = sensor_hub
    app.state.source = source
    app.state.packet_feed = sensor_packets
    app.state.workflow = workflow_coordinator
    app.state.motion_workflow = motion_workflow
    app.state.caption_controller = caption_controller
    app.mount("/static", StaticFiles(directory=assets), name="static")

    @app.get("/api/health")
    async def health() -> dict[str, object]:
        _, state = await sensor_hub.snapshot()
        return {
            "status": "ok",
            "service": "team11-asl-glove",
            "sensor_connected": state["source"]["connected"],
        }

    @app.get("/api/status")
    async def status() -> dict[str, object]:
        _, state = await sensor_hub.snapshot()
        return state

    def configured_caption_controller() -> CaptionController:
        if caption_controller is None:
            raise HTTPException(
                status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": "captions_not_configured",
                    "message": "Caption listening is not configured on this R4.",
                },
            )
        return caption_controller

    @app.put("/api/captions/listening")
    async def set_caption_listening(
        request: CaptionListeningRequest,
    ) -> dict[str, object]:
        try:
            snapshot = await configured_caption_controller().set_listening(request.enabled)
        except CaptionControllerError as exc:
            raise HTTPException(
                status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"code": exc.code, "message": exc.message},
            ) from exc
        return snapshot.dashboard_state()

    def configured_workflow() -> WorkflowCoordinator:
        if workflow_coordinator is None:
            raise HTTPException(
                status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": "workflow_not_configured",
                    "message": "Configure DATA_ROOT and MODEL_ROOT to enable training",
                },
            )
        return workflow_coordinator

    def configured_motion_workflow() -> MotionWorkflowCoordinator:
        if motion_workflow is None:
            raise HTTPException(
                status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": "motion_not_configured",
                    "message": ("Configure real serial wrist-motion roots to enable this workflow"),
                },
            )
        return motion_workflow

    def motion_workflow_http_error(exc: MotionWorkflowError) -> HTTPException:
        if exc.code in {"motion_workflow_busy", "motion_session_mismatch"}:
            status_code = http_status.HTTP_409_CONFLICT
        elif exc.code in {"invalid_motion_label"}:
            status_code = http_status.HTTP_422_UNPROCESSABLE_CONTENT
        else:
            status_code = http_status.HTTP_503_SERVICE_UNAVAILABLE
        detail: dict[str, object] = {"code": exc.code, "message": str(exc)}
        if exc.active_operation_id is not None:
            detail["active_operation_id"] = exc.active_operation_id
        return HTTPException(status_code=status_code, detail=detail)

    def workflow_http_error(exc: WorkflowError) -> HTTPException:
        if exc.code in {"workflow_busy", "session_mismatch"}:
            status_code = http_status.HTTP_409_CONFLICT
        elif exc.code in {
            "invalid_label",
            "invalid_dataset_id",
            "invalid_display_name",
            "invalid_model_id",
            "invalid_model_name",
            "confirmation_mismatch",
        }:
            status_code = http_status.HTTP_422_UNPROCESSABLE_CONTENT
        elif exc.code in {"dataset_not_found", "saved_model_not_found"}:
            status_code = http_status.HTTP_404_NOT_FOUND
        else:
            status_code = http_status.HTTP_503_SERVICE_UNAVAILABLE
        detail: dict[str, object] = {"code": exc.code, "message": str(exc)}
        if exc.active_operation_id is not None:
            detail["active_operation_id"] = exc.active_operation_id
        return HTTPException(status_code=status_code, detail=detail)

    @app.get("/api/dataset")
    async def dataset() -> dict[str, object]:
        return configured_workflow().dataset_payload()

    @app.get("/api/datasets")
    async def datasets() -> dict[str, object]:
        try:
            return configured_workflow().datasets_payload()
        except WorkflowError as exc:
            raise workflow_http_error(exc) from exc

    @app.post("/api/datasets", status_code=http_status.HTTP_201_CREATED)
    async def create_named_dataset(request: CreateDatasetRequest) -> dict[str, object]:
        try:
            return await configured_workflow().create_named_dataset(request.display_name)
        except WorkflowError as exc:
            raise workflow_http_error(exc) from exc

    @app.put("/api/datasets/active")
    async def activate_named_dataset(
        request: ActivateDatasetRequest,
    ) -> dict[str, object]:
        try:
            return await configured_workflow().activate_named_dataset(request.dataset_id)
        except WorkflowError as exc:
            raise workflow_http_error(exc) from exc

    @app.post("/api/sessions", status_code=http_status.HTTP_201_CREATED)
    async def create_session() -> dict[str, str]:
        try:
            session_id = await configured_workflow().create_session()
        except WorkflowError as exc:
            raise workflow_http_error(exc) from exc
        return {"session_id": session_id}

    @app.post("/api/captures/training", status_code=http_status.HTTP_202_ACCEPTED)
    async def capture_training(request: TrainingCaptureRequest) -> dict[str, str]:
        try:
            operation_id = await configured_workflow().start_training_capture(
                request.session_id,
                request.label,
            )
        except WorkflowError as exc:
            raise workflow_http_error(exc) from exc
        return {"operation_id": operation_id}

    @app.post("/api/model/train", status_code=http_status.HTTP_202_ACCEPTED)
    async def train_current_dataset(
        request: TrainModelRequest | None = None,
    ) -> dict[str, str]:
        try:
            operation_id = await configured_workflow().start_model_training(
                request.display_name if request is not None else None
            )
        except WorkflowError as exc:
            raise workflow_http_error(exc) from exc
        return {"operation_id": operation_id}

    @app.get("/api/model")
    async def model() -> dict[str, object]:
        return configured_workflow().model_payload()

    @app.get("/api/models")
    async def models() -> dict[str, object]:
        try:
            return configured_workflow().models_payload()
        except WorkflowError as exc:
            raise workflow_http_error(exc) from exc

    @app.put("/api/models/active")
    async def activate_saved_model(request: ActivateModelRequest) -> dict[str, object]:
        try:
            return await configured_workflow().activate_saved_model(request.model_id)
        except WorkflowError as exc:
            raise workflow_http_error(exc) from exc

    @app.put("/api/models/{model_id}/name")
    async def rename_saved_model(
        model_id: str,
        request: RenameModelRequest,
    ) -> dict[str, str]:
        try:
            return await configured_workflow().rename_saved_model(
                model_id,
                request.display_name,
            )
        except WorkflowError as exc:
            raise workflow_http_error(exc) from exc

    @app.delete("/api/models/{model_id}")
    async def delete_saved_model(
        model_id: str,
        request: DeleteModelRequest,
    ) -> dict[str, str]:
        try:
            return await configured_workflow().delete_saved_model(
                model_id,
                request.confirmation_model_id,
            )
        except WorkflowError as exc:
            raise workflow_http_error(exc) from exc

    @app.delete("/api/datasets/{dataset_id}")
    async def delete_named_dataset(
        dataset_id: str,
        request: DeleteDatasetRequest,
    ) -> dict[str, object]:
        try:
            return await configured_workflow().delete_named_dataset(
                dataset_id,
                request.confirmation_display_name,
            )
        except WorkflowError as exc:
            raise workflow_http_error(exc) from exc

    @app.post("/api/captures/prediction", status_code=http_status.HTTP_202_ACCEPTED)
    async def capture_prediction() -> dict[str, str]:
        try:
            operation_id = await configured_workflow().start_prediction()
        except WorkflowError as exc:
            raise workflow_http_error(exc) from exc
        return {"operation_id": operation_id}

    @app.post("/api/motion/sessions", status_code=http_status.HTTP_201_CREATED)
    async def create_motion_session() -> dict[str, str]:
        try:
            session_id = await configured_motion_workflow().start_session()
        except MotionWorkflowError as exc:
            raise motion_workflow_http_error(exc) from exc
        return {"session_id": session_id}

    @app.post(
        "/api/motion/captures/training",
        status_code=http_status.HTTP_202_ACCEPTED,
    )
    async def capture_motion_training(
        request: MotionTrainingCaptureRequest,
    ) -> dict[str, str]:
        try:
            operation_id = await configured_motion_workflow().start_training_capture(
                request.session_id,
                request.label,
            )
        except MotionWorkflowError as exc:
            raise motion_workflow_http_error(exc) from exc
        return {"operation_id": operation_id}

    @app.post("/api/motion/model/train", status_code=http_status.HTTP_202_ACCEPTED)
    async def train_motion_model() -> dict[str, str]:
        try:
            operation_id = await configured_motion_workflow().start_model_training()
        except MotionWorkflowError as exc:
            raise motion_workflow_http_error(exc) from exc
        return {"operation_id": operation_id}

    @app.post(
        "/api/motion/captures/prediction",
        status_code=http_status.HTTP_202_ACCEPTED,
    )
    async def capture_motion_prediction() -> dict[str, str]:
        try:
            operation_id = await configured_motion_workflow().start_prediction()
        except MotionWorkflowError as exc:
            raise motion_workflow_http_error(exc) from exc
        return {"operation_id": operation_id}

    @app.websocket("/ws")
    async def sensor_websocket(websocket: WebSocket) -> None:
        await websocket.accept()
        version, state = await sensor_hub.snapshot()
        try:
            await websocket.send_json(state)
            while True:
                version, state = await sensor_hub.wait_for_update(version)
                await websocket.send_json(state)
        except WebSocketDisconnect:
            return

    @app.get("/", response_class=FileResponse)
    async def index() -> FileResponse:
        return FileResponse(assets / "index.html", media_type="text/html")

    @app.get("/train", response_class=FileResponse)
    async def train_page() -> FileResponse:
        return FileResponse(assets / "train.html", media_type="text/html")

    @app.get("/predict", response_class=FileResponse)
    async def predict_page() -> FileResponse:
        return FileResponse(assets / "predict.html", media_type="text/html")

    @app.get("/captions", response_class=FileResponse)
    async def captions_page() -> FileResponse:
        return FileResponse(assets / "captions.html", media_type="text/html")

    @app.get("/motion", response_class=FileResponse)
    async def motion_page() -> FileResponse:
        return FileResponse(assets / "motion.html", media_type="text/html")

    return app
