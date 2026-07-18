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
from asl_glove.packet_feed import PacketFeed
from asl_glove.workflows import WorkflowCoordinator, WorkflowError

DEFAULT_STATIC_ROOT = Path(__file__).with_name("static")


class TrainingCaptureRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    session_id: str
    label: Literal["A", "B", "C"]


class CaptionListeningRequest(BaseModel):
    """One explicit desired caption state; never an inversion command."""

    model_config = ConfigDict(extra="forbid", strict=True)

    enabled: bool


def create_app(
    *,
    hub: SensorHub | None = None,
    source: DashboardSensorSource | None = None,
    packet_feed: PacketFeed | None = None,
    static_root: str | Path = DEFAULT_STATIC_ROOT,
    workflow: WorkflowCoordinator | None = None,
    caption_controller: CaptionController | None = None,
    data_root: str | Path | None = None,
    model_root: str | Path | None = None,
) -> FastAPI:
    if hub is not None and caption_controller is not None and caption_controller.hub is not hub:
        raise ValueError("caption_controller and create_app must use the same SensorHub")
    if hub is not None:
        sensor_hub = hub
    elif caption_controller is not None:
        sensor_hub = cast(SensorHub, caption_controller.hub)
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
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        task: asyncio.Task[None] | None = None
        if workflow_coordinator is not None:
            await workflow_coordinator.initialize()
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

    def workflow_http_error(exc: WorkflowError) -> HTTPException:
        if exc.code in {"workflow_busy", "session_mismatch"}:
            status_code = http_status.HTTP_409_CONFLICT
        elif exc.code == "invalid_label":
            status_code = http_status.HTTP_422_UNPROCESSABLE_CONTENT
        else:
            status_code = http_status.HTTP_503_SERVICE_UNAVAILABLE
        detail: dict[str, object] = {"code": exc.code, "message": str(exc)}
        if exc.active_operation_id is not None:
            detail["active_operation_id"] = exc.active_operation_id
        return HTTPException(status_code=status_code, detail=detail)

    @app.get("/api/dataset")
    async def dataset() -> dict[str, object]:
        return configured_workflow().dataset_payload()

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
    async def train_current_dataset() -> dict[str, str]:
        try:
            operation_id = await configured_workflow().start_model_training()
        except WorkflowError as exc:
            raise workflow_http_error(exc) from exc
        return {"operation_id": operation_id}

    @app.get("/api/model")
    async def model() -> dict[str, object]:
        return configured_workflow().model_payload()

    @app.post("/api/captures/prediction", status_code=http_status.HTTP_202_ACCEPTED)
    async def capture_prediction() -> dict[str, str]:
        try:
            operation_id = await configured_workflow().start_prediction()
        except WorkflowError as exc:
            raise workflow_http_error(exc) from exc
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

    return app
