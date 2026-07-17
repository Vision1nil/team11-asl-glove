"""FastAPI application for the R4 local sensor dashboard."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from asl_glove.hub import DashboardSensorSource, SensorHub, run_sensor_source
from asl_glove.packet_feed import PacketFeed

DEFAULT_STATIC_ROOT = Path(__file__).with_name("static")


def create_app(
    *,
    hub: SensorHub | None = None,
    source: DashboardSensorSource | None = None,
    packet_feed: PacketFeed | None = None,
    static_root: str | Path = DEFAULT_STATIC_ROOT,
) -> FastAPI:
    sensor_hub = hub if hub is not None else SensorHub()
    sensor_packets = packet_feed if packet_feed is not None else PacketFeed()
    assets = Path(static_root)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        task: asyncio.Task[None] | None = None
        if source is not None:
            task = asyncio.create_task(run_sensor_source(source, sensor_hub, sensor_packets))
        try:
            yield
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

    return app
