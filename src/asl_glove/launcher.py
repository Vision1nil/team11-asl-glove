"""Repeatable local and R4 dashboard launcher."""

from __future__ import annotations

import argparse
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import uvicorn
from fastapi import FastAPI

from asl_glove.settings import Settings, load_env_file
from asl_glove.sources import create_sensor_source
from asl_glove.web import create_app


def load_settings(
    *,
    env_path: str | Path = ".env",
    environ: Mapping[str, str] | None = None,
    demo: bool = False,
) -> Settings:
    path = Path(env_path)
    values: dict[str, object] = load_env_file(path) if path.exists() else {}
    values.update(dict(os.environ if environ is None else environ))
    if demo:
        values["SENSOR_SOURCE"] = "demo"
    return Settings.from_mapping(values)


def build_application(
    *,
    env_path: str | Path = ".env",
    environ: Mapping[str, str] | None = None,
    demo: bool = False,
) -> FastAPI:
    settings = load_settings(env_path=env_path, environ=environ, demo=demo)
    source = create_sensor_source(settings)
    app = create_app(
        source=source,
        data_root=settings.data_root,
        model_root=settings.model_root,
        dataset_root=settings.dataset_root,
    )
    app.state.settings = settings
    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Team 11 R4 sensor dashboard")
    parser.add_argument("--env", default=".env", help="local environment file")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="use generated development data instead of real serial hardware",
    )
    parser.add_argument("--host", help="bind host; defaults to WEB_HOST")
    parser.add_argument("--port", type=int, help="bind port; defaults to WEB_PORT")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    app = build_application(env_path=args.env, demo=args.demo)
    settings: Settings = app.state.settings
    if args.demo:
        print("DEMO MODE: generated sensor data; no ESP32 is connected", flush=True)
    uvicorn.run(
        app,
        host=args.host or settings.web_host,
        port=args.port or settings.web_port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
