#!/usr/bin/env python3
"""Run honest, bounded speech-caption hardware checks on the R4."""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import subprocess
import sys
import time
from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from importlib import util as importlib_util
from pathlib import Path
from typing import Literal

from asl_glove.captions import CaptionDisplayView
from asl_glove.lcd import CaptionFrameRenderer, DisplaySink, create_display_sink
from asl_glove.settings import Settings, SettingsError, load_env_file

R4_MODEL_MARKER = "Raspberry Pi 4 Model B"
R4_MODEL_PATH = Path("/proc/device-tree/model")
SPI_DEVICE_PATH = Path("/dev/spidev0.0")
BOOKWORM_GPIO_MODULE = "/usr/lib/python3/dist-packages/RPi/GPIO/__init__.py"
MAX_CAPTURE_SECONDS = 10.0
MAX_LCD_HOLD_SECONDS = 30.0

CheckStatus = Literal["PASS", "WARN", "FAIL", "SKIP"]
CommandRunner = Callable[..., subprocess.CompletedProcess[object]]
SinkFactory = Callable[..., DisplaySink]
RendererFactory = Callable[[], CaptionFrameRenderer]
DistributionLookup = Callable[[str], str | None]
ModuleOriginLookup = Callable[[str], str | None]
RequirementsLookup = Callable[[str], tuple[str, ...] | None]

_REQUIREMENT_NAME = re.compile(r"^\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)")


@dataclass(frozen=True, slots=True)
class CheckResult:
    """One concise, non-secret hardware diagnostic result."""

    status: CheckStatus
    name: str
    detail: str


def _bounded_seconds(
    option: str,
    *,
    minimum: float,
    maximum: float,
) -> Callable[[str], float]:
    def parse(value: str) -> float:
        try:
            seconds = float(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"{option} must be a number") from exc
        if not math.isfinite(seconds) or not minimum <= seconds <= maximum:
            raise argparse.ArgumentTypeError(
                f"{option} must be between {minimum:g} and {maximum:g} seconds"
            )
        return seconds

    return parse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run bounded, real speech-caption hardware checks on the R4"
    )
    parser.add_argument("--env", type=Path, default=Path(".env"), help="local R4 environment file")
    parser.add_argument(
        "--check",
        choices=("preflight", "audio", "lcd", "all"),
        default="preflight",
        help="real hardware check to run (default: preflight)",
    )
    parser.add_argument(
        "--capture-seconds",
        type=_bounded_seconds(
            "--capture-seconds",
            minimum=0.1,
            maximum=MAX_CAPTURE_SECONDS,
        ),
        default=1.0,
        metavar="SECONDS",
        help="in-memory microphone capture duration, 0.1 to 10 (default: 1)",
    )
    parser.add_argument(
        "--lcd-hold-seconds",
        type=_bounded_seconds(
            "--lcd-hold-seconds",
            minimum=0.0,
            maximum=MAX_LCD_HOLD_SECONDS,
        ),
        default=2.0,
        metavar="SECONDS",
        help="static LCD test-frame duration, 0 to 30 (default: 2)",
    )
    return parser


def _read_r4_model() -> str:
    try:
        return R4_MODEL_PATH.read_text(encoding="utf-8").rstrip("\x00").strip()
    except (OSError, UnicodeError):
        return ""


def _load_settings(env_path: Path) -> Settings:
    values: dict[str, object] = {}
    if env_path.is_file():
        values.update(load_env_file(env_path))
    values.update(os.environ)
    return Settings.from_mapping(values)


def print_result(result: CheckResult) -> None:
    """Print one predictable status line without inspecting secret settings."""
    print(f"{result.status:<4} {result.name}: {result.detail}", flush=True)


def _audio_device_names(listing: str) -> set[str]:
    return {line.strip() for line in listing.splitlines() if line.strip() and not line[0].isspace()}


def _distribution_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _distribution_requirements(name: str) -> tuple[str, ...] | None:
    try:
        requirements = importlib_metadata.requires(name)
    except importlib_metadata.PackageNotFoundError:
        return None
    return tuple(requirements or ())


def _canonical_requirement_name(requirement: str) -> str | None:
    match = _REQUIREMENT_NAME.match(requirement)
    if match is None:
        return None
    return re.sub(r"[-_.]+", "-", match.group(1)).lower()


def _module_origin(name: str) -> str | None:
    try:
        specification = importlib_util.find_spec(name)
    except (AttributeError, ImportError, ModuleNotFoundError, ValueError):
        return None
    if specification is None or not isinstance(specification.origin, str):
        return None
    return specification.origin


def _blinka_metadata_result(
    settings: Settings,
    *,
    requirements_lookup: RequirementsLookup,
) -> CheckResult:
    requirements = requirements_lookup("Adafruit-Blinka")
    if requirements is None:
        status: CheckStatus = "FAIL" if settings.lcd_enabled else "WARN"
        return CheckResult(
            status,
            "Blinka metadata",
            (
                "Adafruit-Blinka is missing while LCD_ENABLED is true"
                if settings.lcd_enabled
                else "Adafruit-Blinka is missing; the optional LCD remains disabled"
            ),
        )

    names = {
        name
        for requirement in requirements
        if (name := _canonical_requirement_name(requirement)) is not None
    }
    if "rpi-gpio" in names:
        return CheckResult(
            "FAIL",
            "Blinka metadata",
            "installed Adafruit-Blinka requires RPi.GPIO; this indicates the "
            "piwheels rebuild, so create a fresh official-PyPI venv",
        )
    return CheckResult(
        "PASS",
        "Blinka metadata",
        "installed Adafruit-Blinka requirements are official-compatible",
    )


def _gpio_compatibility_result(
    settings: Settings,
    *,
    distribution_lookup: DistributionLookup,
    module_origin_lookup: ModuleOriginLookup,
) -> CheckResult:
    classic_version = distribution_lookup("RPi.GPIO")
    if classic_version is not None:
        return CheckResult(
            "FAIL",
            "GPIO compatibility",
            f"classic RPi.GPIO {classic_version} is installed; discard this "
            "environment and create a fresh official-PyPI venv",
        )

    if not settings.lcd_enabled:
        return CheckResult(
            "WARN",
            "GPIO compatibility",
            "classic RPi.GPIO is absent; rpi-lgpio is required only when LCD_ENABLED is true",
        )

    compatibility_version = distribution_lookup("rpi-lgpio")
    if compatibility_version is None:
        return CheckResult(
            "FAIL",
            "GPIO compatibility",
            "rpi-lgpio is missing while LCD_ENABLED is true; install python3-rpi-lgpio",
        )

    origin = module_origin_lookup("RPi.GPIO")
    if origin != BOOKWORM_GPIO_MODULE:
        visible_origin = origin or "no importable module"
        return CheckResult(
            "FAIL",
            "GPIO compatibility",
            f"rpi-lgpio {compatibility_version} is installed but RPi.GPIO resolves to "
            f"{visible_origin}; expected {BOOKWORM_GPIO_MODULE}",
        )
    return CheckResult(
        "PASS",
        "GPIO compatibility",
        f"rpi-lgpio {compatibility_version} provides {origin}",
    )


def check_preflight(
    settings: Settings,
    *,
    command_runner: CommandRunner = subprocess.run,
    executable_finder: Callable[[str], str | None] = shutil.which,
    path_exists: Callable[[Path], bool] = Path.exists,
    distribution_lookup: DistributionLookup = _distribution_version,
    module_origin_lookup: ModuleOriginLookup = _module_origin,
    requirements_lookup: RequirementsLookup = _distribution_requirements,
) -> list[CheckResult]:
    """Inspect configuration and devices without opening either hardware stream."""
    results: list[CheckResult] = []

    results.append(
        CheckResult(
            "PASS" if settings.caption_service_enabled else "WARN",
            "caption service",
            (
                "enabled; listening still requires the dashboard control"
                if settings.caption_service_enabled
                else "disabled by configuration (the safe default)"
            ),
        )
    )
    results.append(
        CheckResult(
            "PASS" if settings.openai_api_key is not None else "WARN",
            "OpenAI credential",
            (
                "configured in the R4 process environment"
                if settings.openai_api_key is not None
                else "not configured; live transcription cannot start"
            ),
        )
    )

    arecord = executable_finder("arecord")
    if arecord is None:
        results.append(
            CheckResult("FAIL", "ALSA", "arecord is unavailable; install the alsa-utils package")
        )
    else:
        results.append(CheckResult("PASS", "ALSA", f"arecord found at {arecord}"))
        try:
            completed = command_runner(
                [arecord, "-L"],
                shell=False,
                capture_output=True,
                text=True,
                check=False,
                timeout=5.0,
            )
        except (OSError, subprocess.SubprocessError):
            results.append(
                CheckResult(
                    "FAIL",
                    "audio device",
                    f"could not list ALSA devices for {settings.audio_device}",
                )
            )
        else:
            listing = completed.stdout if isinstance(completed.stdout, str) else ""
            available = _audio_device_names(listing)
            if completed.returncode == 0 and settings.audio_device in available:
                results.append(
                    CheckResult(
                        "PASS",
                        "audio device",
                        f"{settings.audio_device} is present in arecord -L",
                    )
                )
            else:
                results.append(
                    CheckResult(
                        "FAIL",
                        "audio device",
                        f"{settings.audio_device} was not found in arecord -L",
                    )
                )

    spi_exists = path_exists(SPI_DEVICE_PATH)
    if spi_exists:
        results.append(CheckResult("PASS", "SPI", f"{SPI_DEVICE_PATH} is available"))
    elif settings.lcd_enabled:
        results.append(
            CheckResult(
                "FAIL",
                "SPI",
                f"{SPI_DEVICE_PATH} is missing while LCD_ENABLED is true",
            )
        )
    else:
        results.append(
            CheckResult(
                "WARN",
                "SPI",
                f"{SPI_DEVICE_PATH} is missing; the optional LCD remains disabled",
            )
        )
    results.extend(
        (
            _blinka_metadata_result(
                settings,
                requirements_lookup=requirements_lookup,
            ),
            _gpio_compatibility_result(
                settings,
                distribution_lookup=distribution_lookup,
                module_origin_lookup=module_origin_lookup,
            ),
        )
    )

    if settings.sensor_source != "serial":
        results.append(
            CheckResult(
                "WARN",
                "flex serial",
                "SENSOR_SOURCE is not serial; this is not the Friday real-hardware path",
            )
        )
    elif settings.serial_port is None:
        results.append(
            CheckResult(
                "WARN",
                "flex serial",
                "SERIAL_PORT is blank; speech checks do not substitute generated sensor data",
            )
        )
    else:
        serial_path = Path(settings.serial_port)
        stable = settings.serial_port.startswith("/dev/serial/by-id/")
        if path_exists(serial_path) and stable:
            results.append(
                CheckResult(
                    "PASS",
                    "flex serial",
                    f"stable device is present at {settings.serial_port}",
                )
            )
        elif path_exists(serial_path):
            results.append(
                CheckResult(
                    "WARN",
                    "flex serial",
                    "device is present but not a stable /dev/serial/by-id path: "
                    f"{settings.serial_port}",
                )
            )
        else:
            results.append(
                CheckResult(
                    "WARN",
                    "flex serial",
                    f"configured device is not currently present: {settings.serial_port}",
                )
            )
    return results


def _pcm_rms(pcm: bytes) -> tuple[float, int]:
    if not pcm or len(pcm) % 2:
        raise ValueError("PCM capture must contain complete signed 16-bit samples")
    samples = array("h")
    samples.frombytes(pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    square_mean = sum(sample * sample for sample in samples) / len(samples)
    return math.sqrt(square_mean), len(samples)


def check_audio(
    settings: Settings,
    *,
    capture_seconds: float,
    command_runner: CommandRunner = subprocess.run,
    executable_finder: Callable[[str], str | None] = shutil.which,
) -> CheckResult:
    """Capture bounded raw PCM into memory and report its RMS level."""
    arecord = executable_finder("arecord")
    if arecord is None:
        return CheckResult("FAIL", "microphone", "arecord is unavailable; install alsa-utils")

    sample_count = max(1, round(settings.audio_sample_rate * capture_seconds))
    command = [
        arecord,
        "--quiet",
        "--device",
        settings.audio_device,
        "--format",
        "S16_LE",
        "--channels",
        "1",
        "--rate",
        str(settings.audio_sample_rate),
        "--file-type",
        "raw",
        "--samples",
        str(sample_count),
        "-",
    ]
    try:
        completed = command_runner(
            command,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=capture_seconds + 5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return CheckResult(
            "FAIL",
            "microphone",
            f"arecord could not capture from {settings.audio_device}; check the USB microphone",
        )

    pcm = completed.stdout if isinstance(completed.stdout, bytes) else b""
    if completed.returncode != 0:
        return CheckResult(
            "FAIL",
            "microphone",
            f"arecord failed for {settings.audio_device}; check AUDIO_DEVICE and USB access",
        )
    captured_samples = len(pcm) // 2
    if len(pcm) % 2 or captured_samples != sample_count:
        return CheckResult(
            "FAIL",
            "microphone",
            f"{settings.audio_device} returned {captured_samples} of "
            f"{sample_count} samples; capture is incomplete",
        )
    try:
        rms, captured_samples = _pcm_rms(pcm)
    except ValueError:
        return CheckResult(
            "FAIL",
            "microphone",
            f"{settings.audio_device} returned no complete 16-bit PCM samples",
        )

    detail = (
        f"{settings.audio_device}; captured {captured_samples} samples in memory; RMS {rms:.1f}"
    )
    if rms == 0:
        return CheckResult(
            "WARN",
            "microphone",
            f"{detail}; verify speech, microphone gain, and input selection",
        )
    return CheckResult("PASS", "microphone", detail)


def check_lcd(
    settings: Settings,
    *,
    hold_seconds: float,
    sink_factory: SinkFactory = create_display_sink,
    renderer_factory: RendererFactory = CaptionFrameRenderer,
    sleeper: Callable[[float], None] = time.sleep,
) -> CheckResult:
    """Render a real static LCD frame and always finish at NOT LISTENING."""
    sink: DisplaySink | None = None
    renderer: CaptionFrameRenderer | None = None
    not_listening_attempted = False
    failed = False
    try:
        sink = sink_factory(
            enabled=True,
            chip_select=settings.lcd_cs_pin,
            data_command=settings.lcd_dc_pin,
            reset=settings.lcd_reset_pin,
            backlight=settings.lcd_backlight_pin,
            rotation=settings.lcd_rotation,
            baudrate=settings.lcd_baudrate,
        )
        renderer = renderer_factory()
        static_view = CaptionDisplayView(
            status="listening",
            message="LCD STATIC TEST",
            finalized=("LCD STATIC TEST",),
            partial="",
        )
        sink.show(renderer.render(static_view))
        sleeper(hold_seconds)
        not_listening_attempted = True
        sink.show(renderer.render(_not_listening_view()))
    except Exception:
        failed = True
    finally:
        if sink is not None and renderer is not None and not not_listening_attempted:
            try:
                not_listening_attempted = True
                sink.show(renderer.render(_not_listening_view()))
            except Exception:
                failed = True
        if sink is not None:
            try:
                sink.close()
            except Exception:
                failed = True

    if failed:
        return CheckResult(
            "FAIL",
            "LCD",
            "real LCD check failed; verify SPI, dependencies, wiring, and pin settings",
        )
    return CheckResult(
        "WARN",
        "LCD",
        "SPI writes completed; visually confirm LCD STATIC TEST then NOT LISTENING",
    )


def _not_listening_view() -> CaptionDisplayView:
    return CaptionDisplayView(
        status="not_listening",
        message="Not listening",
        finalized=(),
        partial="",
    )


def run(
    args: argparse.Namespace,
    *,
    model_reader: Callable[[], str] = _read_r4_model,
    settings_loader: Callable[[Path], Settings] = _load_settings,
    command_runner: CommandRunner = subprocess.run,
    executable_finder: Callable[[str], str | None] = shutil.which,
    path_exists: Callable[[Path], bool] = Path.exists,
    distribution_lookup: DistributionLookup = _distribution_version,
    module_origin_lookup: ModuleOriginLookup = _module_origin,
    requirements_lookup: RequirementsLookup = _distribution_requirements,
    sink_factory: SinkFactory = create_display_sink,
    renderer_factory: RendererFactory = CaptionFrameRenderer,
    sleeper: Callable[[float], None] = time.sleep,
) -> int:
    """Run the selected checks and return a stable process exit code."""
    model = model_reader()
    if R4_MODEL_MARKER not in model:
        print_result(
            CheckResult(
                "SKIP",
                "R4 hardware",
                "this host is not an R4; real hardware checks were not run",
            )
        )
        return 2

    results = [CheckResult("PASS", "R4 hardware", R4_MODEL_MARKER)]
    try:
        settings = settings_loader(args.env)
    except (OSError, SettingsError):
        results.append(
            CheckResult(
                "FAIL",
                "configuration",
                "the environment file is missing, invalid, or incomplete",
            )
        )
        for result in results:
            print_result(result)
        return 1

    if args.check in {"preflight", "all"}:
        results.extend(
            check_preflight(
                settings,
                command_runner=command_runner,
                executable_finder=executable_finder,
                path_exists=path_exists,
                distribution_lookup=distribution_lookup,
                module_origin_lookup=module_origin_lookup,
                requirements_lookup=requirements_lookup,
            )
        )
    if args.check in {"audio", "all"}:
        results.append(
            check_audio(
                settings,
                capture_seconds=args.capture_seconds,
                command_runner=command_runner,
                executable_finder=executable_finder,
            )
        )
    if args.check in {"lcd", "all"}:
        results.append(
            check_lcd(
                settings,
                hold_seconds=args.lcd_hold_seconds,
                sink_factory=sink_factory,
                renderer_factory=renderer_factory,
                sleeper=sleeper,
            )
        )

    for result in results:
        print_result(result)
    return 1 if any(result.status == "FAIL" for result in results) else 0


def main(argv: Sequence[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
