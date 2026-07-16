# Team 11 ASL Glove

This repository implements the Friday prototype as one honest hardware path:

```text
five flex sensors -> ESP32 -> USB serial -> R4 -> FastAPI/WebSocket -> dashboard
```

The ESP32 samples five flex-sensor voltage dividers and emits versioned newline-delimited JSON. The Raspberry Pi 4 Model B (**R4**) validates packets, stores calibration and immutable recording sessions, trains and runs the selected classifier, and serves a local offline dashboard.

## Current status

The software is being built and tested locally on the Mac. The original R4 microSD reported an EXT4 metadata error, so the R4 was shut down cleanly. Deployment will resume only after a new card is imaged, Raspberry Pi Connect and SSH are restored, and storage health checks pass.

ESP32 ADC pins are intentionally blank until the exact board and wiring are physically verified. Simulation is available only through an explicit development flag and never silently replaces the real serial source.

The ESP32 sketch is scaffolded under `firmware/flex_reader`. Arduino IDE and its bundled CLI are present on the Mac, but the Espressif core is not installed and the exact ESP32 board target and ADC1 pins remain hardware checkpoints, so the firmware has not been compiled or flashed yet.

## Local setup

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest
```

Copy the configuration template for local-only values:

```bash
cp .env.example .env
```

Do not fill in `FLEX_PIN_*` until the ESP32 variant and physical connections are checked. The real runtime source remains `serial`; demo mode must be selected explicitly.

## Run the dashboard on the Mac

To inspect the interface with clearly labeled generated data while the R4 is being reimaged:

```bash
.venv/bin/python scripts/run_dashboard.py --demo
```

Then open <http://127.0.0.1:8000>. A full-width warning identifies demo mode, and the header says `DEMO / GENERATED`; this is never evidence that an ESP32 is connected.

For the real path, set `SERIAL_PORT` in the ignored `.env` file to the ESP32 device and omit `--demo`:

```bash
.venv/bin/python scripts/run_dashboard.py
```

The default bind is loopback-only. After transfer to the R4, normal remote access will use an SSH tunnel from the Mac:

```bash
ssh -L 8000:127.0.0.1:8000 team11@R4_IP_ADDRESS
```

An explicit `--host 0.0.0.0` bind is reserved for a trusted local network and is not the default.

### Sensor-source safety

- `SENSOR_SOURCE=serial` is the default and requires a real `SERIAL_PORT`.
- Serial open/read failures remain serial failures; they never fall back to generated data.
- Reconnects use bounded backoff, and disconnect/stale state remains visible to downstream services.
- `SENSOR_SOURCE=demo` is deterministic development data and must be selected explicitly.
- On the R4, prefer the stable `/dev/serial/by-id/...` device path once the ESP32 is attached.

## Project records

- [Design](docs/plans/2026-07-15-esp32-r4-dashboard-design.md)
- [Implementation plan](docs/plans/2026-07-15-esp32-r4-dashboard-implementation.md)
- [Task board](docs/TASKS.md)
- [ESP32 firmware setup](firmware/README.md)

Raw sensor recordings, local calibration profiles, generated models, `.env`, and secrets are excluded from Git.
