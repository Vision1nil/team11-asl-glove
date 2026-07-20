# Team 11 ASL Glove

This repository implements the Friday prototype as one honest hardware path:

```text
five flex sensors -> ESP32 -> USB serial -> R4 -> FastAPI/WebSocket -> dashboard
```

The ESP32 samples five flex-sensor voltage dividers and emits versioned newline-delimited JSON. The Raspberry Pi 4 Model B (**R4**) validates packets, stores calibration and immutable recording sessions, trains and runs the selected classifier, and serves a local offline dashboard.

## Current status

The R4 has been reimaged with 64-bit Debian 12 and is reachable through Raspberry Pi Connect and key-based SSH. The root, training, prediction, and status routes run from one loopback-only FastAPI service and are reached from the Mac through an SSH tunnel. The release gate runs the full Python suite, Ruff, formatting, static dashboard contracts, and a rendered narrow-viewport check before deployment.

The connected controller is hardware-identified as an Adafruit Feather ESP32-S3
2MB PSRAM. Its stable `/dev/serial/by-id/...` path stays in the ignored R4
`.env` rather than project documentation. The R4 has checksum-verified Arduino
CLI 1.5.1 and Espressif core 3.3.10 installed, and the production sketch
compiles for the exact `esp32:esp32:adafruit_feather_esp32s3` target.

The tested `firmware/pin_probe` identified the five powered ADC1 inputs as `A5`, `D5`, `D6`, `D9`, and `D10`. Production `firmware/flex_reader` is now flashed with that provisional board-label order and emits valid version-1 five-channel packets at 50 Hz. The R4 dashboard reports `SERIAL / REAL`, a fresh connected source, and zero malformed packets. The remaining hardware checkpoint is to flex each finger independently and confirm or correct the provisional thumb-to-pinky order before collecting A/B/C training data. Demo data still requires an explicit flag and never replaces a serial failure.

The replacement SparkFun LSM6 identity has not yet been measured. Until the
standalone live probe returns one exact supported identity and the complete
schema-v2 telemetry gate passes, `flex_v1` remains the restored production and
rollback firmware. Do not infer LSM6DS0 versus LSM6DSO from a product name.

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

The commented unified settings in `.env.example` are opt-in and all-or-none:
`UNIFIED_DATA_ROOT`, `UNIFIED_DATASET_ROOT`, `UNIFIED_MODEL_ROOT`, and
`IMU_PROFILE_ID` must either all be absent or all be configured. Leave them
commented until the live `lsm6_probe` result supplies the exact chip and
address for `IMU_PROFILE_ID`.

## R4 deployment

The current R4 layout is:

```text
/home/team11/asl-glove                    deployed source and virtual environment
/home/team11/asl-glove-runtime/recordings immutable raw recordings
/home/team11/asl-glove-runtime/datasets   named dataset registry and revisions
/home/team11/asl-glove-runtime/models     generated model artifacts
/home/team11/asl-glove-runtime/unified-v2 fresh isolated schema-v2 runtime
```

The `unified-v2` directory contains separate `recordings`, `datasets`, and
`models` roots. Configure those roots only after the live IMU probe and never
point them at, nest them inside, or copy files from the three legacy roots.

The repository includes a user-level systemd unit and installer for stable dashboard
startup. The checked-in user service is not installed or started automatically. After
this change is merged into the canonical R4 checkout, preview and perform the
installation deliberately:

```bash
cd /home/team11/asl-glove
scripts/install_dashboard_service.sh --dry-run
scripts/install_dashboard_service.sh
```

The installer validates the `team11` user, canonical repository, and virtual
environment; installs only under `${HOME}/.config/systemd/user`; and leaves local
configuration untouched. Inspect the resulting user service with:

```bash
systemctl --user status asl-glove-dashboard.service --no-pager
journalctl --user-unit asl-glove-dashboard.service --follow
```

Until that installer is deliberately run, the current manual command for the
configured real serial path remains:

```bash
cd /home/team11/asl-glove
.venv/bin/python scripts/run_dashboard.py
```

From the Mac, keep the server loopback-only and follow the
[Mac dashboard connection](docs/mac-dashboard-connection.md) guide to verify
the stable `team11.local` host identity and install the checked-in tunnel
helper after merge. The helper is not installed automatically. Once installed:

```bash
asl-glove-site start
asl-glove-site start --no-open
asl-glove-site status
asl-glove-site stop
```

Then use <http://127.0.0.1:8000/train> or
<http://127.0.0.1:8000/predict>.

## Dataset and model workflow

After the real schema-v2 path and all four unified settings are verified, the
Train page owns the complete local workflow:

1. Select an existing dataset and choose **Use dataset**, or enter a name and create a fresh one.
2. Create a new session after every dataset switch.
3. Record `A`, `B`, `C`, `MILK`, `NEUTRAL`, and `OTHER` examples. Each completed capture is appended to one immutable revision of the active dataset.
4. Train when every one of the six labels has at least five clean recordings.
5. Select a saved model and choose **Use model**. Merely changing a selector never activates anything.

The Predict page has the same explicit saved-model selector. A model stays bound to the exact historical dataset revision it trained on, so starting a fresh training dataset does not make an older valid model stale.

Each recording contains exactly 30 timesteps. Every timestep contributes
exactly 11 model inputs in this order: five normalized flex values, gyro X/Y/Z
from the IMU, and relative angle X/Y/Z integrated on the ESP32. Acceleration is
not recorded or used as a model feature.

The Motion page is values-only. It displays the live three-axis angular
velocity supplied by the IMU, the three-axis relative angular position
calculated on the ESP32, and the SparkFun IMU's three accelerometer values. It
does not record, train, predict, reset, or infer linear position.

Deletion is permanent and local to the R4:

- model deletion requires typing the exact model ID;
- dataset deletion requires typing the exact display name;
- deleting a dataset also removes every recording it has ever owned and its dependent models;
- deleting the active dataset activates one fresh empty replacement;
- deleting the active model leaves prediction disabled until another saved model is activated.

Raw recordings and generated models remain outside Git. Back up
`/home/team11/asl-glove-runtime` before a destructive cleanup. The legacy
roots remain byte-preserved and isolated from the fresh unified workflow.

## Run the dashboard on the Mac

To inspect the interface with clearly labeled generated data during UI development:

```bash
.venv/bin/python scripts/run_dashboard.py --demo
```

Then open <http://127.0.0.1:8000>. A full-width warning identifies demo mode, and the header says `DEMO / GENERATED`; this is never evidence that an ESP32 is connected.

For the real path, set `SERIAL_PORT` in the ignored `.env` file to the ESP32 device and omit `--demo`:

```bash
.venv/bin/python scripts/run_dashboard.py
```

The default bind is loopback-only. After transfer to the R4, use the verified
`asl-r4` host alias and controlled tunnel documented in the
[Mac dashboard connection](docs/mac-dashboard-connection.md) guide.

An explicit `--host 0.0.0.0` bind is reserved for a trusted local network and is not the default.

### Sensor-source safety

- `SENSOR_SOURCE=serial` is the default and requires a real `SERIAL_PORT`.
- Serial open/read failures remain serial failures; they never fall back to generated data.
- Reconnects use bounded backoff, and disconnect/stale state remains visible to downstream services.
- `SENSOR_SOURCE=demo` is deterministic development data and must be selected explicitly.
- On the R4, prefer the stable `/dev/serial/by-id/...` device path once the ESP32 is attached.

## Optional speech captions

Speech captions are an optional follow-on and remain outside Friday's primary
scope. They do not replace or simulate the real flex-sensor path. When
explicitly enabled, the R4 captures its USB microphone, sends short-lived audio
to OpenAI for transcription, and mirrors the in-memory text to the local
`/captions` dashboard and the directly connected LCD. Listening is off by
default; stopping clears the text and displays `NOT LISTENING`.

The API key stays in the R4's ignored `.env` file and may be left blank while
the hardware is checked. See the
[R4 speech-caption setup and verification guide](docs/r4-speech-captions.md)
for isolated deployment, Bookworm GPIO setup, wiring, diagnostics, launch,
rollback, and the real-hardware acceptance checklist.

## Project records

- [Design](docs/plans/2026-07-15-esp32-r4-dashboard-design.md)
- [Implementation plan](docs/plans/2026-07-15-esp32-r4-dashboard-implementation.md)
- [Optional R4 speech captions](docs/r4-speech-captions.md)
- [Task board](docs/TASKS.md)
- [ESP32 firmware setup](firmware/README.md)

Raw sensor recordings, local calibration profiles, generated models, `.env`, and secrets are excluded from Git.

## Legacy data preservation

Legacy schema-v1 migration is retired. Do not run
`scripts/migrate_dataset_registry.py`, and do not copy, convert, index, or
relabel existing A/B/C recordings or model artifacts for the unified workflow.
The application also performs no automatic migration at startup.

Keep the existing `recordings`, `datasets`, and `models` roots unchanged. A
unified deployment starts with fresh, isolated storage only:

```text
/home/team11/asl-glove-runtime/unified-v2/recordings
/home/team11/asl-glove-runtime/unified-v2/datasets
/home/team11/asl-glove-runtime/unified-v2/models
```

Hash the legacy roots before and after deployment and require byte-identical
results. Any difference is a failed rollout and requires rollback.
