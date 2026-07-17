# ESP32 to R4 Dashboard Implementation Plan

> **Execution rule:** Implement this plan task-by-task with test-driven development and verify each checkpoint before moving on.

**Goal:** Build a reproducible ESP32-to-R4 flex-sensor pipeline with recording, measured KNN-versus-Random-Forest selection, guarded inference, and a basic local dashboard.

**Architecture:** The ESP32 emits versioned newline-delimited JSON over USB serial. A small Python package on the R4 owns validation, calibration, recordings, features, inference confirmation, and a broadcast sensor hub. FastAPI serves an offline static dashboard and streams state through a WebSocket.

**Tech Stack:** ESP32 Arduino framework, Python 3.11, PySerial, NumPy, scikit-learn, joblib, FastAPI, Uvicorn with an explicit WebSocket transport, plain HTML/CSS/JavaScript, pytest.

---

### Task 0: Source-of-truth, GitHub, and R4 bootstrap

**Files:**
- Modify: Google master plan
- Modify: `docs/plans/2026-07-15-esp32-r4-dashboard-design.md`
- Create: `docs/TASKS.md`

**Step 1:** Record the confirmed ESP32/R4 split, Gill003 audit, deferred scope, pin-placeholder rule, and Checkpoint A in the master plan and local docs.

**Step 2:** Create a private GitHub repository named `team11-asl-glove`, connect it as `origin`, and push `main` plus the feature branch without committing secrets or raw recordings.

**Step 3:** Audit the R4 read-only. Repair or reimage any unhealthy storage before installing anything. Only after clean filesystem and systemd checks, create the project virtual environment and keep the service disabled until the app has passed local tests.

**Step 4:** Commit with `docs: lock ESP32 R4 execution plan`.

### Task 1: Repository and Python tooling

**Files:**
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `.env.example`
- Create locally but do not commit: `.env`
- Create: `src/asl_glove/__init__.py`
- Create: `src/asl_glove/settings.py`
- Create: `tests/test_settings.py`
- Create: `data/raw/.gitkeep`
- Create: `data/calibration/.gitkeep`
- Create: `models/.gitkeep`

**Step 1: Write failing settings tests**

Specify blank pin placeholders, all-five-or-none validation, unique pin validation, explicit `serial` versus `demo` source selection, and serial as the default.

**Step 2: Verify RED**

Run `python -m pytest tests/test_settings.py -v` and verify the missing module causes failure.

**Step 3: Implement the scaffold**

Write `pyproject.toml`, the settings loader, tracked `.env.example`, ignored local `.env` with blank `FLEX_PIN_*` values, package directories, and ignored-data placeholders.

**Step 4:** Create a virtual environment, install the project in editable development mode, and verify the focused test plus full suite.

**Step 5:** Commit with `chore: bootstrap ESP32 R4 project`.

### Task 2: Versioned sensor packet parser

**Files:**
- Create: `tests/test_protocol.py`
- Create: `src/asl_glove/protocol.py`
- Create: `docs/sensor-protocol.md`

**Step 1: Write failing tests**

Cover a valid version-1 packet, wrong flex count, unsupported schema version, out-of-range ADC reading, invalid JSON, and ignored future fields.

**Step 2: Verify RED**

Run `python -m pytest tests/test_protocol.py -v`. Expect import or symbol failures because the parser does not exist.

**Step 3: Implement minimally**

Create immutable `SensorPacket` and `parse_sensor_packet(line)` behavior with a startup `boot_id`, five integer flex values in the ESP32 12-bit range, unsigned 32-bit sequence/timestamp fields, and actionable errors.

**Step 4: Verify GREEN**

Run the focused test and then the full suite.

**Step 5:** Document the exact wire packet and commit with `feat: define ESP32 sensor protocol`.

### Task 3: Direction-safe calibration

**Files:**
- Create: `tests/test_calibration.py`
- Create: `src/asl_glove/calibration.py`

**Step 1: Write failing tests**

Cover increasing sensors, decreasing sensors, clamping, five-channel validation, too-small spans, JSON round-trip, and stable calibration identifiers.

**Step 2: Verify RED**

Run `python -m pytest tests/test_calibration.py -v` and verify missing behavior causes the failure.

**Step 3: Implement minimally**

Add `FingerCalibration`, `CalibrationProfile`, `normalize_packet`, and JSON persistence helpers.

**Step 4: Verify GREEN**

Run focused and full tests.

**Step 5:** Commit with `feat: add flex sensor calibration`.

### Task 4: Recording storage and feature extraction

**Files:**
- Create: `tests/test_recordings.py`
- Create: `tests/test_features.py`
- Create: `src/asl_glove/recordings.py`
- Create: `src/asl_glove/features.py`

**Step 1: Write failing tests**

Specify immutable recording folders, required metadata, CSV raw rows, median/std feature order, transition trimming, and rejection of too-short windows.

**Step 2: Verify RED**

Run both focused files and confirm missing modules/symbols fail.

**Step 3: Implement minimally**

Save one sidecar metadata JSON and one raw CSV per recording. Return a named ten-value feature vector from calibrated stable rows.

**Step 4: Verify GREEN**

Run focused and full tests.

**Step 5:** Commit with `feat: store recording-level training data`.

### Task 5: Session-held-out model comparison

**Files:**
- Create: `tests/test_modeling.py`
- Create: `src/asl_glove/modeling.py`
- Create: `scripts/train_model.py`

**Step 1: Write failing tests**

Verify that the requested test session is excluded from training, KNN and Random Forest use the same split, metrics include per-class values and confusion matrix, the winner is selected by an explicit rule, artifact metadata contains schema/features/labels/model type/library versions, and path trust plus the sidecar hash are checked before any joblib deserialization. An untrusted, mismatched, or tampered artifact must be rejected without calling `joblib.load`.

**Step 2: Verify RED**

Run `python -m pytest tests/test_modeling.py -v`.

**Step 3: Implement minimally**

Train documented KNN and Random Forest configurations, record macro F1, neutral false activations, artifact size, and R4-compatible timing data, then save the selected versioned joblib bundle plus a readable comparison report and thin CLI.

**Step 4: Verify GREEN**

Run focused and full tests.

**Step 5:** Commit with `feat: compare recording-level baseline models`.

### Task 6: Confirmation, cooldown, and neutral reset

**Files:**
- Create: `tests/test_confirmation.py`
- Create: `src/asl_glove/confirmation.py`

**Step 1: Write failing tests**

Cover confidence rejection, consecutive agreement, candidate reset, exactly one confirmation while held, cooldown, neutral requirement, and re-arming after neutral.

**Step 2: Verify RED**

Run `python -m pytest tests/test_confirmation.py -v`.

**Step 3: Implement minimally**

Implement a timestamp-driven state machine with no sleeping in domain logic.

**Step 4: Verify GREEN**

Run focused and full tests.

**Step 5:** Commit with `feat: stabilize live predictions`.

### Task 7: Serial and explicit demo sources

**Files:**
- Create: `tests/test_sensor_sources.py`
- Create: `src/asl_glove/sources.py`
- Create: `scripts/inspect_sensors.py`

**Step 1: Write failing tests**

Cover line parsing, malformed-line counters, sequence gaps, counter rollover, `boot_id` restart handling, stale-state detection from host receive time, clean close, and an explicitly named deterministic demo source.

**Step 2: Verify RED**

Run `python -m pytest tests/test_sensor_sources.py -v`.

**Step 3: Implement minimally**

Create `SerialSensorSource` as the runtime default and `DemoSensorSource` only for development/testing. Add a CLI that prints real serial values and errors.

**Step 4: Verify GREEN**

Run focused and full tests.

**Step 5:** Commit with `feat: read ESP32 sensor stream`.

### Task 8: FastAPI sensor hub and WebSocket

**Files:**
- Create: `tests/test_web.py`
- Create: `src/asl_glove/hub.py`
- Create: `src/asl_glove/web.py`
- Create: `scripts/run_dashboard.py`

**Step 1: Write failing tests**

Cover health/status JSON, static index delivery, initial WebSocket snapshot, live broadcast, disconnected state, and unavailable calibration/model states.

**Step 2: Verify RED**

Run `python -m pytest tests/test_web.py -v`.

**Step 3: Implement minimally**

Create the in-process state hub, application factory, WebSocket endpoint, static mount, and serial-by-default dashboard command with explicit `--demo` mode. Declare a WebSocket server backend directly because Starlette's in-process test client does not prove that Uvicorn can perform a real network upgrade. Bind to loopback by default; document an SSH tunnel for normal R4 access and make any LAN-wide bind explicit.

**Step 4: Verify GREEN**

Run focused and full tests.

**Step 5:** Commit with `feat: stream R4 sensor state to dashboard`.

### Task 9: Offline operational dashboard

**Files:**
- Create: `tests/test_static_dashboard.py`
- Create: `src/asl_glove/static/index.html`
- Create: `src/asl_glove/static/styles.css`
- Create: `src/asl_glove/static/app.js`
- Modify: `pyproject.toml`

**Step 1: Write failing tests**

Verify required landmark IDs, five finger channels, calibration/collection/prediction regions, local assets only, no gradients, and a visible disconnected state.

**Step 2: Verify RED**

Run `python -m pytest tests/test_static_dashboard.py -v`.

**Step 3: Implement minimally**

Build the split-pane lab console with semantic HTML, responsive CSS, accessible focus states, Canvas traces, WebSocket reconnect behavior, packet-rate/status display, and reduced-motion support. Package every asset inside `asl_glove` so a non-editable wheel install serves the same offline interface as the source checkout.

**Step 4: Verify GREEN**

Run focused and full tests.

**Step 5: Visual verification**

Launch explicit demo mode, open the dashboard in the local browser, and inspect desktop and narrow layouts for clipping, hierarchy, stale status, and trace behavior.

**Step 6:** Commit with `feat: add live flex sensor dashboard`.

### Task 10: ESP32 firmware

**Files:**
- Create: `firmware/flex_reader/flex_reader.ino`
- Create: `firmware/flex_reader/config.example.h`
- Create: `firmware/README.md`

**Step 1: Extend protocol tests with an exact firmware packet fixture**

Add a representative output line and watch the focused test fail if its contract differs.

**Step 2: Implement firmware**

Use configurable ADC1 pins, 12-bit resolution, 50 Hz scheduling without blocking delays, a startup `boot_id`, unsigned 32-bit sequence/timestamp values, and 115200 baud newline JSON.

**Step 3: Verify contract tests**

Run the protocol suite and full Python suite.

**Step 4: Compile when hardware identity is known**

Run Arduino CLI with the exact connected board FQBN. If the ESP32 is still absent, document compilation as the remaining hardware verification rather than claiming success.

**Step 5:** Commit with `feat: add ESP32 flex sensor firmware`.

### Task 11: End-to-end commands and verification

**Files:**
- Modify: `README.md`
- Modify: `docs/sensor-protocol.md`
- Create: `scripts/calibrate.py`
- Create: `scripts/collect_data.py`
- Create: `scripts/run_inference.py`

**Step 1: Add CLI contract tests**

Verify `--help`, missing-device errors, explicit demo labeling, and safe output locations.

**Step 2: Implement thin command wrappers**

Keep all reusable behavior in the package.

**Step 3: Run automated verification**

Run `python -m pytest -v`, `ruff check .`, and `ruff format --check .`.

**Step 4: Run local end-to-end demo verification**

Start the dashboard in explicit demo mode, connect a browser, verify WebSocket updates and reconnect behavior, and confirm no external assets are requested.

**Step 5: Run hardware verification when attached**

Identify the ESP32 serial port and exact FQBN, compile/flash firmware, inspect all five channels, connect the ESP32 to the R4, and repeat the dashboard smoke test with the real serial source.

**Step 6:** Commit with `docs: add repeatable ESP32 and R4 workflow`.

## Checkpoint boundaries

### Checkpoint A: hardware-to-dashboard foundation

Complete Tasks 0-4 and 7-10 far enough to prove the real contracts, storage boundary, API, WebSocket, dashboard, and R4 deployment. A deterministic demo source is permitted for automated and browser verification only when it is visibly labeled and explicitly selected. If no ESP32 is attached, firmware compilation, flashing, live ADC validation, and real serial ingestion remain clearly reported hardware checks.

### Checkpoint B: measured recognition baseline

After physical wiring is verified, collect multiple complete recording sessions for four to five classes plus neutral. Complete Tasks 5-6 and select KNN or Random Forest from held-out results. Do not proceed from a random row split or a single collection session.

### Checkpoint C: Friday acceptance

Run the full real path on the R4, measure recognition quality, false activations, disconnect behavior, and end-to-end latency, then document what passed and what remains. Two-way audio/display features begin only after this checkpoint and are not part of this implementation plan.
