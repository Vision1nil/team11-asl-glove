# Wrist Motion V2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an opt-in, button-driven wrist-motion path that resets MPU-6050 relative angles for every three-second capture and trains a Random Forest from 30 timesteps × 11 channels.

**Architecture:** Preserve the complete flex-only schema-v1/A-B-C workflow and its existing recordings/models. Add strict schema-v2 samples, a tokenized R4-to-ESP32 capture command, a separate immutable wrist-motion dataset/model path, and a separate offline dashboard page. The R4 starts the existing 500 ms neutral countdown, the ESP32 estimates gyro bias during that countdown, zeroes its integrated angles, publishes the requested capture token, and the R4 then selects exactly 30 future samples at 100 ms deadlines.

**Tech Stack:** Adafruit Feather ESP32-S3 Arduino firmware, MPU-6050 over I2C, USB CDC JSON Lines at 115200 baud, Python 3.11, FastAPI/WebSocket, NumPy, scikit-learn Random Forest, plain offline HTML/CSS/JavaScript, pytest, and Arduino CLI.

## Global Constraints

- The implementation worktree is `/home/team11/.config/superpowers/worktrees/asl-glove/first-imu-implementation` on the R4.
- The production flex path remains `five flex sensors -> ESP32 -> USB serial -> R4 -> FastAPI/WebSocket -> dashboard`.
- Schema v1, its exact golden wire line, v1 recording files, the active 10-feature A/B/C model, and all current dashboard routes remain compatible.
- MPU-6050 behavior remains opt-in with `ENABLE_MPU6050=0` as the checked default.
- Schema v2 contains five flex values, three bias-corrected angular velocities, and three recording-relative angles. It contains no accelerometer and no linear position.
- Each wrist model input is timestep-major and exactly `30 × 11 = 330` values.
- The initial implementation resets only when a human starts training or prediction. It does not add continuous rolling inference or a 100 ms autonomous reset.
- Training and prediction use the same reset-and-capture primitive.
- Raw wrist recordings are immutable, stored outside Git, and never mixed into the static `DATA_ROOT`.
- Train/holdout separation is recording-level. Adjacent rows from one recording never cross the split.
- Real serial remains authoritative. Demo data cannot silently satisfy an IMU reset.
- All behavior changes follow red-green TDD; the full Python suite and both firmware profiles must pass before completion.
- The R4 is always called the R4 in user-facing text.

---

### Task 1: Add the strict v2 packet and tokenized serial preparation contract

**Files:**
- Modify: `src/asl_glove/protocol.py`
- Modify: `src/asl_glove/sources.py`
- Modify: `src/asl_glove/hub.py`
- Modify: `src/asl_glove/capture.py`
- Modify: `src/asl_glove/web.py`
- Test: `tests/test_protocol.py`
- Test: `tests/test_sensor_sources.py`
- Test: `tests/test_hub.py`
- Test: `tests/test_capture.py`

**Interfaces:**
- `SensorPacket` keeps its existing constructor fields and adds defaulted `capture_id: int | None`, `gyro_mdps: tuple[int, int, int] | None`, and `angle_mdeg: tuple[int, int, int] | None`.
- Schema v1 requires all three new fields to be `None`.
- Schema v2 requires `message_type == "sample"` on the wire, a non-negative uint32 `capture_id`, exactly three signed integer `gyro_mdps` values in `[-500000, 500000]`, and exactly three signed integer `angle_mdeg` values in `[-2000000, 2000000]`.
- `MotionCapturePreparer` is a callable protocol with `prepare_motion_capture(timeout_s: float) -> int`; it returns the nonzero token acknowledged by the ESP32 or raises `SensorSourceError`.
- `SerialSensorSource.prepare_motion_capture(timeout_s=1.5) -> int` queues exactly `CAPTURE_START <token>\n` on the already-open serial connection, waits for a same-boot schema-v2 packet carrying that token, and never opens a second serial port.
- `CaptureController(..., required_schema_version=1, motion_preparer=None, capture_lock=None)` preserves v1 behavior by default. With `required_schema_version=2`, it emits the existing countdown event, awaits the preparer off-loop, waits for the matching token to reach `PacketFeed`, marks after that packet, and accepts only 30 subsequent packets with the same boot/token.

- [ ] **Step 1: Write failing protocol tests**

Add a representative v2 line:

```python
V2_PACKET_LINE = (
    '{"schema_version":2,"message_type":"sample","boot_id":305419896,'
    '"sequence":4382,"timestamp_ms":87640,"capture_id":41,'
    '"flex":[432,618,502,711,355],'
    '"gyro_mdps":[-850,125,3100],"angle_mdeg":[-25,10,84]}\n'
)
```

Assert that it parses to the additive fields, remains below 512 bytes, and rejects missing arrays, extra axes, booleans, floats, out-of-range values, accelerometer fields, or schema-v2 fields attached to schema v1. Retain the exact v1 fixture assertion unchanged.

- [ ] **Step 2: Verify protocol RED**

Run:

```bash
/home/team11/asl-glove/.venv/bin/python -m pytest tests/test_protocol.py -q
```

Expected: the new v2 tests fail because the parser and fields do not exist.

- [ ] **Step 3: Implement the minimal dual parser**

Use explicit `_parse_v1` and `_parse_v2` branches. Keep `SCHEMA_VERSION == 1` for legacy callers and add `MOTION_SCHEMA_VERSION = 2`. Reject any top-level key containing `accel` in v2. Store physical integers exactly as received; conversion to degrees happens only in motion feature extraction.

- [ ] **Step 4: Write failing source/capture tests**

Extend the serial fake with `write()` and `flush()`. Cover exact queued command bytes, nonzero/new token generation, short writes, disconnects, timeouts, same-boot acknowledgment, and no demo fallback. Add capture tests proving:

```text
ready check -> countdown event -> command -> matching-token acknowledgment
-> packet-feed mark -> 30 packets at 100 ms deadlines
```

Also prove v1 sends no command, stale tokens cannot enter the window, mixed tokens fail, and training/prediction can share one `asyncio.Lock`.

- [ ] **Step 5: Verify source/capture RED**

Run:

```bash
/home/team11/asl-glove/.venv/bin/python -m pytest \
  tests/test_sensor_sources.py tests/test_hub.py tests/test_capture.py -q
```

Expected: failures name the missing write queue, preparer, v2 dashboard fields, and schema gate.

- [ ] **Step 6: Implement source/capture preparation**

Keep all serial writes inside `SerialSensorSource.read_packet()` before `readline()`. Coordinate the caller and reader using `threading.Condition`; notify on every accepted packet and all disconnect/close paths. `CaptureController` must translate preparation failures to stable `CaptureError` codes and must not return a partial window.

- [ ] **Step 7: Verify Task 1 GREEN**

Run:

```bash
/home/team11/asl-glove/.venv/bin/python -m pytest \
  tests/test_protocol.py tests/test_sensor_sources.py tests/test_hub.py tests/test_capture.py -q
```

Expected: all selected tests pass and the original v1 tests remain unchanged.

### Task 2: Implement opt-in bias correction, angle integration, and v2 firmware

**Files:**
- Modify: `firmware/flex_reader/flex_reader.ino`
- Modify: `firmware/flex_reader/config.example.h`
- Modify: `firmware/README.md`
- Modify: `docs/sensor-protocol.md`
- Test: `tests/test_firmware_contract.py`

**Interfaces:**
- Disabled build keeps the current single schema-v1 `Serial.printf` byte contract.
- Enabled build recognizes `CAPTURE_START <uint32>\n` with a fixed command buffer and no `String`, `readStringUntil`, or `delay`.
- A new token collects exactly 25 gyro samples at the 50 Hz firmware rate. It averages bias per axis, sets all angles to zero, resets trapezoidal integration state, then publishes the requested token.
- Repeating the active or most recently completed token is idempotent.
- Enabled sample packets use `gyro_mdps` and `angle_mdeg` integer arrays, with no acceleration fields.

- [ ] **Step 1: Write failing firmware contract tests**

Require conditional MPU includes, checked 14-byte register reads, configured `0x68`, WHO_AM_I `0x68`, ±500 dps, 21 Hz filtering, 100 kHz I2C, a 25-sample calibration accumulator, fixed command buffer, token parsing, bias subtraction, trapezoidal integration, and the exact v2 field order. Forbid `accel`, `String`, `delay(`, Wi-Fi, Bluetooth, and any automatic three-second/100 ms reset timer.

- [ ] **Step 2: Verify firmware RED**

Run:

```bash
/home/team11/asl-glove/.venv/bin/python -m pytest tests/test_firmware_contract.py -q
```

Expected: the new production-IMU assertions fail while probe/v1 assertions still pass.

- [ ] **Step 3: Implement firmware**

Reuse the probe’s checked frame transaction and signed-axis decoding. Convert raw gyro at ±500 dps with `65.5 LSB/(degree/second)`, subtract the per-capture mean, emit `lroundf(corrected_dps * 1000.0f)`, and integrate the same corrected velocity at 50 Hz. Keep boot ID and sequence continuous across capture resets; only `capture_id` changes.

- [ ] **Step 4: Verify contracts and compile both modes**

Run:

```bash
/home/team11/asl-glove/.venv/bin/python -m pytest tests/test_firmware_contract.py -q
arduino-cli compile --profile flex_v1 firmware/flex_reader
arduino-cli compile --profile flex_imu_v2 firmware/flex_reader
```

Expected: contract tests and both builds pass. The checked default remains `flex_v1`.

### Task 3: Add immutable motion recordings and the exact 330-feature Random Forest

**Files:**
- Create: `src/asl_glove/motion.py`
- Create: `src/asl_glove/motion_recordings.py`
- Create: `src/asl_glove/motion_features.py`
- Create: `src/asl_glove/motion_dataset.py`
- Create: `src/asl_glove/motion_modeling.py`
- Create: `src/asl_glove/motion_model_store.py`
- Test: `tests/test_motion_recordings.py`
- Test: `tests/test_motion_features.py`
- Test: `tests/test_motion_dataset.py`
- Test: `tests/test_motion_modeling.py`
- Test: `tests/test_motion_model_store.py`

**Interfaces:**
- `MOTION_LABELS = ("MILK", "NEUTRAL", "OTHER")`, `MOTION_REQUIRED_SAMPLES = 30`, `MOTION_FEATURE_COUNT = 330`.
- Motion CSV header is exactly `boot_id,sequence,timestamp_ms,capture_id,thumb,index,middle,ring,pinky,gyro_x_mdps,gyro_y_mdps,gyro_z_mdps,angle_x_mdeg,angle_y_mdeg,angle_z_mdeg`.
- Feature order is timestep-major: five flex values divided by 4095, three gyro values divided by 1000, and three angle values divided by 1000 for t00 through t29.
- The model requires at least five recordings per class and holds out two whole recordings per class using a deterministic recording-ID hash.
- Model artifacts are immutable directories with SHA-256-bound `manifest.json`/`model.joblib` plus an atomic `current.json` pointer. They require the exact three labels and 330 feature names.

- [ ] **Step 1: Write failing recording/feature tests**

Create deterministic in-memory v2 packets for one token. Assert atomic round-trip, exact CSV/metadata, rejection of mixed boot/token/schema/sample counts, and exact positions:

```text
features[0:11] == t00 channels
features[11:22] == t01 channels
len(features) == len(feature_names) == 330
```

- [ ] **Step 2: Verify recording/feature RED**

Run:

```bash
/home/team11/asl-glove/.venv/bin/python -m pytest \
  tests/test_motion_recordings.py tests/test_motion_features.py -q
```

- [ ] **Step 3: Implement recording/feature modules and verify GREEN**

Store integers exactly; never rewrite an existing destination. Normalize only while deriving model features.

- [ ] **Step 4: Write failing dataset/model/store tests**

Prove invalid entries are reported, fingerprints are order-independent, split members never overlap, every recording appears in exactly one split, estimator input is `(recordings, 330)`, confidence below `0.60` yields `UNCERTAIN`, and static 10-feature or wrong-label artifacts are rejected.

- [ ] **Step 5: Verify dataset/model/store RED**

Run:

```bash
/home/team11/asl-glove/.venv/bin/python -m pytest \
  tests/test_motion_dataset.py tests/test_motion_modeling.py \
  tests/test_motion_model_store.py -q
```

- [ ] **Step 6: Implement dataset/model/store and verify Task 3 GREEN**

Run all five motion test files and expect all to pass.

### Task 4: Add the isolated motion workflow, API, and offline dashboard page

**Files:**
- Create: `src/asl_glove/motion_workflows.py`
- Create: `src/asl_glove/static/motion.html`
- Create: `src/asl_glove/static/motion.js`
- Modify: `src/asl_glove/hub.py`
- Modify: `src/asl_glove/settings.py`
- Modify: `src/asl_glove/launcher.py`
- Modify: `src/asl_glove/web.py`
- Modify: `src/asl_glove/static/index.html`
- Modify: `src/asl_glove/static/styles.css`
- Modify: `.env.example`
- Modify: `README.md`
- Test: `tests/test_motion_workflows.py`
- Test: `tests/test_settings.py`
- Test: `tests/test_launcher.py`
- Test: `tests/test_workflow_web.py`
- Test: `tests/test_static_dashboard.py`

**Interfaces:**
- Motion workflow is enabled only when both absolute `MOTION_DATA_ROOT` and `MOTION_MODEL_ROOT` are configured.
- New endpoints are `POST /api/motion/sessions`, `POST /api/motion/captures/training`, `POST /api/motion/model/train`, and `POST /api/motion/captures/prediction`.
- New page route is `/motion`.
- WebSocket state uses a top-level `motion` section with `enabled`, `session_id`, dataset counts, model status, workflow progress, and prediction.
- The page contains no external CDN, framework, client-side capture timer, or hidden demo fallback.

- [ ] **Step 1: Write failing workflow/API/UI/settings tests**

Cover one-operation-at-a-time behavior, both training and prediction invoking the same schema-v2 `CaptureController`, immutable recording save, model training readiness, prediction payload, missing-root 503 behavior, strict request labels, page assets, shared WebSocket use, and server-owned progress.

- [ ] **Step 2: Verify Task 4 RED**

Run the six named test files. Expected failures name absent settings, routes, workflow, state, and assets.

- [ ] **Step 3: Implement the motion workflow and composition**

Create static and motion `CaptureController` instances with one shared `asyncio.Lock`. Static requires schema v1; motion requires schema v2 and the real serial preparer. Initialize/shutdown both workflows in the FastAPI lifespan. Leave every existing static endpoint unchanged.

- [ ] **Step 4: Implement the motion page**

Provide controls for New session, class selection, Record 3 seconds, Train model, and Start Prediction. Render the existing 500 ms/30-sample progress from WebSocket state. Explain that the wrist must stay neutral during the countdown.

- [ ] **Step 5: Verify Task 4 GREEN**

Run the focused test set, then:

```bash
/home/team11/asl-glove/.venv/bin/python -m pytest -q
/home/team11/asl-glove/.venv/bin/python -m ruff check src tests
/home/team11/asl-glove/.venv/bin/python -m ruff format --check src tests
```

Expected: the complete suite passes; lint and formatting checks are clean.

### Task 5: Deploy the opt-in feature build and verify real hardware

**Files:**
- Modify only the ignored worktree file: `firmware/flex_reader/config.h`
- Use runtime roots outside Git: `/home/team11/asl-glove-runtime/motion/recordings` and `/home/team11/asl-glove-runtime/motion/models`

**Interfaces:**
- Do not alter canonical `main`, its `.env`, its runtime data, or its active model.
- Stop the canonical dashboard before opening/flashing the serial device.
- Start the feature dashboard from the feature worktree with explicit real-serial and motion-root environment values.

- [ ] **Step 1: Re-verify port and build**

Run `arduino-cli board list`, compile the enabled profile, and verify the expected Feather/port immediately before upload.

- [ ] **Step 2: Flash the enabled firmware**

Set `ENABLE_MPU6050 1` only in the ignored feature-worktree `config.h`, upload `flex_imu_v2`, rediscover the runtime port, and never copy this ignored config into Git.

- [ ] **Step 3: Start the feature dashboard on real serial**

Configure the two motion roots outside the checkout and run the dashboard with `SENSOR_SOURCE=serial`. Confirm `/api/status` reports `simulated=false`, fresh schema-v2 packets, and zero increasing malformed count.

- [ ] **Step 4: Exercise real button reset**

Trigger one motion capture through the HTTP endpoint. Verify:

- the ESP32 returns the requested nonzero token after the neutral countdown;
- the captured window contains exactly 30 future packets with one boot ID/token;
- first angles are near zero and stationary three-second drift is materially lower than the prior uncorrected approximately 12-degree X drift;
- no accelerometer or linear-position field is present;
- no runtime recording is saved during a prediction-only smoke check.

- [ ] **Step 5: Verify motion response without fabricating training data**

If no person is present to move the glove, stop after the stationary reset proof and leave the motion page ready for real Milk/Neutral/Other recordings. Do not generate fake recordings or train a misleading real model.

- [ ] **Step 6: Final verification**

Re-run the full Python suite, both firmware compiles, `git diff --check`, confirm the feature worktree is clean except intended committed changes, and confirm canonical `main` plus its dataset/model fingerprints remain unchanged.
