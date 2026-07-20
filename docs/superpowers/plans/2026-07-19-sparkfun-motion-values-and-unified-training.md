# SparkFun Motion Values and Unified Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Connect the identity-verified SparkFun LSM6 IMU to the real ESP32/R4 path, show live gyro/angle/acceleration values on Motion, and make the primary Train/Predict workflow use exactly 30x11 inputs.

**Architecture:** Extend schema v2 with optional display-only `accel_mg`, keep recordings and features on explicit 11-channel allowlists, replace the separate motion workflow with one schema-v2 primary workflow, and isolate the LSM6DS0/LSM6DSO register maps behind compile-time firmware backends. Preserve flex-v1 and MPU6050 as explicit rollback profiles until end-to-end hardware verification passes.

**Tech Stack:** Adafruit Feather ESP32-S3 Arduino firmware, I2C/`Wire`, USB CDC JSON Lines at 115200 baud, Python 3.11, FastAPI, WebSocket, NumPy, scikit-learn Random Forest, plain offline HTML/CSS/JavaScript, pytest, Node test runner, Ruff, Arduino CLI 1.5.1, ESP32 core 3.3.10.

## Global Constraints

- R4 means the Raspberry Pi 4 Model B at `team11@10.103.208.26`.
- Keep the real flex -> ESP32 -> USB -> R4 -> FastAPI/WebSocket -> dashboard path.
- Simulation must remain explicit and cannot mutate recordings or models.
- Keep flex ADC pins and IMU SDA/SCL/address configurable.
- Schema v1 and legacy artifact roots remain unchanged.
- Training input is exactly 30 timesteps x 11 channels; acceleration is display-only.
- Use recording-level train/test splits.
- Raw recordings are immutable and stay out of Git.
- Use test-driven development for every behavior change.
- Keep the dashboard offline-first, restrained, gradient-free, and free of external CDNs.

---

### Task 1: Add display-only acceleration to schema v2

**Files:**
- Modify: `src/asl_glove/protocol.py`
- Modify: `src/asl_glove/hub.py`
- Modify: `docs/sensor-protocol.md`
- Test: `tests/test_protocol.py`
- Test: `tests/test_hub.py`

**Interfaces:**
- Produces: `SensorPacket.accel_mg: tuple[int, int, int] | None`
- Produces: WebSocket `packet.accel_mg: list[int]`
- Preserves: all required schema-v2 gyro/angle fields and exact schema-v1 behavior

- [ ] **Step 1: Write failing parser tests**

Add a valid packet with `"accel_mg":[12,-31,1004]` and assert the parsed
tuple. Add focused failures for wrong length, booleans, floats, and values
outside `[-16000, 16000]`. Replace the old blanket acceleration rejection
with an assertion that schema v1 still rejects `accel_mg`.

- [ ] **Step 2: Verify the parser tests fail for the missing field**

Run:

```bash
.venv/bin/python -m pytest tests/test_protocol.py -q
```

Expected: failures show that schema v2 rejects acceleration and
`SensorPacket` lacks `accel_mg`.

- [ ] **Step 3: Implement the minimal parser contract**

Add:

```python
ACCEL_MG_LIMIT = 16_000

@dataclass(frozen=True)
class SensorPacket:
    schema_version: int
    boot_id: int
    sequence: int
    timestamp_ms: int
    flex: tuple[int, int, int, int, int]
    capture_id: int | None = None
    gyro_mdps: tuple[int, int, int] | None = None
    angle_mdeg: tuple[int, int, int] | None = None
    accel_mg: tuple[int, int, int] | None = None
```

Parse `accel_mg` only when present in schema v2 with the existing signed
three-vector validator. Remove the substring-based acceleration ban. Keep
schema-v1 forbidden fields explicit.

- [ ] **Step 4: Write and verify a failing hub serialization test**

Assert that a packet with acceleration produces:

```python
"accel_mg": [12, -31, 1004]
```

Run:

```bash
.venv/bin/python -m pytest tests/test_hub.py -q
```

- [ ] **Step 5: Serialize acceleration and run the focused green suite**

Add `accel_mg` beside `gyro_mdps` and `angle_mdeg` in the hub packet
snapshot. Run:

```bash
.venv/bin/python -m pytest tests/test_protocol.py tests/test_hub.py tests/test_web.py -q
```

- [ ] **Step 6: Document the additive field**

Update the schema-v2 example, range, units, optional compatibility behavior,
and explicit recording/model exclusion in `docs/sensor-protocol.md`.

### Task 2: Replace Motion controls with a numeric instrument

**Files:**
- Modify: `src/asl_glove/static/motion.html`
- Modify: `src/asl_glove/static/motion.js`
- Modify: `src/asl_glove/static/styles.css`
- Modify: `tests/motion_dashboard_dom.test.mjs`
- Modify: `tests/test_static_dashboard.py`
- Modify: `tests/test_motion_web.py`

**Interfaces:**
- Consumes: WebSocket `state.packet` with `gyro_mdps`, `angle_mdeg`, and
  `accel_mg`
- Produces: read-only X/Y/Z table values at no more than 10 Hz
- Removes: every browser call to `/api/motion/*`

- [ ] **Step 1: Write failing static and DOM tests**

Require IDs for nine value cells:

```text
motion-gyro-x/y/z
motion-angle-x/y/z
motion-accel-x/y/z
```

Assert that session, record, train, predict, progress, label, model, result,
and count controls are absent. Assert the script contains no
`/api/motion/`, `CAPTURE_START`, or request helper use.

- [ ] **Step 2: Verify the Motion tests fail**

Run:

```bash
.venv/bin/python -m pytest tests/test_static_dashboard.py tests/test_motion_web.py -q
node --test tests/motion_dashboard_dom.test.mjs
```

Expected: failures identify the old workflow controls and missing telemetry
cells.

- [ ] **Step 3: Implement the semantic values-only HTML**

Keep the shared header/nav/source block. Replace the body controls with one
table whose columns are:

```text
Sensor axis | Angular velocity (deg/s) | Relative angle (deg) | Acceleration (g)
```

Use ordinary table cells, not ARIA live regions.

- [ ] **Step 4: Implement strict, throttled rendering**

In `motion.js`, add pure helpers that:

```javascript
const vector3 = (value) =>
  Array.isArray(value) &&
  value.length === 3 &&
  value.every((item) => Number.isFinite(item))
    ? value
    : null;
```

Gate on real, connected, non-stale schema-v2 state. Divide gyro/angle by
`1000`, acceleration by `1000`, format angular values to two decimals and
acceleration to three, deduplicate `boot_id:sequence`, and throttle visible
writes to 100 ms. Clear all cells to `—` on invalid state or disconnect.

- [ ] **Step 5: Add restrained table styling**

Reuse existing palette and typography. Add responsive overflow and tabular
number alignment without gradients, external assets, cards-inside-cards, or
badge styling.

- [ ] **Step 6: Run the focused green suite**

```bash
.venv/bin/python -m pytest tests/test_static_dashboard.py tests/test_motion_web.py -q
node --test tests/motion_dashboard_dom.test.mjs
```

### Task 3: Add a reversible LSM6 identity probe and firmware backends

**Files:**
- Create: `firmware/lsm6_probe/lsm6_probe.ino`
- Create: `firmware/lsm6_probe/sketch.yaml`
- Modify: `firmware/flex_reader/config.example.h`
- Modify: `firmware/flex_reader/flex_reader.ino`
- Modify: `firmware/flex_reader/sketch.yaml`
- Modify: `firmware/README.md`
- Test: `tests/test_firmware_contract.py`

**Interfaces:**
- Produces: diagnostic JSON with address, register `0x0F`, identity byte, and
  exact `lsm6ds0` or `lsm6dso` variant
- Produces: schema-v2 `accel_mg[3]` from the selected production backend
- Preserves: flex-v1 output and existing MPU6050 rollback behavior

- [ ] **Step 1: Write failing source-contract tests**

Require:

```text
IMU_BACKEND_NONE
IMU_BACKEND_MPU6050
IMU_BACKEND_LSM6DS0
IMU_BACKEND_LSM6DSO
IMU_SDA_PIN
IMU_SCL_PIN
IMU_I2C_ADDRESS
```

Require probe reads only `0x0F` at `0x6A/0x6B`, maps `0x68` to DS0 and `0x6C`
to DSO, and refuses unknown or multiple matches. Require separate compile
profiles and checked six-byte little-endian gyro/accelerometer bursts.

- [ ] **Step 2: Verify firmware contract tests fail**

```bash
.venv/bin/python -m pytest tests/test_firmware_contract.py -q
```

- [ ] **Step 3: Implement the diagnostic probe**

The probe initializes configurable `Wire` pins, scans only `0x6A` and
`0x6B`, reads `WHO_AM_I` at `0x0F`, and emits newline-delimited diagnostic
JSON. It never emits production schema packets and never guesses a driver.

- [ ] **Step 4: Implement compile-time production adapters**

Use these verified register contracts:

```text
LSM6DS0: WHO 0x0F/0x68, CTRL_REG1_G 0x10 = 0x68,
         CTRL_REG6_XL 0x20 = 0x00, CTRL_REG8 0x22 = 0x44,
         gyro 0x18, accel 0x28
LSM6DSO: WHO 0x0F/0x6C, CTRL1_XL 0x10 = 0x40,
         CTRL2_G 0x11 = 0x44, CTRL3_C 0x12 = 0x44,
         gyro 0x22, accel 0x28
```

Decode little-endian signed axes. Convert with 17.5 mdps/LSB and
0.061 mg/LSB. Reuse capture-token parsing, stationary bias, trapezoidal
integration, clamping, and scheduler code.

- [ ] **Step 5: Add non-blocking recovery**

On initialization or frame failure, mark the IMU unavailable, invalidate
capture readiness, emit no schema-v2 sample, and retry identity/configuration
once per 1000 ms. After recovery, require a fresh `CAPTURE_START` before a
recording can be accepted.

- [ ] **Step 6: Emit acceleration without changing model fields**

Append:

```json
"accel_mg":[12,-31,1004]
```

to schema-v2 samples while preserving all existing fields and maximum
512-byte framing.

- [ ] **Step 7: Run firmware contract tests**

```bash
.venv/bin/python -m pytest tests/test_firmware_contract.py -q
```

### Task 4: Harden the shared schema-v2 capture contract

**Files:**
- Modify: `src/asl_glove/capture.py`
- Modify: `src/asl_glove/sources.py`
- Test: `tests/test_capture.py`
- Test: `tests/test_sensor_sources.py`

**Interfaces:**
- Consumes: fresh real schema-v2 packets and serial reset acknowledgments
- Produces: exactly 30 validated packets for either recording or prediction

- [ ] **Step 1: Write failing capture tests**

Add independent tests that reject:

- simulated sources;
- increased missing, duplicate, out-of-order, malformed, or restart counters;
- equal or backward device timestamps;
- wrong boot ID or capture token;
- malformed flex/gyro/angle vectors.

Keep a passing case with ordinary 50 Hz wire sequence gaps selected at 10 Hz.

- [ ] **Step 2: Verify RED**

```bash
.venv/bin/python -m pytest tests/test_capture.py tests/test_sensor_sources.py -q
```

- [ ] **Step 3: Implement the minimal gates**

Snapshot all transport counters before countdown, compare after each selected
packet, require `source.simulated is False`, and use strict modular-forward
checks for sequence and timestamp. Do not require contiguous sequence values.

- [ ] **Step 4: Verify GREEN**

```bash
.venv/bin/python -m pytest tests/test_capture.py tests/test_sensor_sources.py -q
```

### Task 5: Make recordings and features explicitly 30x11

**Files:**
- Modify: `src/asl_glove/motion.py`
- Modify: `src/asl_glove/motion_recordings.py`
- Modify: `src/asl_glove/motion_features.py`
- Modify: `src/asl_glove/motion_modeling.py`
- Modify: `tests/motion_fixtures.py`
- Modify: `tests/test_motion_recordings.py`
- Modify: `tests/test_motion_features.py`
- Modify: `tests/test_motion_modeling.py`

**Interfaces:**
- Produces: raw schema-v2 recording with 30 ordered samples and exactly
  11 model channels
- Produces: `unified-window-v2` with exactly 330 timestep-major features
- Excludes: acceleration from CSV, hashes, feature names, matrices, and
  estimator input

- [ ] **Step 1: Write failing acceleration-exclusion and ordering tests**

Construct packets containing `accel_mg` and assert:

```python
len(feature_names) == 330
len(feature_values) == 330
all("accel" not in name for name in feature_names)
```

Assert the first timestep is five calibrated flex values followed by gyro
X/Y/Z and angle X/Y/Z. Assert raw CSV headers contain no acceleration fields.

- [ ] **Step 2: Verify RED**

```bash
.venv/bin/python -m pytest \
  tests/test_motion_recordings.py \
  tests/test_motion_features.py \
  tests/test_motion_modeling.py -q
```

- [ ] **Step 3: Bind recordings to calibration and IMU profile**

Require immutable metadata fields:

```text
calibration_id
imu_profile_id
recording_schema_version = 2
```

Explicitly serialize only flex, gyro, and angle values. Reject mixed
calibration/profile datasets.

- [ ] **Step 4: Use active flex calibration**

Replace `/4095` motion scaling with the active five-channel calibration,
clipped to `[0, 1]`. Keep gyro/angle division by `1000`.

- [ ] **Step 5: Verify GREEN and recording-level split**

```bash
.venv/bin/python -m pytest \
  tests/test_motion_recordings.py \
  tests/test_motion_features.py \
  tests/test_motion_modeling.py -q
```

Assert train/test IDs are disjoint recording IDs and no adjacent rows are
split independently.

### Task 6: Consolidate datasets, models, and runtime into one six-label workflow

**Files:**
- Modify: `src/asl_glove/dataset_registry.py`
- Modify: `src/asl_glove/model_artifacts.py`
- Modify: `src/asl_glove/workflows.py`
- Modify: `src/asl_glove/launcher.py`
- Modify: `src/asl_glove/settings.py`
- Modify: `src/asl_glove/hub.py`
- Modify: `src/asl_glove/web.py`
- Modify: `tests/test_dataset_registry.py`
- Modify: `tests/test_model_artifacts.py`
- Modify: `tests/test_workflows.py`
- Modify: `tests/test_launcher.py`
- Modify: `tests/test_settings.py`
- Modify: `tests/test_web.py`
- Modify: `tests/test_workflow_web.py`
- Modify: `tests/test_motion_web.py`

**Interfaces:**
- Produces: one primary label tuple
  `("A", "B", "C", "MILK", "NEUTRAL", "OTHER")`
- Produces: one schema-v2 capture coordinator for Train and Predict
- Removes: runtime `/api/motion/*` endpoints and separate motion state

- [ ] **Step 1: Write failing six-label and composition tests**

Require one label tuple across recording validation, dataset counts, training
metrics, model class order, prediction probabilities, and API responses.
Assert the launcher creates exactly one primary controller with
`required_schema_version=2` and the real serial reset preparer.

- [ ] **Step 2: Write failing artifact-binding tests**

Require version-2 artifacts to validate exact feature names, six labels,
calibration ID, IMU profile ID, dataset fingerprint, recording membership,
classifier classes, and a 6x6 confusion matrix. Assert legacy artifacts are
reported incompatible without deserialization or mutation.

- [ ] **Step 3: Write failing storage-isolation tests**

Require pairwise non-overlap among unified recording, dataset, and model
roots and reject equality, nesting, or symlink resolution into every legacy
root.

- [ ] **Step 4: Verify the consolidated tests fail**

```bash
.venv/bin/python -m pytest \
  tests/test_dataset_registry.py \
  tests/test_model_artifacts.py \
  tests/test_workflows.py \
  tests/test_launcher.py \
  tests/test_settings.py \
  tests/test_web.py \
  tests/test_workflow_web.py \
  tests/test_motion_web.py -q
```

- [ ] **Step 5: Implement versioned unified artifacts**

Advance new primary raw recording, dataset revision, model manifest, metrics,
and active pointer shapes to version 2. Bootstrap an empty
`Unified flex + gyro` dataset in isolated roots; copy no legacy recording.

- [ ] **Step 6: Compose one primary workflow**

Reuse the validated 30x11 recording, feature, split, fitting, and model-store
logic behind the mature named-dataset/model APIs. Remove the separate motion
coordinator from launcher and hub composition.

- [ ] **Step 7: Remove separate motion mutation endpoints**

Keep `GET /motion`; make every `/api/motion/*` route return 404 by removing
its registration. Train and Predict remain the only recording/model
surfaces.

- [ ] **Step 8: Verify GREEN**

Run the focused command from Step 4 and require zero failures.

### Task 7: Update Train and Predict for the unified workflow

**Files:**
- Modify: `src/asl_glove/static/train.html`
- Modify: `src/asl_glove/static/train.js`
- Modify: `src/asl_glove/static/predict.html`
- Modify: `src/asl_glove/static/predict.js`
- Modify: `src/asl_glove/static/workflow.js`
- Modify: `tests/test_static_dashboard.py`
- Add: `tests/workflow_dashboard_dom.test.mjs`

**Interfaces:**
- Consumes: unified six-label dataset/model/workflow state
- Produces: one reset-bound Record and Predict interaction
- Preserves: named dataset and saved model management

- [ ] **Step 1: Write failing DOM tests**

Require all six labels, six counts/probabilities, schema-v2 real-source gates,
reset-bound three-second copy, and no legacy steady-hold language. Require
WebSocket disconnect to clear live state.

- [ ] **Step 2: Verify RED**

```bash
.venv/bin/python -m pytest tests/test_static_dashboard.py -q
node --test tests/workflow_dashboard_dom.test.mjs
```

- [ ] **Step 3: Implement Train and Predict rendering**

Use the same primary workflow state and exact label order. Disable artifact
actions unless source is fresh, real, and schema v2. Render six-class metrics
and probabilities without changing the existing restrained visual system.

- [ ] **Step 4: Verify GREEN**

```bash
.venv/bin/python -m pytest tests/test_static_dashboard.py -q
node --test tests/*.test.mjs
```

### Task 8: Full local verification and R4 rollout

**Files:**
- Modify: `firmware/README.md`
- Modify: `README.md`
- Modify: `docs/hardware/first-imu-checklist.md`
- Modify: `docs/sensor-protocol.md`

**Interfaces:**
- Produces: reversible deployment evidence and exact rollback commands
- Preserves: legacy root bytes and unrelated R4 caption changes

- [ ] **Step 1: Run the complete local verification**

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
node --test tests/*.test.mjs
git diff --check
```

- [ ] **Step 2: Transfer changes without overwriting R4 local edits**

Record the R4 status and hashes of every legacy root. Apply only the reviewed
tracked patch onto `feature/first-imu-implementation`; preserve the existing
`caption_runtime.py` and `test_caption_runtime.py` modifications unless the
user separately asks to change them.

- [ ] **Step 3: Run the complete R4 software suite**

Use the R4 virtual environment to run pytest and Ruff before changing the
service or firmware.

- [ ] **Step 4: Compile all retained firmware profiles**

Run Arduino CLI with the connected Feather FQBN for:

```text
flex_v1
flex_mpu6050_v2
flex_lsm6ds0_v2
flex_lsm6dso_v2
lsm6_identity_probe
```

- [ ] **Step 5: Run the reversible identity probe**

Stop only the dashboard service that owns `/dev/ttyACM0`, rediscover the
port, upload the probe, capture its diagnostic JSON with direct pyserial, and
accept exactly one `0x68` or `0x6C` identity at `0x6A` or `0x6B`. On any
other outcome, restore flex-v1 and stop deployment.

- [ ] **Step 6: Upload only the identity-matched profile**

Write the ignored R4 `config.h` with the verified backend, address, SDA/SCL,
five flex pins, and IMU profile ID. Upload the matching build and rediscover
the serial port.

- [ ] **Step 7: Verify real telemetry**

Capture stationary and deliberate X/Y/Z motion windows. Require:

- acceleration norm near 1 g while stationary;
- bias-corrected angular velocity near zero while stationary;
- signed angular velocity and integrated angle changes during rotation;
- finite, unclipped values;
- sustained 50 Hz schema-v2 packets;
- zero malformed, duplicate, out-of-order, missing, or restart increases.

- [ ] **Step 8: Deploy and verify the unified service**

Restart the user service against the verified real serial source. Check
`/api/status`, WebSocket snapshots, Motion values, Train gating, one
non-persistent 30-sample capture, and simulation false.

- [ ] **Step 9: Verify immutability and rollback**

Compare every legacy root hash to its pre-deployment value. If any hash
changed or serial health regressed, restore flex-v1 and the prior service
revision. Document exact observed identities, ports, profile ID, axis signs,
test counts, and rollback outcome.
