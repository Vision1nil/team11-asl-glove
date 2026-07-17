# First MPU-6050 IMU Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add the first hand-mounted MPU-6050 to the real ESP32-to-R4 pipeline without breaking the working five-flex-sensor A/B/C prototype, then use its gyroscope data for a separate first motion-classification experiment.

**Architecture:** The ESP32 samples the five flex channels and one MPU-6050 on the same 50 Hz schedule, emits one ordered USB-serial JSON line per observation, and never invents IMU values. The R4 validates and preserves schema-v1 flex packets and additive schema-v2 flex-plus-IMU packets, stores immutable raw recordings, exposes live IMU health and calibration on the existing offline dashboard, and keeps the current static Random Forest path unchanged. A separate motion path retains approximately 150 raw rows from a three-second capture, applies R4-side stationary gyro-bias correction, resamples to 30 timesteps, and trains a recording/session-level Random Forest from five flex plus three gyro channels.

**Tech Stack:** Adafruit Feather ESP32-S3 Arduino firmware, Adafruit MPU6050 library 2.2.9, I2C/`Wire`, USB CDC serial JSON Lines at 115200 baud, Python 3.11, FastAPI, WebSocket, NumPy, scikit-learn Random Forest, pytest, and the existing offline HTML/CSS/JavaScript dashboard.

---

## 0. Authority, Current State, and Safety Boundary

- The implementation source of truth is the Git checkout on the R4:
  `/home/team11/asl-glove`.
- Run every implementation, test, firmware compile, commit, and push from the R4 unless
  a task explicitly says otherwise.
- This file is a plan only. Creating or merging this plan does **not** authorize flashing
  firmware or applying voltage to an unverified breakout.
- The current production path remains:
  five flex sensors -> ESP32 -> USB serial -> R4 -> FastAPI/WebSocket -> dashboard.
- The existing A/B/C static training and three-second button-driven prediction workflow
  must remain available after every task.
- Existing schema-v1 recordings, trained models, `.env`, ignored
  `firmware/flex_reader/config.h`, `.venv`, and runtime data are not migration targets.
- Raw recordings remain immutable and excluded from Git.
- Simulation/replay may be used by tests, but it must never silently replace the real
  serial source.

## 1. Logic Corrections Before Implementation

### 1.1 Lowering the dashboard sampling rate will not repair noisy wiring

The ESP32 already publishes at 50 Hz while the current static capture selects 10 samples
per second. A lower display or training rate can make a trace look calmer, but it cannot
recover signal that is floating, clipped, weakly divided, mapped to the wrong finger, or
poorly grounded. Before claiming combined flex-plus-IMU model accuracy, verify the flex
voltage dividers, common ground, ADC-capable pin mapping, straight-to-bent range, and
per-channel noise. IMU transport work can proceed independently.

### 1.2 Static and motion captures need different profiles

The current capture intentionally produces 30 samples:

| Profile | Duration | ESP32 rate | Stored/selected rows | Purpose |
| --- | ---: | ---: | ---: | --- |
| `static-v1` | 3 seconds | 50 Hz | 30 at 10 Hz | Existing A/B/C classifier |
| `motion-raw-v1` | 3 seconds | 50 Hz | approximately 150 ordered rows | New motion recording |
| `motion-model-v1` | derived | n/a | 30 resampled timesteps | New model input |

Do not globally change `SAMPLE_INTERVAL_S` from 100 ms to 20 ms. That would silently
alter the current training contract, dataset fingerprints, timing tests, and model
behavior.

### 1.3 An IMU measures acceleration and angular velocity, not absolute position

The MPU-6050 cannot provide trustworthy absolute 3D hand position. Integrating the gyro
can provide a recording-relative angle trace when bias is removed and integration resets
at the beginning of every recording. Drift accumulates quickly. For the first model:

- model input is exactly 30 timesteps x 8 channels:
  five flex + gyro X/Y/Z = 240 ordered values;
- accelerometer X/Y/Z stays in the immutable raw recording for later experiments;
- recording-relative angle may be computed for quality inspection, but is **not** added
  to the first 240-value model input without a new feature-spec version.

### 1.4 “Raw” means preserved before R4 calibration

The ESP32 may convert MPU register readings into deterministic physical integer units,
but it must not subtract a learned user bias. Immutable recordings store the received
values. The R4 stores gyro-bias calibration separately and applies it only while deriving
features.

## 2. Chosen Design and Alternatives

### Option A: Telemetry only

Wire the MPU-6050, show six live axes, and stop. This is the fastest hardware proof but
does not prove that motion improves recognition.

### Option B: Additive staged end-to-end integration — chosen

Preserve schema v1 and static A/B/C exactly, add opt-in schema v2, prove hardware and
transport, persist immutable v2 recordings, add a small Signal-page telemetry panel, and
then build a separate motion dataset/model path. Each checkpoint is independently
reversible.

### Option C: Replace v1 and retrain everything — rejected

Making all packets and all models IMU-dependent would couple a new sensor to the working
Friday prototype, invalidate existing data and artifacts, and make hardware failure look
like an application regression.

## 3. Hardware Contract

### 3.1 Verify identities before wiring

Before applying power, record photographs and the silkscreen text for:

1. the ESP32 board;
2. the MPU-6050 carrier board;
3. both sides of the carrier if it is a generic module.

The current planned ESP32 target is an Adafruit Feather ESP32-S3. Its default `Wire`
pins are SDA GPIO 3 and SCL GPIO 4, exposed on the STEMMA QT connector. The exact board
variant and local Arduino FQBN must still be confirmed with `arduino-cli board list`.

### 3.2 Preferred wiring for an Adafruit MPU-6050 breakout

| Feather ESP32-S3 | MPU-6050 breakout | Purpose |
| --- | --- | --- |
| 3V / 3.3 V | VIN | sensor power |
| GND | GND | shared reference |
| SDA / GPIO 3 | SDA | I2C data |
| SCL / GPIO 4 | SCL | I2C clock |

Prefer the STEMMA QT cable when both boards have compatible connectors. The Feather has
on-board I2C pull-ups and the official Adafruit MPU-6050 breakout is regulated and
level-shifted.

### 3.3 Generic breakout warning

Do not assume a generic `GY-521`-style board has the same regulator, pull-ups, or logic
levels as the Adafruit board. Verify its schematic or trace the board first. The ESP32-S3
GPIO is 3.3 V logic:

- never allow SDA or SCL to be pulled up to 5 V;
- power the module from 3.3 V unless the verified carrier documentation explicitly
  requires another safe input;
- establish one common ground;
- do not add duplicate strong pull-ups before measuring what is already fitted.

### 3.4 Address and initial sensor configuration

- Default MPU-6050 I2C address: `0x68`.
- AD0 high changes the address to `0x69`.
- Initial accelerometer range: +/-4 g.
- Initial gyro range: +/-500 degrees/second.
- Initial digital low-pass filter: 21 Hz.
- Initial internal sample-rate divisor: 9.
- Application publish rate: 50 Hz.
- Initial I2C bus rate: 100 kHz.
- No Wi-Fi or Bluetooth work is part of this change.

The 50 Hz application deadline is absolute. Never place `delay(20)` in the sensor loop.
Use `esp_timer_get_time()` or another wrap-safe monotonic deadline, sample flex and IMU
once for the same observation, then emit one combined row with one sequence number.

## 4. Wire Contracts

### 4.1 Schema v1 remains byte-compatible

When IMU support is compiled disabled, keep the existing shape and field order:

```json
{"schema_version":1,"boot_id":305419896,"sequence":4382,"timestamp_ms":87640,"flex":[432,618,502,711,355]}
```

### 4.2 Schema v2 sample

When IMU support is enabled and the sensor initialized successfully:

```json
{"schema_version":2,"message_type":"sample","boot_id":305419896,"sequence":4382,"timestamp_ms":87640,"timestamp_us":87640123,"flex":[432,618,502,711,355],"imu":{"accel_mg":[12,-31,1004],"gyro_mdps":[-850,125,3100]}}
```

Rules:

- `timestamp_us` is the monotonic ESP32 timestamp for the combined observation.
- `timestamp_ms` remains for current transport compatibility.
- `timestamp_us` is an integer from 0 through 9223372036854775807.
- `timestamp_ms` equals `(timestamp_us // 1000) & 0xffffffff`; firmware derives both
  fields from the same clock read.
- `accel_mg` is signed integer milli-g, bounded to the selected schema-v2 range of
  -4000 through +4000 mg.
- `gyro_mdps` is signed integer milli-degrees/second, bounded to the selected schema-v2
  range of -500000 through +500000 mdps.
- All six IMU axes are uncorrected values from that observation.
- Axis order is fixed X, Y, Z.
- One packet represents one flex-plus-IMU observation; do not emit separate streams.
- The complete UTF-8 JSON line remains below the existing 512-byte wire limit.

The Adafruit Unified Sensor API reports acceleration in m/s^2 and gyro in rad/s. Convert
once in firmware with explicit rounding:

```cpp
accel_mg = lround(acceleration_m_s2 * 1000.0 / SENSORS_GRAVITY_STANDARD);
gyro_mdps = lround(gyro_rad_s * 180000.0 / PI);
```

### 4.3 Schema v2 device error

If IMU support is enabled but initialization or a later read fails, do not output zero
axes and do not silently downgrade to schema v1. Emit a bounded, rate-limited error:

```json
{"schema_version":2,"message_type":"device_error","boot_id":305419896,"timestamp_ms":812,"code":"imu_init_failed","detail":"No MPU-6050 acknowledged at 0x68","fatal":true}
```

The R4 must surface this as an IMU/device fault and block IMU-required captures. Error
`code` is a documented stable identifier and `detail` is bounded to 160 UTF-8 bytes,
not arbitrary logs.

## 5. Recording and Calibration Contracts

### 5.1 Recording schema v1

Read and write the current v1 format exactly as it exists. Never rewrite a v1 recording.
Its CSV header remains:

```text
boot_id,sequence,timestamp_ms,thumb,index,middle,ring,pinky
```

### 5.2 Recording schema v2

New motion-capable recordings use `recording_schema_version: 2` and this ordered CSV
header:

```text
boot_id,sequence,timestamp_ms,timestamp_us,thumb,index,middle,ring,pinky,accel_x_mg,accel_y_mg,accel_z_mg,gyro_x_mdps,gyro_y_mdps,gyro_z_mdps
```

Schema v2 describes the available columns; it does not imply a capture rate or model.
Metadata independently records:

- `capture_profile: "static-v1"` for a 30-row A/B/C capture or
  `"motion-raw-v1"` for an approximately 150-row motion capture;
- `wire_schema_version: 2`;
- `imu_model: "MPU-6050"`;
- configured accel range, gyro range, filter bandwidth, and publish rate;
- `imu_calibration_id` when feature derivation uses one;
- all channel names and units.

Saving remains atomic and write-once. Loading dispatches by
`recording_schema_version`; it never upgrades files in place.

### 5.3 Separate runtime roots

The existing static scanner treats every directory in `DATA_ROOT` as a 30-row A/B/C
recording. A 150-row motion recording placed there would create a dataset issue and
block static training. Keep the current `DATA_ROOT` and `MODEL_ROOT` exclusively for
the existing static workflow. Require these absolute, non-symlink R4 paths for additive
IMU work:

```text
MOTION_DATA_ROOT=/home/team11/asl-glove-runtime/motion/raw
MOTION_MODEL_ROOT=/home/team11/asl-glove-runtime/motion/models
MOTION_REPORT_ROOT=/home/team11/asl-glove-runtime/motion/reports
IMU_CALIBRATION_ROOT=/home/team11/asl-glove-runtime/imu-calibrations
IMU_SMOKE_ROOT=/home/team11/asl-glove-runtime/smoke/imu
```

None of these paths is inside the Git checkout. They are owned by `team11`, are not
symlinks, and are never scanned by the static dataset code.

### 5.4 Stationary gyro-bias artifact

Create a separate immutable calibration JSON artifact under the configured calibration
root. It records:

- calibration ID and UTC timestamp;
- ESP32 `boot_id`;
- MPU address and configured ranges;
- sample count and duration;
- mean gyro bias X/Y/Z in mdps;
- gyro standard deviation X/Y/Z in mdps;
- mean accelerometer X/Y/Z and acceleration-norm diagnostic;
- pass/fail reason.

Calibration means “stationary gyro bias,” not complete accelerometer calibration.
Raw recording CSV values are never replaced by corrected values.

Motion capture requires a current passing calibration. Calibration is performed at the
start of every collection session and again after any ESP32 reboot, IMU/glove reseat, or
mounting change—whichever comes first. A calibration is valid only for the recorded
ESP32 `boot_id`. Each motion recording stores the calibration ID that was current at
capture time; a later calibration is never retrofitted into an existing recording.

## 6. Delivery Checkpoints

### Checkpoint A — contract frozen

Tasks 1-2 complete. V1 golden tests pass, hardware identity and safe wiring are recorded,
and the exact R4 Arduino FQBN/toolchain are known. Stop here if either board is
unidentified.

### Checkpoint B — standalone hardware proof

Task 3 complete. An isolated probe finds `0x68` or `0x69`, WHO_AM_I is correct, all six
axes respond plausibly, and stationary noise/clipping are recorded. Stop here if the bus
is unstable; do not debug the dashboard first.

### Checkpoint C — real end-to-end transport proof — recommended first implementation stop

Tasks 4-8 complete. The production firmware emits validated schema-v2 samples at 50 Hz,
the R4 shows device health, and an immutable v2 recording round-trips. Existing v1
A/B/C tests and artifacts remain unchanged. This is the safest useful stopping point
before UI and model work.

### Checkpoint D — operator-ready IMU

Tasks 9-11 complete. Static and motion capture profiles coexist, stationary bias
calibration is stored separately, and the existing Signal page shows six axes and an
honest IMU status without a 3D visualizer.

### Checkpoint E — first motion experiment

Tasks 12-16 complete. A separate held-`I` versus moving-`J` dataset compares flex-only
against flex-plus-gyro using session-held-out evaluation, and motion prediction is
available without changing A/B/C.

---

## Implementation Preflight — Run Before Task 1

This preflight is read-only except for creating the new implementation branch. Run it
after this planning PR is merged:

```bash
cd /home/team11/asl-glove
git fetch origin
git switch main
git pull --ff-only
git status --short --branch
git rev-parse HEAD
git remote -v
test -f .env
test -f firmware/flex_reader/config.h
test -d .venv
git check-ignore -v .env firmware/flex_reader/config.h data/raw models
git switch -c feature/first-imu-implementation
git status --short --branch
```

Pass criteria:

- `main` is clean before branching;
- the deployed base commit is recorded in the implementation log;
- origin is `Vision1nil/team11-asl-glove`;
- private/runtime paths exist where expected and remain ignored/untracked;
- the working branch is `feature/first-imu-implementation`, never `main`.

## Task 1: Freeze the Existing V1 Behavior With Golden Tests

**Files:**

- Create: `tests/fixtures/v1_sensor_packet.jsonl`
- Create: `tests/fixtures/v1_recording/metadata.json`
- Create: `tests/fixtures/v1_recording/samples.csv`
- Modify: `tests/test_protocol.py`
- Modify: `tests/test_recordings.py`
- Modify: `tests/test_features.py`
- Modify: `tests/test_dataset.py`
- Modify: `tests/test_firmware_contract.py`

**Step 1: Add failing compatibility tests**

Add tests that pin:

- the exact representative schema-v1 line and parsed `SensorPacket`;
- the exact v1 CSV header and round-trip;
- the current ten static feature names and values for a deterministic 30-row recording;
- the current all-v1 semantic recording fingerprint, including recording/session IDs,
  label, calibration ID, start time, packet schema, boot ID, sequence, timestamp, and
  flex values;
- the firmware-disabled schema-v1 field order and single-line framing.

Do not create the new fixture contents yet and do not regenerate expected values inside
the assertion. The tests must reference absent fixtures/helpers during the RED run.

**Step 2: Run the focused tests and confirm the new fixtures/tests initially fail**

```bash
cd /home/team11/asl-glove
.venv/bin/pytest \
  tests/test_protocol.py \
  tests/test_recordings.py \
  tests/test_features.py \
  tests/test_dataset.py \
  tests/test_firmware_contract.py -q
```

Expected: failure because the new fixtures and compatibility helpers do not yet exist.

**Step 3: Add the fixtures and only the helpers needed to describe current behavior**

Do not change production behavior in this task. Capture the current passing values.

**Step 4: Re-run focused and complete tests**

```bash
.venv/bin/pytest \
  tests/test_protocol.py \
  tests/test_recordings.py \
  tests/test_features.py \
  tests/test_dataset.py \
  tests/test_firmware_contract.py -q
.venv/bin/pytest -q
```

Expected: all current tests plus golden tests pass.

**Step 5: Commit**

```bash
git add tests
git commit -m "test: freeze flex-only v1 contracts"
```

## Task 2: Record the Board, Toolchain, Library, and IMU Build Switch

**Files:**

- Create: `firmware/flex_reader/sketch.yaml`
- Modify: `firmware/flex_reader/config.example.h`
- Modify: `firmware/README.md`
- Modify: `tests/test_firmware_contract.py`

**Step 1: Write failing firmware configuration tests**

Require the checked example to expose safe defaults:

```cpp
#ifndef ENABLE_MPU6050
#define ENABLE_MPU6050 0
#endif

#ifndef MPU6050_I2C_ADDRESS
#define MPU6050_I2C_ADDRESS 0x68
#endif
```

Require the Arduino sketch project file to define reproducible `flex_v1` and
`flex_imu_v2` profiles. It pins the verified ESP32 platform/FQBN and exact resolved
versions of:

```text
Adafruit MPU6050@2.2.9
Adafruit BusIO@<verified-version>
Adafruit Unified Sensor@<verified-version>
```

The ignored local `config.h` continues to hold real flex pin assignments. Do not commit
those board-specific pins.

**Step 2: Confirm RED**

```bash
.venv/bin/pytest tests/test_firmware_contract.py -q
```

Expected: failure because the switch, build profiles, and documentation are absent.

**Step 3: Add the minimal configuration contract**

Document these operator commands, but run them only after board identity is confirmed:

```bash
arduino-cli board list
arduino-cli version
arduino-cli core list
arduino-cli lib install "Adafruit MPU6050@2.2.9"
arduino-cli lib list | grep -E "Adafruit MPU6050|Adafruit BusIO|Adafruit Unified Sensor"
```

Record the verified FQBN/platform and resolved transitive library versions in
`sketch.yaml` only after inspection. Later production compile commands must consume one
of those profiles; a documentary lock file that no command reads is not sufficient.

Before each flash, re-run `arduino-cli board list` and export distinct upload and runtime
device paths because native USB may re-enumerate:

```bash
export ESP32_UPLOAD_PORT=/dev/<verified-upload-device>
export ESP32_RUNTIME_PORT=/dev/<verified-runtime-device>
```

**Step 4: Confirm GREEN**

```bash
.venv/bin/pytest tests/test_firmware_contract.py -q
git diff --check
```

**Step 5: Commit**

```bash
git add firmware tests/test_firmware_contract.py
git commit -m "chore: define opt-in MPU6050 firmware contract"
```

## Task 3: Build and Run an Isolated MPU-6050 Probe

**Files:**

- Create: `firmware/imu_probe/imu_probe.ino`
- Create: `firmware/imu_probe/sketch.yaml`
- Create: `docs/hardware/first-imu-checklist.md`
- Modify: `firmware/README.md`
- Modify: `tests/test_firmware_contract.py`

**Step 1: Write failing static contract tests**

The probe must:

- use `Wire` and the configured address;
- scan `0x68` and optionally `0x69`;
- report WHO_AM_I;
- configure +/-4 g, +/-500 degrees/second, and 21 Hz bandwidth;
- print all six physical axes and a monotonic timestamp;
- avoid Wi-Fi, Bluetooth, dynamic `String`, and blocking `delay(...)`;
- never masquerade as production schema-v1 or schema-v2 data.

**Step 2: Confirm RED**

```bash
.venv/bin/pytest tests/test_firmware_contract.py -q
```

**Step 3: Implement the standalone sketch**

Use `Wire.begin(SDA, SCL)` so the selected board variant supplies its actual defaults.
On the planned Feather ESP32-S3 those defaults are SDA GPIO 3 and SCL GPIO 4. Do not
manually toggle the Feather I2C power pin unless a verified board-specific issue requires
it.

The hardware checklist records:

- board photos/silkscreen;
- carrier type and voltage evidence;
- wiring;
- discovered address and WHO_AM_I;
- FQBN and Arduino/ESP32 core/library versions;
- stationary mean/range/noise for every axis;
- slow rotation response around X/Y/Z;
- clipping or bus errors.

**Step 4: Compile without flashing**

```bash
arduino-cli compile --profile imu_probe firmware/imu_probe
```

Expected: compile succeeds with pinned library.

**Step 5: Flash only after wiring review, then capture evidence**

```bash
arduino-cli compile --upload \
  --profile imu_probe \
  --port "$ESP32_UPLOAD_PORT" \
  firmware/imu_probe
arduino-cli monitor --port "$ESP32_RUNTIME_PORT" --config baudrate=115200
```

Pass criteria:

- one stable address is found;
- WHO_AM_I matches the MPU-6050 family;
- stationary acceleration norm is close to 1 g;
- gyro is near zero while stationary and changes sign/magnitude during rotations;
- no axis is stuck, all-zero, all-maximum, or visibly clipped.

**Step 6: Restore the known-good production firmware**

The probe temporarily replaces the production flex firmware and its output is not a
sensor-protocol stream. Before Task 3 is complete:

```bash
arduino-cli board list
arduino-cli compile --upload \
  --profile flex_v1 \
  --port "$ESP32_UPLOAD_PORT" \
  firmware/flex_reader
```

Restart the real dashboard source and verify `/api/status` shows a connected,
non-simulated schema-v1 source with fresh valid packets and no increasing malformed
count. Perform one existing A/B/C button capture. If that check fails, Task 3 is not
complete.

**Step 7: Commit code and a redacted hardware report**

Do not commit serial numbers, private network details, or raw runtime captures.

```bash
git add firmware/imu_probe firmware/README.md \
  docs/hardware/first-imu-checklist.md tests/test_firmware_contract.py
git commit -m "feat: add first MPU6050 hardware probe"
```

## Task 4: Add an Additive Schema-V2 Python Protocol

**Files:**

- Modify: `src/asl_glove/protocol.py`
- Modify: `tests/test_protocol.py`
- Modify: `docs/sensor-protocol.md`

**Step 1: Write failing parser and serializer tests**

Cover:

- v1 parses to the same object and serializes to the same payload as before;
- v2 requires `message_type: "sample"`;
- v2 requires `timestamp_us` and exactly three signed integer values in each IMU vector;
- `timestamp_us` is 0 through 9223372036854775807 and
  `timestamp_ms == (timestamp_us // 1000) & 0xffffffff`;
- accel axes are integers from -4000 through +4000 mg and gyro axes are integers from
  -500000 through +500000 mdps for this version;
- booleans, floats, missing axes, extra axes, out-of-range values, and oversized lines
  are rejected by both JSON parsing and direct dataclass construction;
- `device_error` parses as a separate `DeviceError` type;
- error details are bounded;
- unsupported versions are rejected;
- a representative firmware schema-v2 packet remains below 512 bytes;
- `sensor_packet_payload(packet)` is the one canonical dashboard/capture serializer.

Suggested additive types:

```python
@dataclass(frozen=True, slots=True)
class ImuSample:
    accel_mg: tuple[int, int, int]
    gyro_mdps: tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class SensorPacket:
    schema_version: int
    boot_id: int
    sequence: int
    timestamp_ms: int
    flex: tuple[int, int, int, int, int]
    timestamp_us: int | None = None
    imu: ImuSample | None = None
```

Keep `parse_sensor_packet(...)` for sample callers. Add a `parse_serial_message(...)`
union parser for serial sources so device errors are not counted as malformed samples.

**Step 2: Confirm RED**

```bash
.venv/bin/pytest tests/test_protocol.py -q
```

**Step 3: Implement the minimal dual-version parser**

Use explicit v1 and v2 validators instead of optional-field guessing. Put shared
invariants in validated constructors/`__post_init__` so tests and internal callers cannot
create states the wire parser would reject. V1 ignores compatible extra telemetry exactly
as documented today. V2 is strict about its required IMU structure.

**Step 4: Confirm GREEN and lint**

```bash
.venv/bin/pytest tests/test_protocol.py -q
.venv/bin/ruff check src/asl_glove/protocol.py tests/test_protocol.py
.venv/bin/ruff format --check src/asl_glove/protocol.py tests/test_protocol.py
```

**Step 5: Commit**

```bash
git add src/asl_glove/protocol.py tests/test_protocol.py docs/sensor-protocol.md
git commit -m "feat: add flex plus IMU wire schema v2"
```

## Task 5: Add Opt-In MPU-6050 Production Firmware

**Files:**

- Modify: `firmware/flex_reader/flex_reader.ino`
- Modify: `firmware/flex_reader/config.example.h`
- Modify: `tests/test_firmware_contract.py`
- Modify: `docs/sensor-protocol.md`

**Step 1: Write failing firmware contract tests**

Pin two modes:

1. `ENABLE_MPU6050=0` keeps the existing schema-v1 emitter and field order.
2. `ENABLE_MPU6050=1` initializes the IMU once and emits schema-v2 combined rows.

Also require:

- one sequence number and timestamp per combined observation;
- `esp_timer_get_time()` or an equivalent monotonic microsecond source;
- no `delay(...)`, Wi-Fi, Bluetooth, heap-building `String`, or separate IMU line;
- one fixed-size output buffer, a bounded write timeout, and no partial JSON lines when
  the R4 is not consuming serial data;
- explicit, rate-limited device error on init/read failure;
- no fake zeros and no v1 downgrade after an enabled IMU failure.

**Step 2: Confirm RED**

```bash
.venv/bin/pytest tests/test_firmware_contract.py -q
```

**Step 3: Implement the minimal opt-in branch**

Configure the Adafruit object in `setup()`. In the 20 ms deadline loop:

1. capture one `timestamp_us`;
2. read all five flex ADC channels;
3. call `getEvent(...)` once for accel/gyro/temperature;
4. convert accel and gyro to integer units;
5. format exactly one bounded JSON line into a fixed-size buffer;
6. call a checked `Serial.write(buffer, length)` with a deliberately bounded CDC
   transmit timeout; do not require the entire roughly 216-byte line to appear in
   `availableForWrite()` at once because the USB implementation chunks writes;
7. increment sequence once per scheduled observation, including a locally dropped
   observation, so the R4 can detect the later gap.

If a write is short, enter a serial-fault/resynchronization state: do not interleave a
new JSON packet with the partial one, finish or terminate the partial line when CDC is
writable, and resume only at a newline boundary. Add a host-disconnected/partial-write
test seam around the writer. This keeps sampling bounded and makes any lost observation
visible as a sequence gap rather than silently corrupting subsequent lines.

Do not emit temperature in schema v2; it is not a model input and needlessly expands the
wire contract.

**Step 4: Compile both configurations before flashing**

Use the local ignored `config.h` with the already verified flex pins and consume the two
checked Arduino build profiles:

```bash
arduino-cli compile --profile flex_v1 firmware/flex_reader
arduino-cli compile --profile flex_imu_v2 firmware/flex_reader
```

Expected: both builds pass. The disabled build must not require an attached IMU at
runtime.

**Step 5: Run Python tests**

```bash
.venv/bin/pytest tests/test_firmware_contract.py tests/test_protocol.py -q
```

**Step 6: Commit before any production flash**

```bash
git add firmware/flex_reader tests/test_firmware_contract.py docs/sensor-protocol.md
git commit -m "feat: emit synchronized flex and MPU6050 samples"
```

## Task 6: Make Serial Source and Hub Preserve IMU and Device Health

**Files:**

- Modify: `src/asl_glove/sources.py`
- Modify: `src/asl_glove/hub.py`
- Modify: `src/asl_glove/capture.py`
- Modify: `src/asl_glove/calibration.py`
- Modify: `tests/test_sensor_sources.py`
- Modify: `tests/test_hub.py`
- Modify: `tests/test_capture.py`
- Modify: `tests/test_calibration.py`

**Step 1: Write failing end-to-end state tests**

Assert that:

- the serial source accepts alternating valid v2 samples without increasing malformed
  count;
- a `device_error` updates device health but is not published as a sensor packet;
- the hub snapshot and `/ws` payload retain `schema_version`, `timestamp_us`, and all six
  IMU axes;
- `_ready_snapshot()` returns the real packet rather than reconstructing schema v1;
- an IMU-required operation is blocked on missing, stale, or faulted IMU;
- flex-only operations continue on valid v1;
- flex normalization accepts the five flex channels from valid v1 or v2 packets and
  returns identical values for identical ADC readings;
- source packet updates cannot erase workflow-owned calibration state, and calibration
  patches cannot erase source-owned device health.

Add two distinct top-level states with separate owners:

```json
{
  "imu_device": {
    "enabled": true,
    "connected": true,
    "status": "ready",
    "address": "0x68",
    "last_error": null
  },
  "imu_calibration": {
    "status": "missing",
    "calibration_id": null
  }
}
```

`publish_source()` owns `imu_device`; workflow patches own `imu_calibration`. Do not
reuse the current flex `calibration` object for gyro bias and do not allow a per-packet
source refresh to overwrite a current calibration ID.

**Step 2: Confirm RED**

```bash
.venv/bin/pytest \
  tests/test_sensor_sources.py \
  tests/test_hub.py \
  tests/test_capture.py \
  tests/test_calibration.py -q
```

**Step 3: Implement canonical packet pass-through**

Replace hand-built packet dictionaries with `sensor_packet_payload(packet)`. Route parsed
device errors to explicit source-owned `imu_device` state. A fatal IMU error remains
visible until a new boot or an explicit healthy sample clears it.

**Step 4: Confirm GREEN**

```bash
.venv/bin/pytest \
  tests/test_sensor_sources.py \
  tests/test_hub.py \
  tests/test_capture.py \
  tests/test_calibration.py -q
```

**Step 5: Commit**

```bash
git add src/asl_glove/sources.py src/asl_glove/hub.py src/asl_glove/capture.py \
  src/asl_glove/calibration.py tests/test_sensor_sources.py tests/test_hub.py \
  tests/test_capture.py tests/test_calibration.py
git commit -m "feat: preserve IMU state through the R4 sensor hub"
```

## Task 7: Add Immutable Recording Schema V2 With Dual Readers

**Files:**

- Modify: `src/asl_glove/recordings.py`
- Modify: `src/asl_glove/settings.py`
- Modify: `tests/test_recordings.py`
- Modify: `tests/test_settings.py`
- Create: `tests/fixtures/v2_recording/metadata.json`
- Create: `tests/fixtures/v2_recording/samples.csv`
- Modify: `.env.example`

**Step 1: Write failing storage tests**

Cover:

- loading the committed v1 fixture remains identical;
- saving v1 produces the existing bytes/header/metadata;
- saving and loading a 30-row `static-v1` v2 recording round-trips all 11 raw sensor
  channels and both timestamps;
- saving and loading an approximately 150-row `motion-raw-v1` v2 recording uses the
  same column schema without confusing capture profile and recording version;
- v2 rejects a missing IMU row, mixed boot IDs, non-increasing sequence, decreasing
  timestamps, wrong headers, or mismatched metadata;
- an existing destination still raises instead of overwriting;
- loading never writes or upgrades source files;
- all new motion/model/report/calibration/smoke roots are required absolute paths,
  outside the checkout, distinct from static roots, and not symlinks.

**Step 2: Confirm RED**

```bash
.venv/bin/pytest tests/test_recordings.py tests/test_settings.py -q
```

**Step 3: Implement explicit version dispatch**

Keep the v1 constants and reader/writer. Add v2 constants and dedicated row conversion.
Do not make one permissive “optional columns” reader.

Suggested metadata change:

```python
recording_schema_version: Literal[1, 2]
capture_profile: str
imu_calibration_id: str | None
```

The atomic staging-and-publish behavior remains unchanged.

Add the five explicit runtime-root settings from Section 5.3. The application may create
missing directories atomically with `team11` ownership, but rejects a configured
relative path, checkout-contained path, symlink root, or collision with static
`DATA_ROOT`/`MODEL_ROOT`.

**Step 4: Confirm GREEN**

```bash
.venv/bin/pytest tests/test_recordings.py tests/test_settings.py -q
```

**Step 5: Commit**

```bash
git add src/asl_glove/recordings.py src/asl_glove/settings.py \
  tests/test_recordings.py tests/test_settings.py tests/fixtures/v2_recording .env.example
git commit -m "feat: store immutable flex plus IMU recordings"
```

## Task 8: Prove 50 Hz Real Transport on the R4

**Files:**

- Create: `scripts/verify_imu_stream.py`
- Create: `tests/test_verify_imu_stream.py`
- Modify: `tests/test_capture.py`
- Modify: `tests/test_features.py`
- Modify: `tests/test_dataset.py`
- Modify: `tests/test_workflows.py`
- Modify: `README.md`

**Step 1: Write failing verifier tests**

The verifier accepts a serial port and duration and reports:

- valid sample count and effective Hz;
- malformed/error line count;
- sequence gaps, duplicates, backwards packets, and boot changes;
- min/max/mean/std for every flex and IMU channel;
- timestamp jitter;
- clipping/stuck-axis warnings.

It exits nonzero if the stream is not schema v2, has a fatal device error, changes boot,
loses ordering, or violates thresholds.

Add compatibility tests proving a schema-v2 source can still complete the existing
30-row A/B/C static workflow. Given v1 and v2 windows with identical flex values:

- static feature values and model prediction are exactly identical;
- v2 IMU values do not silently widen the existing ten-feature model;
- the committed all-v1 dataset fingerprint remains byte-for-byte unchanged;
- a v2 `static-v1` recording saves and loads without being treated as a motion capture.

**Step 2: Confirm RED**

```bash
.venv/bin/pytest tests/test_verify_imu_stream.py tests/test_capture.py \
  tests/test_features.py tests/test_dataset.py tests/test_workflows.py -q
```

**Step 3: Implement using production parser code**

Do not copy JSON validation into the script. Import `parse_serial_message(...)`.

**Step 4: Confirm GREEN with replay fixtures**

```bash
.venv/bin/pytest tests/test_verify_imu_stream.py tests/test_capture.py \
  tests/test_features.py tests/test_dataset.py tests/test_workflows.py -q
```

**Step 5: Flash the enabled production firmware and run the real acceptance check**

Stop the dashboard first so only one process owns the serial port.

```bash
arduino-cli compile --upload \
  --profile flex_imu_v2 \
  --port "$ESP32_UPLOAD_PORT" \
  firmware/flex_reader
.venv/bin/python scripts/verify_imu_stream.py \
  --port "$ESP32_RUNTIME_PORT" \
  --duration 60
```

Pass criteria:

- 49.0-51.0 valid packets/second over 60 seconds;
- zero malformed lines;
- zero device errors;
- zero duplicates/backwards packets/boot changes;
- zero unexplained sequence gaps;
- no stuck or clipped IMU axis.

Then start the dashboard in real serial mode and save one 30-row `static-v1` v2 smoke
recording under `/home/team11/asl-glove-runtime/smoke/imu`, never under production
`DATA_ROOT` or `MOTION_DATA_ROOT`. Load it back with production code, verify the existing
ten flex features/prediction, and delete or retain it only as ignored smoke evidence.
It must not change the static dataset fingerprint or stale the current model.

**Step 6: Commit**

```bash
git add scripts/verify_imu_stream.py tests/test_verify_imu_stream.py \
  tests/test_capture.py tests/test_features.py tests/test_dataset.py \
  tests/test_workflows.py README.md
git commit -m "test: verify real MPU6050 stream health"
```

## Task 9: Introduce Separate Static and Motion Capture Profiles

**Files:**

- Modify: `src/asl_glove/capture.py`
- Modify: `src/asl_glove/packet_feed.py`
- Modify: `src/asl_glove/workflows.py`
- Modify: `tests/test_capture.py`
- Modify: `tests/test_packet_feed.py`
- Modify: `tests/test_workflows.py`

**Step 1: Write failing capture-profile tests**

Define:

```python
STATIC_CAPTURE_PROFILE = CaptureProfile(
    name="static-v1",
    duration_s=3.0,
    required_samples=30,
    selection_interval_s=0.1,
    requires_imu=False,
)

MOTION_CAPTURE_PROFILE = CaptureProfile(
    name="motion-raw-v1",
    duration_s=3.0,
    required_samples=150,
    selection_interval_s=0.02,
    requires_imu=True,
)
```

Tests must prove:

- default `capture_window()` stays static and produces the same deadlines/results;
- motion capture keeps every ordered schema-v2 packet over the window;
- motion capture rejects v1, missing IMU, device fault, feed overrun, boot change, sequence
  regression, and timestamp regression;
- progress counts use the selected profile;
- feed capacity is greater than the largest capture plus safety margin.

**Step 2: Confirm RED**

```bash
.venv/bin/pytest \
  tests/test_capture.py \
  tests/test_packet_feed.py \
  tests/test_workflows.py -q
```

**Step 3: Parameterize instead of replacing constants**

Keep the static profile as the default used by current A/B/C workflows. For motion,
consume ordered feed envelopes by cursor/sequence. Do not repeatedly poll only the latest
hub snapshot; that can skip rows and hide jitter.

**Step 4: Confirm GREEN**

```bash
.venv/bin/pytest \
  tests/test_capture.py \
  tests/test_packet_feed.py \
  tests/test_workflows.py -q
```

**Step 5: Commit**

```bash
git add src/asl_glove/capture.py src/asl_glove/packet_feed.py \
  src/asl_glove/workflows.py tests/test_capture.py \
  tests/test_packet_feed.py tests/test_workflows.py
git commit -m "feat: add a loss-aware motion capture profile"
```

## Task 10: Add R4-Side Stationary Gyro-Bias Calibration

**Files:**

- Create: `src/asl_glove/imu_calibration.py`
- Create: `tests/test_imu_calibration.py`
- Modify: `src/asl_glove/settings.py`
- Modify: `src/asl_glove/workflows.py`
- Modify: `src/asl_glove/web.py`
- Modify: `tests/test_settings.py`
- Modify: `tests/test_workflows.py`
- Modify: `tests/test_web.py`
- Modify: `.env.example`

**Step 1: Write failing domain tests**

Given deterministic stationary samples, assert exact:

- mean gyro bias and standard deviation;
- accelerometer mean and norm diagnostic;
- rejection for movement, insufficient samples, wrong schema, mixed boot, or missing IMU;
- atomic immutable calibration save/load;
- bias application returns derived values without mutating packets;
- a calibration is valid only for its ESP32 `boot_id`;
- source-owned `imu_device` updates preserve workflow-owned `imu_calibration`, and the
  reverse is also true.

Use robust thresholds configured in settings, not magic UI numbers.

**Step 2: Write failing API tests**

Add:

```text
POST /api/imu/calibrations
GET  /api/imu/calibrations/current
```

The POST captures approximately two stationary seconds at 50 Hz. It returns progress via
the existing workflow broadcast pattern and makes the new calibration ID current only
after validation and atomic save.

Add concurrency tests proving IMU calibration uses the existing single operation lock:
it cannot overlap static capture, static training, or static prediction, and cancellation
cannot publish a half-written artifact or stale workflow state.

**Step 3: Confirm RED**

```bash
.venv/bin/pytest \
  tests/test_imu_calibration.py \
  tests/test_settings.py \
  tests/test_workflows.py \
  tests/test_web.py -q
```

**Step 4: Implement the minimal calibration service**

Use the already validated absolute root:

```text
IMU_CALIBRATION_ROOT=/home/team11/asl-glove-runtime/imu-calibrations
```

On success, publish `imu_calibration.status`, ID, boot ID, sample count, and diagnostics.
On an ESP32 reboot, mark the current calibration stale before any motion capture can
start. Require a new calibration at the start of every collection session and after any
reboot or physical reseat. Keep the checked `.env.example` non-secret. The runtime
`.env` remains ignored.

**Step 5: Confirm GREEN**

```bash
.venv/bin/pytest \
  tests/test_imu_calibration.py \
  tests/test_settings.py \
  tests/test_workflows.py \
  tests/test_web.py -q
```

**Step 6: Commit**

```bash
git add src/asl_glove/imu_calibration.py src/asl_glove/settings.py \
  src/asl_glove/workflows.py src/asl_glove/web.py \
  tests/test_imu_calibration.py tests/test_settings.py \
  tests/test_workflows.py tests/test_web.py .env.example
git commit -m "feat: calibrate stationary gyro bias on the R4"
```

## Task 11: Add Minimal IMU Telemetry to the Existing Signal Page

**Files:**

- Modify: `src/asl_glove/static/index.html`
- Modify: `src/asl_glove/static/app.js`
- Modify: `src/asl_glove/static/styles.css`
- Modify: `tests/test_static_dashboard.py`

**Step 1: Write failing asset tests**

Require:

- six numeric values with units: accel X/Y/Z and gyro X/Y/Z;
- separate IMU state and calibration status;
- one button labeled `Calibrate stationary bias`;
- honest absent/fault/stale/ready states;
- no 3D canvas, Three.js, CDN, React, gradient, or new polling loop;
- high-frequency telemetry is not placed inside `aria-live`;
- current five-channel trace and Train/Predict navigation remain.

**Step 2: Confirm RED**

```bash
.venv/bin/pytest tests/test_static_dashboard.py -q
```

**Step 3: Implement the restrained panel**

Use the existing WebSocket snapshot. Update text only when a new packet key arrives.
Show:

- acceleration in g to three decimals;
- gyro in degrees/second to one decimal;
- address/status;
- current calibration ID and pass/fail message.

Do not add an orientation cube. A six-value diagnostic table is more truthful and faster
to debug.

**Step 4: Confirm GREEN**

```bash
.venv/bin/pytest tests/test_static_dashboard.py tests/test_web.py -q
```

**Step 5: Manually verify on the R4 dashboard**

Check desktop and narrow viewport, keyboard focus, disconnect/reconnect, absent IMU, and
successful/failed stationary calibration. Train and Predict must still work.

**Step 6: Commit**

```bash
git add src/asl_glove/static tests/test_static_dashboard.py
git commit -m "feat: show honest IMU telemetry on the signal page"
```

## Task 12: Derive Versioned 30x8 Motion Features

**Files:**

- Create: `src/asl_glove/motion_features.py`
- Create: `tests/test_motion_features.py`
- Modify: `src/asl_glove/features.py`
- Modify: `tests/test_features.py`

**Step 1: Write failing deterministic feature tests**

Define two feature specs from the same motion recordings:

- `flex-motion-baseline-v1`: 30 timesteps x 5 normalized flex channels = 150 values;
- `flex-imu-motion-v1`: 30 timesteps x the same 5 normalized flex channels plus 3
  corrected gyro channels = 240 values.

Pin this exact derivation contract:

1. require a schema-v2 `motion-raw-v1` recording of 150 ordered observations;
2. require the recording's flex `calibration_id` to resolve to the explicitly supplied
   profile and its `imu_calibration_id` to resolve to a passing artifact with the same
   `boot_id`; never substitute a newer “current” calibration;
3. reject any sequence gap, non-monotonic timestamp, adjacent gap above 60000 us, or
   first-to-last duration outside 2.90-3.05 seconds (150 samples at 50 Hz normally span
   about 2.98 seconds);
4. normalize each raw flex row with the recording-bound `CalibrationProfile` before
   interpolation; for the first pilot this is the existing
   `LEAN_FULL_RANGE_ADC_PROFILE`, so each value is clipped to `[0, 1]` as
   `raw_adc / 4095`;
5. subtract gyro bias in mdps in derived memory only, then divide by 1000 to obtain
   degrees/second;
6. use `timestamp_us - first_timestamp_us` and linearly interpolate onto 30 evenly
   spaced target times from the first through last valid observation;
7. flatten timestep-major: all channels for `t00`, then all channels for `t01`, through
   `t29`;
8. give the 240-value spec names such as `t00_thumb_norm` through
   `t29_gyro_z_dps`; the flex-only baseline uses the identical target times and first
   five channel values.

Tests cover constant signals, ramps, clipping, bias subtraction, unit conversion,
irregular but ordered timing, exact duration boundaries, duplicate timestamps, sequence
gaps, calibration/boot mismatch, and exact flattening order for both specs.

Also prove the existing static feature extractor returns identical bytes/values for v1
and a v2 packet sequence with the same flex readings.

**Step 2: Confirm RED**

```bash
.venv/bin/pytest tests/test_motion_features.py tests/test_features.py -q
```

**Step 3: Implement pure functions only**

Do not read current global calibration or files inside the numerical function. Pass the
recording and calibration explicitly so artifact provenance is testable.

Optional QA output may integrate corrected gyro using trapezoidal integration with angle
reset to zero at the first row. Keep that output separate from the 240-value feature
vector.

**Step 4: Confirm GREEN**

```bash
.venv/bin/pytest tests/test_motion_features.py tests/test_features.py -q
```

**Step 5: Commit**

```bash
git add src/asl_glove/motion_features.py src/asl_glove/features.py \
  tests/test_motion_features.py tests/test_features.py
git commit -m "feat: derive versioned flex and gyro motion features"
```

## Task 13: Build a Separate Motion Dataset and Model Artifact

**Files:**

- Create: `src/asl_glove/motion_dataset.py`
- Create: `src/asl_glove/motion_modeling.py`
- Create: `src/asl_glove/motion_model_artifacts.py`
- Create: `tests/test_motion_dataset.py`
- Create: `tests/test_motion_modeling.py`
- Create: `tests/test_motion_model_artifacts.py`
- Modify: `src/asl_glove/dataset.py`
- Modify: `tests/test_dataset.py`

**Step 1: Write failing compatibility and split tests**

Require:

- the committed all-v1 static canonical fingerprint remains byte-for-byte unchanged,
  including its recording/session IDs, label, calibration, start time, packet
  schema/boot/sequence/timestamp, and flex values;
- motion fingerprints include v2 raw content, capture profile, feature spec, and
  both flex and IMU calibration identities;
- one recording is one example;
- rows from one recording can never enter different splits;
- all recordings from one `session_id` stay together;
- invalid/duplicate recordings are rejected;
- motion model artifacts cannot be loaded by the static predictor and vice versa.

Pin motion-dataset readiness and the deterministic split:

- load motion data only from absolute `MOTION_DATA_ROOT`;
- require at least three eligible sessions;
- require each eligible session to contain at least ten `I_HELD` and ten `J`
  recordings and one explicit session-bound IMU calibration;
- mark an incomplete session as a visible dataset issue and block training;
- with seed `20260717`, rank session IDs by
  `sha256(f"{seed}\\0{session_id}")` and hold out exactly the lexicographically smallest
  digest; all remaining eligible sessions are training data;
- persist the exact train/test session IDs and never reshuffle during artifact load.

**Step 2: Confirm RED**

```bash
.venv/bin/pytest \
  tests/test_dataset.py \
  tests/test_motion_dataset.py \
  tests/test_motion_modeling.py \
  tests/test_motion_model_artifacts.py -q
```

**Step 3: Implement a separate motion pipeline**

Start with the same deterministic Random Forest family and train both
`flex-motion-baseline-v1` and `flex-imu-motion-v1` against the exact same session split.
Persist distinct artifacts under absolute `MOTION_MODEL_ROOT`. Each contract contains:

- artifact schema and feature spec;
- labels;
- exact feature names/order;
- dataset fingerprint;
- calibration IDs/policy;
- session split IDs;
- seed and hyperparameters;
- accuracy, macro F1, per-class metrics, and confusion matrix;
- training timestamp and package versions.

Never infer “motion” from vector length alone.

Preserve every static artifact safety property:

- reject relative roots, symlink roots, traversal, and artifact symlink entries;
- publish into a new immutable no-clobber directory and atomically replace only the
  `current` pointer;
- store and verify the manifest hash and model-byte hash;
- validate artifact schema, feature spec, feature count/names, exact RF type/classes,
  Python/library contract, dataset fingerprint, and calibration provenance before
  activation;
- perform all structural/hash/staleness checks before exactly one in-memory
  `joblib.load`;
- reject a stale dataset or missing/replaced calibration;
- make activation cancellation-safe so an older training job cannot replace a newer
  current artifact.

**Step 4: Confirm GREEN**

```bash
.venv/bin/pytest \
  tests/test_dataset.py \
  tests/test_motion_dataset.py \
  tests/test_motion_modeling.py \
  tests/test_motion_model_artifacts.py -q
```

**Step 5: Commit**

```bash
git add src/asl_glove/dataset.py src/asl_glove/motion_dataset.py \
  src/asl_glove/motion_modeling.py src/asl_glove/motion_model_artifacts.py \
  tests/test_dataset.py tests/test_motion_dataset.py \
  tests/test_motion_modeling.py tests/test_motion_model_artifacts.py
git commit -m "feat: train session-split motion models"
```

## Task 14: Add a Separate Motion Training and Prediction Workflow

**Files:**

- Modify: `src/asl_glove/workflows.py`
- Modify: `src/asl_glove/web.py`
- Create: `src/asl_glove/static/motion-train.html`
- Create: `src/asl_glove/static/motion-train.js`
- Create: `src/asl_glove/static/motion-predict.html`
- Create: `src/asl_glove/static/motion-predict.js`
- Modify: `src/asl_glove/static/workflow.js`
- Modify: `src/asl_glove/static/styles.css`
- Modify: `tests/test_workflows.py`
- Modify: `tests/test_workflow_web.py`
- Modify: `tests/test_static_dashboard.py`

**Step 1: Write failing workflow and API tests**

Use separate endpoints:

```text
POST /api/motion/sessions
POST /api/motion/captures/training
POST /api/motion/model/train
POST /api/motion/captures/prediction
```

The first pilot labels are:

- `I_HELD`: hold the I handshape still for three seconds;
- `J`: begin in the I handshape and trace the J motion during the window.

Do not add these labels to the A/B/C selector. Tests require a current passing IMU
calibration and schema-v2 source for motion operations. Creating a motion session binds
the calibration performed for that session. Each captured recording is written only
under `MOTION_DATA_ROOT` and stores that exact ID and current boot ID. A reboot, reseat,
new calibration, or session change blocks capture until the binding is explicit; never
patch an old recording with the new ID.

Add cross-workflow concurrency tests. Static capture/training/prediction, IMU calibration,
motion capture/training/prediction, and model activation all share the existing single
operation lock and cancellation discipline. Two coordinators must never consume the one
serial feed concurrently or publish overlapping workflow state. A cancelled/older model
job cannot activate after a newer operation.

**Step 2: Confirm RED**

```bash
.venv/bin/pytest \
  tests/test_workflows.py \
  tests/test_workflow_web.py \
  tests/test_static_dashboard.py -q
```

**Step 3: Implement the smallest separate pages**

Reuse the existing 500 ms countdown, three-second progress pattern, WebSocket state, and
restrained visual system. The operator instructions must distinguish “hold I still” from
“perform J during recording.”

Do not add automatic retraining. The user explicitly starts capture, training, and
prediction.

**Step 4: Confirm GREEN**

```bash
.venv/bin/pytest \
  tests/test_workflows.py \
  tests/test_workflow_web.py \
  tests/test_static_dashboard.py -q
```

**Step 5: Commit**

```bash
git add src/asl_glove/workflows.py src/asl_glove/web.py \
  src/asl_glove/static tests/test_workflows.py \
  tests/test_workflow_web.py tests/test_static_dashboard.py
git commit -m "feat: add explicit motion training and prediction"
```

## Task 15: Run the First Held-I Versus Moving-J Experiment

**Files:**

- Create: `docs/experiments/first-imu-i-vs-j.md`
- Runtime only, never Git:
  `/home/team11/asl-glove-runtime/motion/raw/**`
- Runtime only, never Git:
  `/home/team11/asl-glove-runtime/motion/models/**`
- Runtime only, never Git:
  `/home/team11/asl-glove-runtime/motion/reports/**`
- Runtime only, never Git:
  `/home/team11/asl-glove-runtime/imu-calibrations/**`

**Step 1: Verify flex and IMU quality before collection**

Record straight/bent range and stationary standard deviation for every flex channel.
Fix stuck, swapped, floating, or near-invariant flex channels before interpreting model
results. Run the 60-second IMU stream verifier and a fresh stationary calibration.

**Step 2: Collect independent recordings**

Minimum pilot:

- three separate collection sessions;
- at least ten `I_HELD` and ten `J` recordings per session;
- remove and re-seat/reform the glove between sessions;
- run and bind a new stationary calibration after each reseat and before that session's
  first recording;
- vary natural speed and small hand placement differences;
- never create multiple examples by splitting one three-second recording.

This yields at least 60 independent recordings. Keep raw recordings immutable even when
one is later marked unusable; exclusion belongs in a manifest/report.

**Step 3: Train two baselines on the same held-out sessions**

1. `flex-motion-baseline-v1`: resampled five-flex sequence only.
2. `flex-imu-motion-v1`: the chosen five-flex plus three-gyro sequence.

Use identical train/test session assignments and seed. Report accuracy, macro F1,
per-class precision/recall, confusion matrices, and prediction latency.

**Step 4: Interpret honestly**

The IMU experiment succeeds only if the held-out-session results show a repeatable
improvement over flex-only and live button-driven predictions match the gesture often
enough to demonstrate the motion distinction. Do not cite training accuracy or a
row-random split.

If results fail, inspect in this order:

1. label timing and gesture consistency;
2. packet loss/timestamp quality;
3. gyro bias/noise/clipping and axis mounting;
4. flex wiring/range;
5. session leakage;
6. feature/model choices.

Do not immediately add more sensors or a larger model.

**Step 5: Commit only the experiment protocol and aggregate results**

```bash
git add docs/experiments/first-imu-i-vs-j.md
git commit -m "docs: report first flex plus gyro motion experiment"
```

## Task 16: Complete Regression, Hardware, and Deployment Verification

**Files:**

- Modify: `README.md`
- Modify: `docs/TASKS.md`
- Modify: `docs/sensor-protocol.md`
- Modify: `firmware/README.md`
- Modify: `docs/experiments/first-imu-i-vs-j.md`

**Step 1: Run all automated checks on the R4**

```bash
cd /home/team11/asl-glove
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/pytest -q
git diff --check
```

Expected: complete suite passes. Record the exact test count and tool versions.

**Step 2: Recompile both firmware modes**

```bash
arduino-cli compile --profile flex_v1 firmware/flex_reader
arduino-cli compile --profile flex_imu_v2 firmware/flex_reader
```

**Step 3: Re-run real hardware acceptance**

- 60-second stream stays at 49-51 Hz with no malformed/device-error/ordering failures.
- USB disconnect shows disconnected/stale state; it never starts demo data.
- Reconnect recovers with a new boot ID.
- A/B/C static capture, training, model load, and button prediction still work.
- V1 fixture fingerprints/features/artifacts are unchanged.
- V2 raw recording saves and loads with all 11 channels.
- Stationary calibration failure/success is honest and separate from raw data.
- Signal page works without external network/CDNs and has no 3D visualization.
- Motion capture stores about 150 ordered rows and derives exactly 240 model values.
- Motion evaluation holds out complete sessions and compares flex-only with flex-plus-gyro.

**Step 4: Document operational rollback**

Fast rollback is a firmware rebuild with `ENABLE_MPU6050=0`; it restores schema-v1
emission while leaving additive R4 code capable of reading both versions. Do not delete
v2 recordings or rewrite models during rollback.

**Step 5: Commit and push**

```bash
git add README.md docs firmware/README.md
git commit -m "docs: complete first MPU6050 integration"
git push
```

## 7. Final Definition of Done

The first IMU implementation is complete only when all of these are true:

- [ ] Board and breakout identities, voltage levels, wiring, address, and WHO_AM_I are
      verified.
- [ ] IMU-disabled firmware retains the schema-v1 golden contract.
- [ ] IMU-enabled firmware emits one synchronized flex-plus-IMU schema-v2 row at 50 Hz.
- [ ] A missing/failing enabled IMU produces a visible device error, never fake zeros or
      silent v1 fallback.
- [ ] A 60-second real USB stream measures 49-51 Hz with zero malformed lines,
      unexplained drops, duplicates, backwards packets, or boot changes.
- [ ] Schema-v1 recordings and model behavior remain unchanged.
- [ ] Schema-v2 recordings atomically round-trip all five flex and six IMU axes and are
      never rewritten.
- [ ] Motion recordings/models/reports and IMU calibrations use their separate absolute
      R4 runtime roots and cannot enter the static A/B/C scanner.
- [ ] Stationary gyro bias is a separate immutable R4 artifact, bound at capture time;
      every session/reboot/reseat requires a new current calibration.
- [ ] The dashboard shows six numeric axes and honest health/calibration state without
      a 3D visualizer, React, gradients, or external CDNs.
- [ ] Static captures remain 30 samples at 10 Hz.
- [ ] Motion captures preserve approximately 150 ordered 50 Hz rows and resample to
      exactly 30 x 8 = 240 model values.
- [ ] One recording remains one independent example; entire sessions stay in one split.
- [ ] Held-I versus moving-J results compare flex-only and flex-plus-gyro on the same
      held-out sessions.
- [ ] The complete Python test/lint suite and both firmware builds pass on the R4.

## 8. Explicit Non-Goals

This first-IMU plan does not include:

- a second IMU;
- absolute position tracking;
- a 3D hand/orientation visualizer;
- IMU-based A/B/C retraining;
- speech-to-text or runtime text-to-speech;
- React;
- cloud hosting;
- user accounts;
- Wi-Fi/Bluetooth sensor transport;
- automatic retraining;
- accelerometer channels in the first motion model;
- production sourcing around the end-of-life MPU-6050 family.

## 9. Primary Hardware References

- Adafruit Feather ESP32-S3 pinout:
  https://learn.adafruit.com/adafruit-esp32-s3-feather/pinouts
- Adafruit MPU-6050 pinout:
  https://learn.adafruit.com/mpu6050-6-dof-accelerometer-and-gyro/pinouts
- Adafruit MPU6050 Arduino library:
  https://github.com/adafruit/Adafruit_MPU6050
- TDK MPU-6000/MPU-6050 datasheet:
  https://invensense.tdk.com/wp-content/uploads/2015/02/MPU-6000-Datasheet.pdf
- ESP32 Arduino ADC reference:
  https://docs.espressif.com/projects/arduino-esp32/en/latest/api/adc.html
- ESP32 Arduino USB CDC reference:
  https://docs.espressif.com/projects/arduino-esp32/en/latest/api/usb_cdc.html
