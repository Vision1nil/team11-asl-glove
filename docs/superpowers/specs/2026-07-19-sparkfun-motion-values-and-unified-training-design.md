# SparkFun Motion Values and Unified Training Design

**Date:** 2026-07-19
**Status:** Approved for implementation
**Supersedes:** The acceleration-exclusion and Motion-page sections of
`docs/plans/2026-07-18-unified-flex-gyro-design.md`

## Goal

Use the real SparkFun LSM6-series IMU on the glove while preserving the
production flex-sensor path. The Motion page becomes a read-only numeric
instrument for three-axis angular velocity, ESP32-integrated relative angle,
and three-axis acceleration. Train and Predict use one recording-level model
with exactly 30 timesteps of 11 inputs: five flex values, three angular
velocities, and three relative angles.

Acceleration is display telemetry only. It is not saved in model recordings,
included in feature names, passed to the estimator, or used to calculate
linear position.

## Confirmed User Contract

- R4 address: `10.103.208.26`, account `team11`, explicit existing SSH key.
- Real path: flex sensors -> ESP32 -> USB serial -> R4 ->
  FastAPI/WebSocket -> offline dashboard.
- Motion displays values only. It has no session, recording, training,
  prediction, model, or reset controls.
- Angular velocity comes directly from the IMU.
- Relative angular position is calculated on the ESP32.
- Acceleration comes directly from the IMU.
- Each training timestep has exactly 11 inputs in this order:
  thumb, index, middle, ring, pinky, gyro X, gyro Y, gyro Z, angle X,
  angle Y, angle Z.
- The first unified labels remain `A`, `B`, `C`, `MILK`, `NEUTRAL`, and
  `OTHER`.
- Existing raw recordings and models remain immutable and isolated.
- Train/test separation remains recording-level.

## Hardware Identity Boundary

The SparkFun replacement was reported as `LSM6DS0` with a zero, but SparkFun
also sells `LSM6DSO` with the letter O. Before application firmware is
selected, a reversible probe reads register `0x0F` at I2C addresses `0x6A`
and `0x6B`:

- `0x68` selects the LSM6DS0 register map.
- `0x6C` selects the LSM6DSO register map.
- Any other value, no response, or responses at multiple addresses aborts
  the production upload.

Both production adapters use:

- configurable SDA and SCL pins;
- the detected I2C address;
- ±500 degrees/second gyroscope scale;
- ±2 g accelerometer scale;
- block-data update and little-endian auto-increment reads;
- checked six-byte gyro and six-byte accelerometer bursts;
- non-blocking one-second identity recovery after a read failure;
- the existing 25-sample stationary gyro-bias reset and trapezoidal angle
  integration.

The checked default remains flex-only. MPU6050 support remains an explicit
rollback profile and is not silently selected.

## Wire Protocol

Schema v1 remains byte-for-byte flex-only.

Schema v2 keeps all existing required fields and adds one optional compatible
display field:

```json
{
  "schema_version": 2,
  "message_type": "sample",
  "boot_id": 305419896,
  "sequence": 4382,
  "timestamp_ms": 87640,
  "capture_id": 41,
  "flex": [432, 618, 502, 711, 355],
  "gyro_mdps": [-850, 125, 3100],
  "angle_mdeg": [-25, 10, 84],
  "accel_mg": [12, -31, 1004]
}
```

`accel_mg` is exactly three signed integer milli-g values in
`[-16000, 16000]`. It is optional so already-produced schema-v2 MPU packets
remain readable. The selected SparkFun production firmware always emits it.
Schema v1 rejects all motion fields, including `accel_mg`.

`SensorPacket` carries `accel_mg` only to live status/WebSocket consumers.
Recording serializers select the 11 model channels explicitly and never
persist acceleration.

## Unified Training Contract

Train and Predict use one schema-v2 `CaptureController` and one primary
workflow. The separate `/api/motion/*` workflow and its artifact roots are
retired from runtime composition.

Each button press:

1. Creates a fresh nonzero capture token.
2. Sends `CAPTURE_START <token>` over the already-open real serial link.
3. Waits while the ESP32 collects 25 stationary gyro samples and resets its
   three integrated angles.
4. Selects exactly 30 packets at 100 ms deadlines.
5. Validates one boot ID, capture ID, strictly increasing timestamp and
   sequence, unchanged transport error counters, a fresh real source, and
   the exact schema-v2 vector shapes.

Feature extraction produces exactly 330 timestep-major values:

- calibrated flex values clipped to `[0, 1]`;
- `gyro_mdps / 1000` in degrees/second;
- `angle_mdeg / 1000` in degrees.

Acceleration is absent from raw recording CSV headers, recording hashes,
feature names, model matrices, and model manifests. Model and dataset
artifacts bind to the active flex calibration ID and verified IMU profile ID.
Old artifacts are reported as incompatible and left untouched.

## Motion Page

The page retains the shared header, navigation, real/simulated source
indicator, and local offline styling. Its main content is one semantic table:

| Sensor axis | Angular velocity | Relative angle | Acceleration |
| --- | ---: | ---: | ---: |
| X | degrees/second | degrees | g |
| Y | degrees/second | degrees | g |
| Z | degrees/second | degrees | g |

Rendering rules:

- consume the existing WebSocket snapshot;
- gate on a connected, fresh, real schema-v2 packet;
- require three finite values in every displayed vector;
- format angular values to two decimals and acceleration to three decimals;
- show explicit units in headers, not repeated beside every number;
- clear all values to an em dash on disconnect, stale data, simulation,
  schema mismatch, or malformed vectors;
- update at most 10 times per second and deduplicate by boot ID plus sequence;
- never put rapidly changing telemetry in an ARIA live region;
- never send a reset or capture command from the Motion page.

The visual direction is a restrained, utilitarian instrument table. It keeps
the current offline typography and palette, adds no gradients, no external
assets, and no badge-heavy status treatment.

## Failure and Recovery

- An absent or mismatched IMU emits no fabricated schema-v2 packet.
- A read failure invalidates the IMU and requires successful identity and
  configuration recovery before telemetry resumes.
- Recovery does not make a pending capture valid; a fresh capture reset is
  required.
- Invalid acceleration clears only the Motion display; it cannot change the
  11-channel model contract.
- A failed or partial capture is never persisted.
- Simulation cannot create recordings, train, or predict.
- The current flex-v1 firmware and service remain the rollback target until
  sustained real SparkFun telemetry is proven.

## Alternatives Considered

1. **Selected: additive schema-v2 acceleration.** This preserves existing
   schema-v2 gyro/angle recordings and keeps the model shape at 11 inputs.
2. **Schema v3 for acceleration.** Rejected because acceleration is optional
   display telemetry and does not change capture or model semantics.
3. **Add acceleration to the model.** Rejected because it would produce 14
   inputs, contradict the approved 11-input contract, and require a different
   recording/feature schema.
4. **Keep separate flex and motion models.** Rejected because Train would
   still use the wrong five-input path for A/B/C and the Motion page would
   retain controls the user explicitly removed.

## Verification

Completion requires:

- red-green tests for protocol, hub, Motion DOM behavior, recording
  exclusion, exact 30x11 feature order, recording-level splits, unified
  labels, artifact identity binding, real-source gates, and firmware source
  contracts;
- all retained Python and JavaScript tests;
- Ruff lint and format checks;
- Arduino compile success for flex-v1, MPU rollback, LSM6DS0, LSM6DSO, and
  the identity probe on the R4;
- a reversible live identity probe;
- a production upload only for the detected chip;
- stationary acceleration near 1 g, stationary gyro after bias near zero,
  deliberate X/Y/Z rotation evidence, and sustained 50 Hz serial health;
- end-to-end R4 API/WebSocket/dashboard checks with simulation false;
- proof that legacy recording, dataset, and model root hashes do not change.
