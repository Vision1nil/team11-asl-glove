# Unified Flex + Gyro Gesture Recognition Design

**Date:** 2026-07-18
**Status:** Approved for implementation
**Target R4 branch:** `feature/first-imu-implementation`

The Mac-only temporary patch worktree may use a different local branch name;
it is not an implementation or deployment target.

## Goal

Replace the duplicated flex-only and wrist-motion training paths with one
recording, dataset, model, and prediction workflow. Every new recording uses
the flex sensors and the gyroscope together. The first unified classifier
recognizes:

- `A`
- `B`
- `C`
- `MILK`
- `NEUTRAL`
- `OTHER`

The Motion page becomes a read-only instrument for inspecting live gyroscope
values. It does not create sessions, record data, train models, predict
gestures, or reset the gyroscope.

## Confirmed Boundaries

- Keep the current button-driven workflow: one 500 ms neutral reset followed
  by one three-second capture.
- Keep exactly 30 model timesteps, selected at 100 ms intervals.
- Use five flex channels, three gyroscope angular-velocity channels, and three
  gyro-derived relative-angle channels.
- Do not record or model accelerometer data.
- Do not calculate linear position.
- Do not implement continuous rolling prediction in this milestone.
- Treat the reported replacement as SparkFun `LSM6DS0`, but do not select or
  flash a driver until a live identity read distinguishes `LSM6DS0` (zero)
  from SparkFun `LSM6DSO` (letter O).
- Preserve all existing raw recordings and model artifacts unchanged.
- Never fill missing legacy IMU values with zeros or fabricate replacement
  samples.

## Selected Architecture

The existing primary Train and Predict workflow remains the public workflow.
Its mature dataset and model management surfaces are retained, but its
recording and feature contracts advance from the flex-only format to a
versioned schema-v2 format.

The useful schema-v2 capture, recording, feature, and model validation logic
from the isolated motion implementation moves into the primary workflow. The
separate motion workflow, API endpoints, model state, and storage settings are
then removed. This leaves one authoritative workflow rather than two systems
that can disagree.

The R4 remains the authoritative development and deployment environment. The
Mac is limited to the SSH tunnel, browser verification, and temporary patch
transport.

## Recording Contract

One recording contains exactly 30 ordered schema-v2 packets. Each timestep
contains 11 channels in this fixed order:

1. thumb flex
2. index flex
3. middle flex
4. ring flex
5. pinky flex
6. gyro X angular velocity
7. gyro Y angular velocity
8. gyro Z angular velocity
9. sensor X relative angle
10. sensor Y relative angle
11. sensor Z relative angle

The immutable raw recording stores the original integer wire values:

- five ADC readings
- `gyro_mdps[3]` in millidegrees per second
- `angle_mdeg[3]` in millidegrees
- the schema-v2 boot, sequence, timestamp, and capture identifiers needed to
  validate one reset-bound window
- the R4-validated IMU hardware profile identifier associated with the
  firmware build and physical axis mounting

The capture is accepted only when all 30 packets belong to the fresh capture
token issued for that button press. The selected packets must have one boot
identifier, one capture identifier, and strictly increasing device timestamps
and sequence numbers.

Selected sequence numbers are not required to be contiguous. The firmware
publishes at 50 Hz while the R4 intentionally selects at 10 Hz, so a healthy
window normally skips about five wire packets between model timesteps. The R4
snapshots the transport counters when capture begins and rejects the window if
missing, duplicate, out-of-order, or restart counters increase before capture
ends. It also rejects a stale packet, wrong schema, wrong token, backward
timestamp or sequence, missed sampling deadline, timeout, or malformed value.

## Feature Contract

The Random Forest receives one timestep-major vector:

```text
t00: five normalized flex, gyro X/Y/Z, angle X/Y/Z
t01: five normalized flex, gyro X/Y/Z, angle X/Y/Z
...
t29: five normalized flex, gyro X/Y/Z, angle X/Y/Z
```

That produces exactly `30 × 11 = 330` features.

- Flex values are normalized with the active five-channel calibration profile
  and clipped to `[0, 1]`.
- `gyro_mdps` values are divided by `1000` to produce degrees per second.
- `angle_mdeg` values are divided by `1000` to produce relative degrees.
- No aggregate mean/range features replace the ordered sequence.

Feature names and ordering are stored in the model manifest and validated
strictly when a model is loaded. Each raw recording stores its
`calibration_id`. One unified dataset may contain only recordings bound to its
declared calibration, the model manifest stores that identifier, and
prediction requires the matching active calibration. Full-range `/4095`
normalization is rejected for unified artifacts rather than silently mixed
with calibrated recordings.

The dataset and model are also bound to one `imu_profile_id`. That identifier
records the verified chip identity, I2C address, ±500 dps scale, axis mapping,
and mounting revision. Prediction requires the active R4 configuration to
match. A chip, scale, or physical mounting change requires a new dataset and
fresh recordings even when the wire schema remains version 2.

## Capture Flow

Train and Predict use the same capture controller:

1. The user presses Record or Start Prediction.
2. The R4 creates a fresh unsigned 32-bit capture token.
3. The R4 sends `CAPTURE_START <token>` to the ESP32.
4. During the 500 ms countdown, the firmware collects 25 stationary gyro
   samples at 50 Hz, computes the bias, and resets integrated angles.
5. The R4 waits for a fresh schema-v2 packet carrying the matching token.
6. The R4 selects exactly 30 packets at 100 ms deadlines.
7. Training saves the validated raw recording. Prediction extracts the same
   330 features without saving a recording.

Opening or viewing the Motion page never sends `CAPTURE_START`.

## Dataset and Model Contract

The unified label tuple is centralized as:

```text
A, B, C, MILK, NEUTRAL, OTHER
```

Training unlocks when the active unified dataset is clean and contains at
least five valid recordings per label. Train/test separation is performed at
the recording level; adjacent rows from one recording are never split across
train and test.

New unified recordings, dataset metadata, and models use these exact isolated
R4 roots:

```text
DATA_ROOT=/home/team11/asl-glove-runtime/unified-v2/recordings
DATASET_ROOT=/home/team11/asl-glove-runtime/unified-v2/datasets
MODEL_ROOT=/home/team11/asl-glove-runtime/unified-v2/models
```

The application rejects pairwise overlap among the three active roots. The
deployment preflight also rejects equality, nesting, or symlink resolution
into any of these legacy roots:

```text
/home/team11/asl-glove-runtime/recordings
/home/team11/asl-glove-runtime/datasets
/home/team11/asl-glove-runtime/models
/home/team11/asl-glove-runtime/motion/recordings
/home/team11/asl-glove-runtime/motion/models
```

On the first unified start, an empty dataset named `Unified flex + gyro` is
created and activated atomically. No recording is copied into it. Deployment
records file hashes for every legacy root before and after bootstrap, unified
recording deletion, unified model deletion, and final activation; every
legacy hash must remain identical.

Legacy artifacts may be reported as incompatible, but they are never silently
loaded into the unified model and retained delete APIs never receive a legacy
root.

All existing A/B/C samples must be recorded again under schema v2 before they
can participate in the unified model. This is required because their old raw
recordings contain no gyroscope values.

Model activation validates:

- unified artifact schema version
- exact six-label tuple
- exact 330 feature names and order
- exact dataset fingerprint and recording membership
- fitted classifier class order

## Versioned Artifact Shapes

The cutover increments every primary artifact that previously assumed three
classes or ten aggregate flex features:

- raw recording schema: version 2 with exactly 30 schema-v2 packets
- feature schema: `unified-window-v2` with exactly 330 names and values
- dataset metadata schema: version 2 with the exact six-label tuple and one
  calibration identifier plus one IMU hardware profile identifier
- dataset revision schema: version 2 with six counts, sorted recording IDs,
  and a schema-bound fingerprint
- model artifact schema: version 2 with six classifier classes and the exact
  feature schema
- metrics schema: six per-class entries and a 6×6 confusion matrix
- active dataset/model pointer schema: version 2 and incompatible-version
  rejection

Dataset fingerprints include the recording schema, ordered six-label tuple,
calibration identifier, IMU hardware profile identifier, raw packet values,
and sorted recording membership. Named-dataset create, append, list, activate,
and permanent-delete operations round-trip these six-class shapes without
accepting a legacy three-class tuple.

The launcher constructs exactly one primary capture controller using
`required_schema_version=2`, the shared packet feed, and the real serial
source as its reset preparer. It does not construct a
`MotionWorkflowCoordinator`. Demo mode may render generated flex telemetry but
cannot create unified sessions, recordings, models, or predictions.

## Dashboard Changes

### Train

- Offer all six labels.
- Describe one reset-bound three-second gesture window instead of a steady
  flex hold.
- Display six recording counts and the minimum needed for every label.
- Enable recording only for a fresh, real, non-stale schema-v2 source.
- Continue using the existing named-dataset and saved-model management UI.

### Predict

- Use the same reset-bound 30×11 capture as Train.
- Render probabilities for all six labels.
- Reject legacy flex-only models instead of attempting a prediction with the
  wrong feature shape.

### Motion

Replace all session, recording, training, prediction, and model controls with
one compact semantic table:

| Sensor axis | Angular velocity | Relative angle since reset |
| --- | ---: | ---: |
| X | degrees/second | degrees |
| Y | degrees/second | degrees |
| Z | degrees/second | degrees |

The table:

- reads the existing WebSocket packet; it adds no polling endpoint
- divides wire values by `1000`
- shows signed values with two decimal places
- labels axes as sensor X/Y/Z, not roll/pitch/yaw
- shows an em dash unless the source is connected, fresh, real, schema v2,
  and both vectors contain exactly three finite values
- updates visible values at no more than 10 Hz even though packets arrive at
  50 Hz
- does not place rapidly changing numbers in an ARIA live region

## Failure Handling

- Missing or stale IMU hardware keeps Train and Predict disabled and clears
  Motion values to em dashes.
- The current disconnected-IMU state is expected during the SparkFun swap and
  is not treated as a firmware regression.
- An invalid reset acknowledgement aborts the capture without saving data.
- A partially captured window is never persisted.
- Invalid recordings make the dataset untrainable and surface a specific
  issue; they are not skipped silently.
- Incompatible legacy models remain untouched and cannot be activated for the
  unified workflow.
- Simulation remains visibly marked and cannot silently replace the real
  serial source.

## SparkFun LSM6 Hardware Boundary

The replacement is reported as SparkFun `LSM6DS0`, with a zero. SparkFun also
sells SEN-18020 `LSM6DSO`, with a letter O, and its documentation explicitly
warns that the parts differ. They share common I2C addresses but have
incompatible register maps. The first powered hardware action is therefore a
minimal identity probe of register `0x0F` at addresses `0x6A` and `0x6B`:

```text
0x68 = LSM6DS0 (zero)
0x6C = LSM6DSO (letter O)
```

No application firmware is selected or flashed until that result is captured.
The matching implementation must adapt its gyroscope readings to the same
firmware wire contract:

- `gyro_mdps[3]`
- `angle_mdeg[3]`
- the existing reset-token behavior

Accelerometer bytes, even if provided by the chip, remain excluded. A future
decision to model acceleration requires explicit hardware evidence and a new
recording/feature schema; it is not a compatible implementation detail.

Both variants use `0x6B` by default and `0x6A` as the alternate address. The
selected gyro range is ±500 degrees/second, whose sensitivity is
`17.5 mdps/LSB` on both variants. Use the nearest output rate above the 50 Hz
firmware loop: 119 Hz for `LSM6DS0` or 104 Hz for `LSM6DSO`.

The sensor-specific adapter owns only initialization, explicit identity
validation, periodic recovery probing, and one checked little-endian six-byte
gyro burst. Its application-facing interface is:

```text
initialize_imu()
read_gyro_dps(float output[3])
```

The existing capture-token parser, 25-sample bias calibration, trapezoidal
integration, wire-value clamping, and schema-v2 emitter remain unchanged.

Use a small local `Wire` adapter for either LSM6 variant. This avoids an
Arduino package whose name confuses zero and letter O, whose identity check is
too weak, and whose basic settings enable acceleration. Variant-specific
constants are selected only after the identity probe.

Keep compile-time backends and profiles distinct:

- `flex_v1`: no IMU
- `flex_mpu6050_v2`: retained reversible MPU6050 path
- `flex_lsm6ds0_v2`: genuine zero variant
- `flex_lsm6dso_v2`: SparkFun SEN-18020 letter-O variant

Only the live identity-matched LSM6 profile is uploaded. The R4 configuration
publishes a matching `IMU_PROFILE_ID` that includes the verified address and
physical axis mapping.

If the IMU is absent or fails during startup, the firmware does not emit
fabricated schema-v2 packets. It retries a non-blocking identity and
initialization probe once per second. After recovery it discards the required
sensor warm-up readings, requires a new capture reset before recording or
prediction, and resumes ordinary telemetry without requiring an ESP32 reboot.

On a genuine `LSM6DS0`, enabling the gyroscope also powers the accelerometer
hardware at the same output rate. Compliance with this design means the
firmware never reads, serializes, stores, or trains on those acceleration
registers.

Before wiring or uploading, verify the breakout's logic voltage, onboard
pull-ups, I2C address selection, configured ESP32-S3 SDA/SCL pins, and physical
axis mounting. Power remains off while wiring changes are made.

## Test Strategy

Behavior changes follow red-green-refactor:

1. Write failing contract tests for the six labels and one schema-v2 primary
   recording.
2. Prove the exact 30×11 feature ordering and unit conversion.
3. Prove Train and Predict both require the matching reset token.
4. Prove ordinary 50 Hz-to-10 Hz selected sequence gaps are accepted while a
   transport counter increase, backward sequence, restart, or missed deadline
   rejects the window.
5. Prove recording-level train/test separation for all six classes.
6. Prove six-class dataset metadata, revisions, calibration binding,
   IMU-profile binding, fingerprints, metrics, pointers, and model artifacts
   round-trip.
7. Prove model artifacts reject legacy schemas, wrong labels, wrong
   calibration, wrong IMU profile, wrong features, and wrong dataset
   fingerprints.
8. Prove launcher composition creates one schema-v2 primary controller with
   the serial reset preparer and that demo mode cannot mutate unified state.
9. Prove primary API and WebSocket state has one workflow, every
   `/api/motion/*` endpoint is absent, and GET `/motion` remains a
   display-only page that consumes the shared WebSocket.
10. Prove the Motion page renders valid values, clears stale or malformed
   values, and cannot start a reset or capture.
11. Prove the Train and Predict DOM renders all six classes and gates controls
   on a fresh schema-v2 source.
12. Prove unified-root overlap rejection, fresh-dataset bootstrap, unified
    deletion containment, and byte-identical legacy roots.
13. Run the complete Python suite, Ruff lint/format checks, browser DOM tests,
    the retained firmware profiles, and both compile-time LSM6 profiles on the
    R4.
14. Prove an absent-at-boot IMU produces no fabricated v2 packet, periodic
    probing recovers after connection, and capture remains locked until a
    fresh reset completes.
15. Prove each LSM6 profile accepts only its expected `WHO_AM_I` value, rejects
    unknown or mismatched identities, and requires the detected chip and
    address to match the configured `IMU_PROFILE_ID`.
16. Prove the LSM6 adapters never read acceleration output registers and that
    acceleration fields are absent from wire packets and immutable raw
    recordings.

Live SparkFun telemetry validation is a separate final gate that remains
pending until the new board is identified, wired, and powered.

## Rollout

1. Keep the current deployed feature service running while implementation and
   offline verification occur in the R4 worktree.
2. Hash all legacy roots, validate the exact unified-v2 roots, and bootstrap
   the fresh active unified dataset without modifying legacy roots.
3. Stop the old feature service only for the controlled deployment window.
4. Start the unified service against the real serial path.
5. Verify the dashboard, health API, WebSocket, and stale-source behavior.
6. Build-test both LSM6 adapters, then, after the SparkFun board is ready, run
   the identity probe and upload only the identity-matched profile before
   validating real stationary and deliberate-motion packets.
7. Record fresh examples for all six labels before training the first unified
   model.

## Primary Hardware References

- [SparkFun Qwiic LSM6DSO hookup guide](https://learn.sparkfun.com/tutorials/qwiic-6dof-lsm6dso-breakout-hookup-guide/all)
- [SparkFun SEN-18020 product page](https://www.sparkfun.com/products/18020)
- [SparkFun LSM6DSO Arduino library](https://github.com/sparkfun/SparkFun_Qwiic_6DoF_LSM6DSO_Arduino_Library)
- [ST LSM6DS0 datasheet](https://www.st.com/resource/en/datasheet/lsm6ds0.pdf)
- [ST LSM6DSO datasheet](https://www.st.com/resource/en/datasheet/lsm6dso.pdf)
