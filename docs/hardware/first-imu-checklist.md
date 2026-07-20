# IMU Hardware Evidence and SparkFun LSM6 Rollout Checklist

## Current status

The 2026-07-17 MPU-6050 experiment is historical and was followed by a
successful restoration of `flex_v1`. It does not identify or validate the
current replacement IMU.

The SparkFun LSM6 identity, address, stationary measurements, and real R4
transport were verified on 2026-07-19. Mounted-axis signs still require
deliberate physical rotations, and the carrier photographs and voltage
measurements remain pending. Do not record private network details, USB serial
numbers, or raw serial captures in Git.

## Board identification

- ESP32: Adafruit Feather ESP32-S3 2MB PSRAM.
- Arduino FQBN:
  `esp32:esp32:adafruit_feather_esp32s3:USBMode=default,CDCOnBoot=cdc,UploadMode=cdc,PSRAM=enabled`.
- Arduino CLI: 1.5.1.
- ESP32 core: 3.3.10.

## Carrier identification

- SparkFun carrier product number and exact silkscreen: pending.
- Carrier front/back photograph review: pending.

Do not infer LSM6DS0 with a zero versus LSM6DSO with a letter O from a product
description. The register identity is authoritative.

## Voltage evidence

- Measured carrier input voltage: pending.
- Measured SDA/SCL pull-up voltage: pending.
- The ESP32-S3 I2C pins must never be pulled above 3.3 V.
- Confirm common ground before applying power.

## Wiring

| Feather ESP32-S3 | SparkFun LSM6 carrier | Purpose |
| --- | --- | --- |
| 3V / 3.3 V | 3V3 or verified safe input | Power |
| GND | GND | Common reference |
| SDA / GPIO 3 | SDA | I2C data |
| SCL / GPIO 4 | SCL | I2C clock |

Observed wiring/photo check: pending.

## Discovered address and WHO_AM_I

Compile and upload only the identity diagnostic first:

```bash
arduino-cli compile --profile lsm6_probe firmware/lsm6_probe
arduino-cli compile --upload \
  --profile lsm6_probe \
  --port "$ESP32_UPLOAD_PORT" \
  firmware/lsm6_probe
```

Stop the dashboard service before upload and capture the diagnostic directly
with pyserial. The probe reads only register `0x0F` at `0x6A` and `0x6B`.
Accept exactly one unique supported response:

| WHO_AM_I | Variant | Permitted production profile |
| --- | --- | --- |
| `0x68` | LSM6DS0 | `flex_lsm6ds0_v2` |
| `0x6C` | LSM6DSO | `flex_lsm6dso_v2` |

No response, an unknown value, or supported responses at multiple addresses
must abort the production upload and restore `flex_v1`.

- Live address: `0x6B`.
- Live WHO_AM_I: `0x6C`.
- Live variant: `LSM6DSO`.
- Operator record outside Git: seven consecutive matching reports were
  captured during the 2026-07-19 controlled rollout. The raw rows remain
  outside Git; production acceptance was recorded at
  `2026-07-19T18:00:16-04:00`.
- Derived `IMU_PROFILE_ID`:
  `lsm6dso_0x6b_fs500_map_px_py_pz_mount_r1`.

## Production selection

After a valid probe, write the ignored `firmware/flex_reader/config.h` with:

- the identity-matched backend;
- the exact detected `0x6A` or `0x6B` address;
- SDA GPIO 3 and SCL GPIO 4;
- the five separately verified flex pins.

Compile and upload only the matching `flex_lsm6ds0_v2` or
`flex_lsm6dso_v2` profile. A profile name does not select the backend, so
confirm that `config.h` matches it before compilation.

Configure these R4 `.env` values together only after the direct telemetry gate
passes:

```text
UNIFIED_DATA_ROOT=/home/team11/asl-glove-runtime/unified-v2/recordings
UNIFIED_DATASET_ROOT=/home/team11/asl-glove-runtime/unified-v2/datasets
UNIFIED_MODEL_ROOT=/home/team11/asl-glove-runtime/unified-v2/models
IMU_PROFILE_ID=<exact variant-and-address profile from the live probe>
```

The active production selection is `flex_lsm6dso_v2`, compiled with SDA GPIO
3, SCL GPIO 4, address `0x6B`, and the retained flex-pin mapping
`16,17,18,15,14`. The compile and upload both completed successfully before
the real serial service was restarted.

## Stationary measurements

Keep the mounted glove stationary through the ESP32's gyro-bias interval, then
record aggregate evidence outside Git.

- [x] Acceleration norm is near 1 g.
- [x] Bias-corrected angular velocity is near zero on X, Y, and Z.
- [x] Values are finite and do not sit at protocol clipping limits.
- [x] Packets sustain approximately 50 Hz with one stable boot ID.
- [x] Schema-v2 packets contain five flex, three gyro, three angle, and three
      acceleration values.

The direct gate retained 174 contiguous aggregate samples, including a
non-persistent 30-sample capture after the 25-sample bias interval. Median
period was 20 ms. Acceleration norm was 1009.1 mg median with a
997.9–1020.4 mg range. Post-bias gyro medians were 90, -90, and -20 mdps for
X, Y, and Z. The integrated angles reset at capture start and then changed
from zero without approaching their protocol limits.

Do not paste raw packet rows into this file.

## Slow rotation checks

After the stationary gate, record slow positive and negative rotations around
each mounted axis:

- X gyro sign and ESP32-integrated angle response: pending.
- Y gyro sign and ESP32-integrated angle response: pending.
- Z gyro sign and ESP32-integrated angle response: pending.
- Return-to-stationary gyro behavior: pending.

Acceleration is a live display value only. It is not a training input, is not
stored in unified recordings, and is not used to infer linear position.

## Bus errors

For both direct serial capture and the restarted real dashboard source:

- [x] `source.simulated` is false.
- [x] Source is connected and fresh.
- [x] Schema version is 2 and sequence numbers continue advancing.
- [x] Malformed, missing, duplicate, out-of-order, and restart counters remain
      zero throughout the acceptance window.
- [x] No identity, initialization, burst-read, or reconnect error appears.

The restarted R4 service advanced 401 packets in an eight-second live window.
All five transport-error counters remained zero, and five consecutive
WebSocket states advanced without a gap.

## Production restoration

`flex_v1` is the known-good rollback profile. Compile it before uploading the
diagnostic so rollback is already proven available:

```bash
arduino-cli compile --profile flex_v1 firmware/flex_reader
```

On any identity, compile, upload, telemetry, service-health, or legacy-hash
failure:

1. Stop the dashboard service.
2. Restore the backed-up ignored `config.h` and flex-reader sketch.
3. Rediscover and verify the Feather upload port.
4. Compile and upload `flex_v1`.
5. Restart the real serial dashboard service.
6. Require fresh, connected, non-simulated schema-v1 packets and stable zero
   transport-error counters.

Do not restart the dashboard while `lsm6_probe` remains flashed.

## Historical 2026-07-17 MPU-6050 checkpoint

This section preserves aggregate evidence from the earlier MPU-6050 experiment
only. That firmware was removed from production by the successful `flex_v1`
restoration described below. None of these values may be reused as SparkFun
LSM6 identity or telemetry evidence.

### Historical carrier identification

- MPU-6050 carrier model/silkscreen: not visually confirmed.
- Carrier front/back photographs: not recorded.
- Carrier input and SDA/SCL pull-up voltages: not measured.

### Historical discovered address and WHO_AM_I

- Discovered address: `0x68`.
- WHO_AM_I: `0x68`.
- I2C clock: 100 kHz.

### Historical stationary measurements

An 81-sample, 10 Hz stationary window produced:

| Channel | Mean | Minimum | Maximum | Population standard deviation |
| --- | ---: | ---: | ---: | ---: |
| Acceleration X (m/s^2) | -3.02846 | -3.08972 | -2.97240 | 0.01542 |
| Acceleration Y (m/s^2) | 0.45778 | 0.43814 | 0.48602 | 0.01061 |
| Acceleration Z (m/s^2) | 9.52520 | 9.47745 | 9.59835 | 0.02037 |
| Acceleration norm (m/s^2) | 10.00554 | 9.95880 | 10.09322 | 0.02113 |
| Gyro X (rad/s) | 0.07040 | 0.06582 | 0.07434 | 0.00158 |
| Gyro Y (rad/s) | 0.02103 | 0.01439 | 0.02425 | 0.00131 |
| Gyro Z (rad/s) | -0.00622 | -0.00773 | -0.00453 | 0.00068 |

This historical window passed for live, nonzero, unclipped, low-noise
MPU-6050 telemetry. Its acceleration norm was close to 1 g.

### Historical slow rotation checks

No deliberate X, Y, or Z rotation was proven. A second stationary window did
not count as axis evidence.

### Historical bus errors

- Missing-device events: zero across 182 captured samples.
- WHO_AM_I/read/init errors: zero.
- Runtime read errors: zero.
- Address remained `0x68`.

### Historical production restoration

The `flex_v1` image was compiled and restored. The Feather re-enumerated, and
the dashboard returned to a connected, non-simulated schema-v1 serial source.
A non-persistent 30-sample prediction capture completed with zero malformed,
missing, duplicate, or out-of-order packets. The training dataset and active
model were unchanged.
