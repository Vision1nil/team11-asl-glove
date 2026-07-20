# ESP32 Flex Reader

This sketch is the hardware edge of the Friday path:

```text
five flex sensors -> ESP32 -> USB serial -> R4
```

The checked default only samples raw flex-sensor ADC values and emits the
version-1 newline JSON contract. Explicit compile-time MPU-6050, LSM6DS0, and
LSM6DSO backends add bias-corrected wrist angular velocity,
capture-relative angles, and display-only acceleration in the version-2
contract. Calibration, recording, classification, confirmation, APIs, and
the dashboard stay on the R4.

## Verified board and remaining pin checkpoint

The live USB device has been identified by both Linux and Arduino CLI as:

```text
Adafruit Feather ESP32-S3 2MB PSRAM
esp32:esp32:adafruit_feather_esp32s3
USB VID:PID 239A:811B
```

The verified compile options retain the board's TinyUSB serial defaults:

```text
USBMode=default,CDCOnBoot=cdc,UploadMode=cdc,PSRAM=enabled
```

The five physical signal pins and finger order still must be measured rather than guessed:

1. Flash `firmware/pin_probe` and inspect its JSON values.
2. Flex one finger at a time and identify the responsive board label.
3. Verify every selected signal remains between 0 and 3.3 V.
4. Copy `config.example.h` to ignored `config.h` and replace all five `-1` sentinels with the verified GPIO numbers in thumb-to-pinky order.

```bash
cp firmware/flex_reader/config.example.h firmware/flex_reader/config.h
```

The sketch deliberately stops compilation while any pin remains `-1` or any two pins are equal. The local values remain configurable and must match the live wiring proof above.

## Verify the Arduino toolchain

```bash
arduino-cli board list
arduino-cli version
arduino-cli core list
arduino-cli lib install "Adafruit MPU6050@2.2.9"
arduino-cli lib list | grep -E "Adafruit MPU6050|Adafruit BusIO|Adafruit Unified Sensor"
```

On the R4, Arduino CLI 1.5.1 and Espressif core 3.3.10 are installed under the
`team11` account. `firmware/flex_reader/sketch.yaml` pins that core and exact
Feather FQBN for every backend. Only the MPU rollback profile pins the complete
dependency set resolved for Adafruit MPU6050 2.2.9; the register-level LSM6
profiles have no external library.

## Build profiles and live USB ports

`flex_v1` is the default profile and preserves the current five-flex-sensor
schema-v1 firmware. The three v2 profiles keep MPU6050, LSM6DS0, and LSM6DSO
build inputs separate. A profile name does not select `IMU_BACKEND`; these
profiles pin only the toolchain and dependency set.
You must change the ignored `config.h` before each named compile so its
backend matches the profile and, for LSM6, the identity probe.

- `flex_v1` -> `IMU_BACKEND_NONE`
- `flex_imu_v2` -> `IMU_BACKEND_MPU6050`
- `flex_lsm6ds0_v2` -> `IMU_BACKEND_LSM6DS0`
- `flex_lsm6dso_v2` -> `IMU_BACKEND_LSM6DSO`

The checked example selects `IMU_BACKEND_NONE`.

```c
#define IMU_BACKEND IMU_BACKEND_NONE
#define IMU_SDA_PIN -1
#define IMU_SCL_PIN -1
#define IMU_I2C_ADDRESS 0x6A
```

Replace both `-1` IMU pin sentinels only after the exact wiring is verified.
LSM6 production builds stop at compile time if either pin is negative or both
pins are identical. Do not copy pin values from documentation into a build;
use only separately verified wiring. The MPU rollback backend continues to use
the board's default `SDA` and `SCL` definitions and ignores the LSM6 pin
sentinels.

For an LSM6 build, use only the address returned by the standalone probe and
select exactly one of `IMU_BACKEND_LSM6DS0` or `IMU_BACKEND_LSM6DSO`. Existing
ignored configurations with `ENABLE_MPU6050=1` still select the MPU rollback
backend. Before running each command below, inspect `config.h` and verify its
setting matches the mapping above; the command alone cannot select it.

```bash
arduino-cli compile --profile flex_v1 firmware/flex_reader
arduino-cli compile --profile flex_imu_v2 firmware/flex_reader
arduino-cli compile --profile flex_lsm6ds0_v2 firmware/flex_reader
arduino-cli compile --profile flex_lsm6dso_v2 firmware/flex_reader
```

Native USB can re-enumerate during a flash, so verify both paths immediately
before use rather than recording `/dev/ttyACM0` in `sketch.yaml`:

```bash
arduino-cli board list
export ESP32_UPLOAD_PORT="/dev/<verified-upload-device>"
export ESP32_RUNTIME_PORT="/dev/<verified-runtime-device>"
arduino-cli compile --upload \
  --profile flex_v1 \
  --port "$ESP32_UPLOAD_PORT" \
  firmware/flex_reader
```

The stable application serial path remains recorded in `.env`; the upload
device is only for the short flashing operation.

## Opt-in wrist-motion capture

With an identity-matched v2 backend, the R4 starts a capture by writing one
exact ASCII command on the already-open USB serial connection:

```text
CAPTURE_START 41
```

The newline-terminated token must be a nonzero unsigned 32-bit integer. The
firmware uses a fixed command buffer and does not pause its 50 Hz schedule
while reading commands. A new token collects exactly 25 successful gyro
samples, so the wearer must keep the wrist neutral for that 500 ms interval.
The firmware averages those samples independently on all three axes, zeroes
the three relative angles, and only then publishes the requested token.

Repeating the pending, active, or most recently completed token does not
restart calibration. A different token begins a new 25-sample calibration.
It immediately retires the prior active token, publishes capture ID zero,
and holds all three angles at zero throughout that calibration. Only sample
25 activates the new token; packets never retain the old token or stale angle
while the replacement bias is being collected.
Capture commands never reset `boot_id`, `sequence`, or the sample scheduler,
and there is no timer-driven automatic angle reset.

At successful startup, the firmware also performs one internal 25-sample
stationary bias using capture ID zero. This lets values-only Motion show
bias-corrected gyro and integrated ESP32 angle without sending a command.
That internal calibration never makes a recording token valid. After a sensor
failure and recovery, the firmware repeats the internal zero-token bias and
still requires a fresh nonzero `CAPTURE_START` for Train/Predict.

An enabled sample has this field order:

```json
{"schema_version":2,"message_type":"sample","boot_id":305419896,"sequence":4382,"timestamp_ms":87640,"capture_id":41,"flex":[432,618,502,711,355],"gyro_mdps":[-850,125,3100],"angle_mdeg":[-25,10,84],"accel_mg":[12,-31,1004]}
```

`gyro_mdps` is the three-axis bias-corrected angular velocity in
millidegrees/second. `angle_mdeg` is the three-axis relative angle produced by
trapezoidal integration. `accel_mg` is raw three-axis acceleration converted
to integer milli-g for live display only; it is not a model feature and no
linear position is inferred.

If identity/configuration or a sensor-frame read fails, the firmware emits no
schema-v2 sample. It clears capture/calibration readiness and the entire
partial command buffer, then retries identity/configuration once per 1000 ms
without blocking the scheduler. Idle sample deadlines do not postpone that
retry. After recovery the internal zero-token bias restores live Motion, but
the R4 must send a fresh nonzero `CAPTURE_START` for recording; an old token
is never silently resumed. While unavailable, the firmware continuously
consumes and discards serial input and resets the fixed parser. It drains once
more across the readiness transition, so even a command prefix received
during downtime without a newline cannot complete after recovery.

## Standalone LSM6 identity probe

`firmware/lsm6_probe` is a temporary identity-only diagnostic. It reads only
WHO_AM_I register `0x0F` at `0x6A` and `0x6B`. Identity `0x68` reports exact
variant `lsm6ds0`; identity `0x6C` reports exact variant `lsm6dso`. Unknown,
missing, or multiple matches are errors and never select a production
backend. Every line uses `diagnostic_version`; the probe never emits
`schema_version` packets and must not be connected to the dashboard parser.

```bash
arduino-cli compile --profile lsm6_probe firmware/lsm6_probe
```

Only after wiring and voltage are reviewed, upload the probe using freshly
verified upload/runtime ports. Record the exact address, register, identity,
and variant. Then restore `flex_v1`; only a later controlled test may select
and upload the matching LSM6 production backend.

## Standalone MPU-6050 probe

`firmware/imu_probe` is a temporary hardware diagnostic. It scans `0x68` and
`0x69`, validates WHO_AM_I, applies the planned ranges/filter, and prints all
six axes at 10 Hz. Every line uses `diagnostic_version`;
it is not a production sensor stream and must not be connected to the
dashboard parser.

Compile it without changing the device:

```bash
arduino-cli compile --profile imu_probe firmware/imu_probe
```

Only after the carrier voltage and wiring are reviewed, stop the dashboard
serial source, re-check the live port, upload, and monitor:

```bash
arduino-cli board list
export ESP32_UPLOAD_PORT="/dev/<verified-upload-device>"
arduino-cli compile --upload \
  --profile imu_probe \
  --port "$ESP32_UPLOAD_PORT" \
  firmware/imu_probe
arduino-cli board list
export ESP32_RUNTIME_PORT="/dev/<verified-runtime-device>"
arduino-cli monitor \
  --port "$ESP32_RUNTIME_PORT" \
  --config baudrate=115200
```

The probe must never be left as the application firmware. Restore the verified
five-flex-sensor build before restarting the dashboard:

```bash
arduino-cli board list
export ESP32_UPLOAD_PORT="/dev/<verified-upload-device>"
arduino-cli compile --upload \
  --profile flex_v1 \
  --port "$ESP32_UPLOAD_PORT" \
  firmware/flex_reader
arduino-cli board list
export ESP32_RUNTIME_PORT="/dev/<verified-runtime-device>"
```

Record the hardware result in
`docs/hardware/first-imu-checklist.md`; do not commit raw captures, serial
numbers, or private network details.

## Wiring probe

`firmware/pin_probe` reads every analog-capable exposed Feather header pin at 10 Hz and emits one JSON object per line. It does not use Wi-Fi or Bluetooth and never configures a header as an output. It is a temporary diagnostic, not an application sensor transport.

```bash
FQBN='esp32:esp32:adafruit_feather_esp32s3:USBMode=default,CDCOnBoot=cdc,UploadMode=cdc,PSRAM=enabled'
arduino-cli compile --fqbn "$FQBN" firmware/pin_probe
arduino-cli upload --fqbn "$FQBN" --port "$ESP32_UPLOAD_PORT" firmware/pin_probe
```

## Runtime contract

- 115200 baud, one JSON object per line.
- Nominal 50 Hz schedule using rollover-safe `millis()` arithmetic and no blocking delay.
- Raw 12-bit ADC values in fixed thumb, index, middle, ring, pinky order.
- One random unsigned 32-bit `boot_id` per startup.
- Unsigned 32-bit `sequence` and `timestamp_ms` values that wrap naturally.
- The default `flex_v1` build has no IMU, Wi-Fi server, inference, demo
  packets, or non-JSON status text on the data stream.
- An opt-in v2 build keeps the same five flex channels and adds `capture_id`,
  `gyro_mdps`, `angle_mdeg`, and display-only `accel_mg`.
- Every v2 line is formatted into a 512-byte buffer and is emitted only when
  `snprintf` confirms the complete line fits.
- A missing, mismatched, or failed IMU produces no fabricated v2 sample.

The parser and representative line live in `tests/test_protocol.py`; the static firmware guards live in `tests/test_firmware_contract.py`.
