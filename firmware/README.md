# ESP32 Flex Reader

This sketch is the hardware edge of the Friday path:

```text
five flex sensors -> ESP32 -> USB serial -> R4
```

The checked default only samples raw flex-sensor ADC values and emits the
version-1 newline JSON contract. An explicitly enabled MPU-6050 build adds
bias-corrected wrist angular velocity and capture-relative angles in the
version-2 contract. Calibration, recording, classification, confirmation,
APIs, and the dashboard stay on the R4.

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
`team11` account. `firmware/flex_reader/sketch.yaml` pins that core, the exact
Feather FQBN, and the complete dependency set resolved for Adafruit MPU6050
2.2.9.

## Build profiles and live USB ports

`flex_v1` is the default profile and preserves the current five-flex-sensor
schema-v1 firmware. `flex_imu_v2` pins the libraries used by the opt-in
combined firmware. Selecting the profile alone never enables the IMU:
the ignored local `config.h` must explicitly set `ENABLE_MPU6050` to `1` after
the standalone hardware probe succeeds. The checked example keeps it `0`.

```bash
arduino-cli compile --profile flex_v1 firmware/flex_reader
arduino-cli compile --profile flex_imu_v2 firmware/flex_reader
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

With `ENABLE_MPU6050=1`, the R4 starts a capture by writing one exact ASCII
command on the already-open USB serial connection:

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
Capture commands never reset `boot_id`, `sequence`, or the sample scheduler,
and there is no timer-driven automatic angle reset.

An enabled sample has this field order:

```json
{"schema_version":2,"message_type":"sample","boot_id":305419896,"sequence":4382,"timestamp_ms":87640,"capture_id":41,"flex":[432,618,502,711,355],"gyro_mdps":[-850,125,3100],"angle_mdeg":[-25,10,84]}
```

`gyro_mdps` is the three-axis bias-corrected angular velocity in
millidegrees/second. `angle_mdeg` is the three-axis relative angle produced by
trapezoidal integration. The production v2 stream contains no acceleration
or inferred position values.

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
- The opt-in v2 build keeps the same five flex channels and adds only
  `capture_id`, `gyro_mdps`, and `angle_mdeg`.

The parser and representative line live in `tests/test_protocol.py`; the static firmware guards live in `tests/test_firmware_contract.py`.
