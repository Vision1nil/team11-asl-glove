# First MPU-6050 Hardware Evidence

Status: electrical identity, stationary telemetry, bus health, and production
restoration passed on 2026-07-17. Carrier visual/voltage evidence and deliberate
axis-rotation checks remain pending.

This report records the first hand-mounted IMU proof without serial numbers,
private network details, or raw runtime captures.

## Board identification

- ESP32: Adafruit Feather ESP32-S3 2MB PSRAM.
- USB identity: verified on the R4 as Adafruit VID:PID `239A:811B`.
- Arduino FQBN:
  `esp32:esp32:adafruit_feather_esp32s3:USBMode=default,CDCOnBoot=cdc,UploadMode=cdc,PSRAM=enabled`.
- Board photograph and silkscreen record: pending.

## Carrier identification

- MPU-6050 carrier model/silkscreen: pending visual confirmation.
- Carrier front/back photographs: pending.
- Do not infer regulator or level-shifter behavior from the sensor identity.

## Voltage evidence

- User reported the carrier powered before the standalone probe.
- Measured carrier input voltage: pending.
- SDA/SCL pull-up voltage: pending.
- The ESP32-S3 I2C pins must never be pulled above 3.3 V.

## Wiring

| Feather ESP32-S3 | MPU-6050 carrier | Purpose |
| --- | --- | --- |
| 3V / 3.3 V | VIN or verified 3.3 V input | Power |
| GND | GND | Common reference |
| SDA / GPIO 3 | SDA | I2C data |
| SCL / GPIO 4 | SCL | I2C clock |

Observed wiring/photo check: pending.

## Discovered address and WHO_AM_I

- Discovered address: `0x68`.
- WHO_AM_I: `0x68`.
- I2C clock: 100 kHz.

## Toolchain

- Arduino CLI: 1.5.1.
- ESP32 core: 3.3.10.
- Adafruit MPU6050: 2.2.9.
- Adafruit BusIO: 1.17.4.
- Adafruit Unified Sensor: 1.1.15.

## Stationary measurements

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

Result: pass for live, nonzero, unclipped, low-noise telemetry. The acceleration
norm is close to 1 g. The stable gyro offsets, especially X, confirm that
R4-side stationary bias calibration is required before motion features are
derived.

## Slow rotation checks

Record a slow positive and negative rotation around each mounted axis:

- X response: pending.
- Y response: pending.
- Z response: pending.

A second 101-sample window remained statistically stationary, so it does not
count as a deliberate rotation proof.

## Bus errors

- Missing-device events: zero across 182 captured samples.
- WHO_AM_I/read/init errors: zero.
- Runtime read errors: zero.
- Address stability: `0x68` in both windows.

## Production restoration

Before this checkpoint is complete:

- flash the known-good `flex_v1` profile;
- restart the real serial dashboard source;
- verify connected, non-simulated schema-v1 packets with a stable malformed
  count;
- perform one existing A/B/C button capture.

Result: pass. The `flex_v1` image was compiled and restored, the Feather
re-enumerated, and the dashboard returned to a connected, non-simulated
schema-v1 serial source. A non-persistent 30-sample prediction capture
completed successfully with zero malformed, missing, duplicate, or
out-of-order packets. The training dataset and active model were unchanged.
