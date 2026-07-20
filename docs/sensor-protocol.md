# ESP32 to R4 Sensor Protocol

## Transport

- Physical link: data-capable USB cable from the ESP32 to an R4 USB host port.
- Serial settings: 115200 baud, 8 data bits, no parity, 1 stop bit.
- Framing: one UTF-8 JSON object per line, terminated by `\n`.
- Maximum line size: 512 bytes, including optional whitespace and newline.
- Nominal sample rate: 50 packets per second.

The ESP32 sends sensor observations only. It does not normalize, label, train, infer, host the dashboard, or silently generate simulated readings.

## Version 1 packet

```json
{"schema_version":1,"boot_id":305419896,"sequence":4382,"timestamp_ms":87640,"flex":[432,618,502,711,355]}
```

| Field | Type | Rule |
| --- | --- | --- |
| `schema_version` | integer | Must be `1`. |
| `boot_id` | unsigned 32-bit integer | Generated once during ESP32 startup and unchanged until the next reboot. |
| `sequence` | unsigned 32-bit integer | Increments once per emitted packet and wraps modulo 2^32. Used to detect gaps. |
| `timestamp_ms` | unsigned 32-bit integer | ESP32 monotonic milliseconds, not wall-clock time; wraps modulo 2^32. |
| `flex` | array of five integers | Each value is a raw 12-bit ADC reading from `0` through `4095`. |

The `flex` channel order is fixed:

1. thumb
2. index
3. middle
4. ring
5. pinky

Pin numbers are deliberately not transmitted. They are firmware build configuration and remain blank in `.env` until the exact ESP32 board and wiring are physically verified.

## Version 2 wrist-motion packet

Version 2 is emitted only by an explicitly enabled MPU-6050 firmware build.
The checked default remains version 1.

```json
{"schema_version":2,"message_type":"sample","boot_id":305419896,"sequence":4382,"timestamp_ms":87640,"capture_id":41,"flex":[432,618,502,711,355],"gyro_mdps":[-850,125,3100],"angle_mdeg":[-25,10,84],"accel_mg":[12,-31,1004]}
```

| Field | Type | Rule |
| --- | --- | --- |
| `schema_version` | integer | Must be `2`. |
| `message_type` | string | Must be `"sample"`. |
| `boot_id` | unsigned 32-bit integer | Generated once at startup; capture preparation does not change it. |
| `sequence` | unsigned 32-bit integer | Increments once per emitted packet and is not reset by a capture command. |
| `timestamp_ms` | unsigned 32-bit integer | Uses the same monotonic, rollover-safe clock as version 1. |
| `capture_id` | unsigned 32-bit integer | `0` before the first prepared capture; otherwise the nonzero token requested by the R4. |
| `flex` | array of five integers | Raw 12-bit ADC readings in the same thumb-to-pinky order as version 1. |
| `gyro_mdps` | array of three signed integers | Bias-corrected X, Y, Z angular velocity in millidegrees/second. |
| `angle_mdeg` | array of three signed integers | Capture-relative X, Y, Z angles in millidegrees. |
| `accel_mg` | optional array of three signed integers | Display-only X, Y, Z acceleration in milligravity, each from `-16000` through `16000`. |

When present, `accel_mg` is sent to the dashboard as display-only telemetry. It
is not recorded as part of a gesture capture and is excluded from model
features, training, and inference. It does not represent an inferred position.

## Capture preparation command

The R4 prepares a wrist-motion capture by sending this newline-terminated
ASCII command on the same already-open serial connection:

```text
CAPTURE_START <token>
```

`token` is a nonzero unsigned 32-bit decimal integer. For a new token, the
ESP32 collects exactly 25 gyro samples at 50 Hz while the wrist is neutral,
averages the per-axis bias, sets all three relative angles to zero, resets the
trapezoidal integration state, and then begins publishing that token as
`capture_id`. Packets emitted during preparation retain the preceding
`capture_id`; the first packet carrying the requested token is the
acknowledgment that preparation finished.

Repeating a pending, active, or most recently completed token is idempotent
and does not restart the 25-sample calibration. A different token starts a
new preparation. Capture commands do not reset the boot ID, sequence counter,
sample clock, or scheduler, and the firmware never performs a periodic
automatic angle reset. The R4 starts its 30-sample motion window only after
it observes the requested token.

## Compatibility behavior

- Missing required fields are rejected with the field name.
- In version 2, `accel_mg` is optional; senders that omit it remain compatible.
  Version 1 rejects `accel_mg`, preserving its exact established contract.
- Unknown extra fields are ignored so a compatible sender may add optional telemetry later.
- Unsupported schema versions are rejected rather than guessed.
- JSON booleans are not accepted as integers.
- Malformed packets are counted and surfaced by the R4 source; one bad line must not crash the stream.
- A changed `boot_id` means the ESP32 restarted. The R4 resets its sequence/timestamp baselines and ends any active recording rather than counting the restart as packet loss.
- With an unchanged `boot_id`, sequence and timestamp differences are computed modulo 2^32 so normal counter rollover is not mistaken for a reboot.
- Sequence gaps and stale host receive time are transport health signals, not sensor values.
- One recording cannot span two `boot_id` values.

## Contract fixture

`tests/test_protocol.py` contains the representative firmware line shown above. Any firmware change that alters the schema, field names, channel order, ADC range, or framing must update the protocol version and its tests before deployment.

The matching Arduino sketch is `firmware/flex_reader/flex_reader.ino`. Its checked `config.example.h` keeps all GPIO values at `-1`; a local ignored `config.h` and an exact board FQBN are required before compilation. Until the physical ESP32 variant is identified, firmware compilation remains an explicit hardware checkpoint rather than a claimed pass.
