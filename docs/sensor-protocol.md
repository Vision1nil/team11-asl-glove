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

## Compatibility behavior

- Missing required fields are rejected with the field name.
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
