# ESP32 Flex Reader

This sketch is the hardware edge of the Friday path:

```text
five flex sensors -> ESP32 -> USB serial -> R4
```

It only samples raw flex-sensor ADC values and emits the version-1 newline JSON contract. Calibration, recording, classification, confirmation, APIs, and the dashboard stay on the R4.

## Board and pin checkpoint

The exact ESP32 variant has not been physically identified, so the repository intentionally has no compilable pin defaults and no guessed board target.

1. Read the exact model/module text printed on the ESP32.
2. Confirm the exact board target in Arduino IDE or with `arduino-cli board list`.
3. For native-USB variants such as S2/S3/C3-class boards, verify the board's USB mode and **USB CDC On Boot** setting so `Serial` appears as a data port on the Mac/R4; do not assume another ESP32 variant's setting.
4. Verify five unique ADC1-capable GPIOs against that board's official pinout.
5. Verify the flex voltage-divider output cannot exceed that board's ADC input limit. Measure the sensors and divider components; do not copy a resistor value from another glove.
6. Copy `config.example.h` to ignored `config.h` and replace all five `-1` sentinels.

```bash
cp firmware/flex_reader/config.example.h firmware/flex_reader/config.h
```

The sketch deliberately stops compilation while any pin remains `-1` or any two pins are equal. Exact ADC1 capability still requires the board-specific verification above.

## Compile and flash later

Do not substitute a generic board identifier. Once the connected board reports its exact FQBN:

```bash
arduino-cli compile --fqbn YOUR_EXACT_FQBN firmware/flex_reader
arduino-cli upload --fqbn YOUR_EXACT_FQBN --port YOUR_ESP32_PORT firmware/flex_reader
```

The upload port is the ESP32 attached to the Mac during firmware work, or to the R4 for the final real path. A data-capable USB cable is required.

## Runtime contract

- 115200 baud, one JSON object per line.
- Nominal 50 Hz schedule using rollover-safe `millis()` arithmetic and no blocking delay.
- Raw 12-bit ADC values in fixed thumb, index, middle, ring, pinky order.
- One random unsigned 32-bit `boot_id` per startup.
- Unsigned 32-bit `sequence` and `timestamp_ms` values that wrap naturally.
- No IMU, Wi-Fi server, inference, demo packets, or non-JSON status text on the data stream.

The parser and representative line live in `tests/test_protocol.py`; the static firmware guards live in `tests/test_firmware_contract.py`.
