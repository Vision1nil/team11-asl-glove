# ESP32 Flex Reader

This sketch is the hardware edge of the Friday path:

```text
five flex sensors -> ESP32 -> USB serial -> R4
```

It only samples raw flex-sensor ADC values and emits the version-1 newline JSON contract. Calibration, recording, classification, confirmation, APIs, and the dashboard stay on the R4.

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

## Compile and flash

```bash
FQBN='esp32:esp32:adafruit_feather_esp32s3:USBMode=default,CDCOnBoot=cdc,UploadMode=cdc,PSRAM=enabled'
arduino-cli compile --fqbn "$FQBN" firmware/flex_reader
arduino-cli upload --fqbn "$FQBN" --port /dev/ttyACM0 firmware/flex_reader
```

On the R4, Arduino CLI 1.5.1 and Espressif core 3.3.10 are installed under the `team11` account. The stable application serial path is recorded in `.env`; `/dev/ttyACM0` is used only for the short upload operation.

## Wiring probe

`firmware/pin_probe` reads every analog-capable exposed Feather header pin at 10 Hz and emits one JSON object per line. It does not use Wi-Fi or Bluetooth and never configures a header as an output. It is a temporary diagnostic, not an application sensor transport.

```bash
arduino-cli compile --fqbn "$FQBN" firmware/pin_probe
arduino-cli upload --fqbn "$FQBN" --port /dev/ttyACM0 firmware/pin_probe
```

## Runtime contract

- 115200 baud, one JSON object per line.
- Nominal 50 Hz schedule using rollover-safe `millis()` arithmetic and no blocking delay.
- Raw 12-bit ADC values in fixed thumb, index, middle, ring, pinky order.
- One random unsigned 32-bit `boot_id` per startup.
- Unsigned 32-bit `sequence` and `timestamp_ms` values that wrap naturally.
- No IMU, Wi-Fi server, inference, demo packets, or non-JSON status text on the data stream.

The parser and representative line live in `tests/test_protocol.py`; the static firmware guards live in `tests/test_firmware_contract.py`.
