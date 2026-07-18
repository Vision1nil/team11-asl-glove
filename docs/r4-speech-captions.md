# Optional R4 speech captions

This guide installs and verifies the optional speech-caption path on the
Raspberry Pi 4 Model B, called the **R4** throughout this project.

Friday's primary path remains real and unchanged:

```text
flex sensors -> ESP32 -> USB serial -> R4 -> FastAPI/WebSocket -> dashboard
```

Speech captions are outside Friday's default scope. They are opt-in additions:

```text
USB microphone -> R4 -> OpenAI transcription
                         +-> /captions dashboard
                         +-> 320x240 ST7789 LCD
```

The caption path never substitutes generated sensor data for the ESP32. This
application does not persist audio or transcripts locally; caption state exists
only in R4 memory for the active process. The browser receives caption state
from the R4 and never receives the OpenAI credential.

This is still a cloud transcription path. When listening, audio is sent to OpenAI.
OpenAI's current data-controls table lists `/v1/realtime`. For this endpoint,
data is not used to train OpenAI models by default. There is no application-state retention.
However, default abuse-monitoring logs may include customer content and be
retained for up to 30 days. The endpoint is eligible for Zero Data Retention,
but only organizations approved by OpenAI for retention controls can configure
ZDR for an eligible project. Review the current
[OpenAI API data-controls and endpoint-retention table](https://developers.openai.com/api/docs/guides/your-data#default-usage-policies-by-endpoint)
before using the microphone with sensitive speech.

## Known hardware identifiers

Use names that remain stable when USB enumeration order changes:

- ESP32:
  `/dev/serial/by-id/usb-Adafruit_Feather_ESP32-S3_70:04:1d:ce:00:1c-if00`
- USB microphone: `plughw:CARD=Device,DEV=0`
- LCD SPI device after SPI is enabled: `/dev/spidev0.0`

The R4's IP address is assigned by DHCP and can change. Substitute the current
address wherever this guide shows `R4_IP_ADDRESS`; do not save an old address
in the project configuration.

## 1. Deploy an isolated candidate

Do not overwrite `/home/team11/asl-glove` or its existing virtual environment.
Keep the current deployment available as the rollback target.

From the development Mac, first require a clean, verified commit and record its
full SHA:

```bash
git status --short
git rev-parse HEAD
git bundle create /tmp/asl-glove-speech.bundle HEAD
scp /tmp/asl-glove-speech.bundle team11@R4_IP_ADDRESS:/tmp/
```

On the R4, replace `<12-char-sha>` and `<full-sha>` with the values just
recorded:

```bash
ssh team11@R4_IP_ADDRESS
mkdir -p /home/team11/deployments
git clone /tmp/asl-glove-speech.bundle \
  /home/team11/deployments/asl-glove-speech-<12-char-sha>
cd /home/team11/deployments/asl-glove-speech-<12-char-sha>
git checkout --detach <full-sha>
git status --short
```

The final status command must print nothing. This proves the candidate source
matches the transferred commit without touching the current deployment.

## 2. Install the Bookworm system packages

Install ALSA, the DejaVu font, virtual-environment support, and the
Debian-packaged GPIO/SPI compatibility layers:

```bash
sudo apt update
sudo apt install \
  alsa-utils \
  fonts-dejavu-core \
  python3-venv \
  python3-lgpio \
  python3-rpi-lgpio \
  python3-spidev
```

Use `rpi-lgpio` as the `RPi.GPIO` compatibility implementation on Debian 12.
The R4's `/etc/pip.conf` adds piwheels as a package source. Its rebuilt
`Adafruit-Blinka` 9.1.0 wheel has different dependency metadata that pulls in
classic `RPi.GPIO`, `rpi_ws281x`, and Pi 5 packages. The
[official PyPI metadata for Adafruit-Blinka 9.1.0](https://pypi.org/pypi/Adafruit-Blinka/9.1.0/json)
does not declare those dependencies.

Do not repair a venv that resolved the piwheels rebuild. Use a fresh candidate
checkout with no `.venv`, then create a candidate-only environment with access
to the Bookworm packages:

```bash
if test -e .venv; then
  echo "FAIL: .venv already exists; use a fresh candidate checkout"
  exit 1
fi

python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install --upgrade pip
PIP_CONFIG_FILE=/dev/null .venv/bin/python -m pip install --index-url https://pypi.org/simple -e '.[dev,r4]'
```

`PIP_CONFIG_FILE=/dev/null` ignores the R4's pip configuration for this
command, while `--index-url` selects official PyPI explicitly. The R4 extra
pins `Adafruit-Blinka==9.1.0` so the verified wheel contract is repeatable.

Verify the distribution metadata and the actual imported module before running
the dashboard, diagnostic, or any LCD code:

```bash
.venv/bin/python -m pip show rpi-lgpio

if .venv/bin/python -m pip show RPi.GPIO; then
  echo "FAIL: classic RPi.GPIO still exists in the candidate venv"
  exit 1
else
  echo "PASS: classic RPi.GPIO distribution is absent"
fi

.venv/bin/python - <<'PY'
import RPi.GPIO as GPIO

print(GPIO.__file__)
print(GPIO.VERSION)
assert GPIO.__file__ == "/usr/lib/python3/dist-packages/RPi/GPIO/__init__.py"
assert GPIO.VERSION == "0.7.2"
PY
```

`pip show rpi-lgpio` must report the Bookworm package, `pip show RPi.GPIO` must
be absent, and the import must resolve to
`/usr/lib/python3/dist-packages/RPi/GPIO/__init__.py` with compatibility version
`0.7.2`.

Do not use `pip check` as the acceptance gate in this
`--system-site-packages` environment. Modern pip also reads OS package
metadata, and the `Send2Trash 1.8.1b0` distribution inherited from Bookworm
contains the legacy invalid optional requirement
`sys-platform (=="darwin")`. Pip 25 and 26 therefore stop on that unrelated
parser error. [Pip 24.1 removed support for legacy dependency
specifiers](https://pip.pypa.io/en/stable/news/#v24-1b1). Do not downgrade pip
to hide the error. Do not install another Send2Trash copy merely to shadow the
OS package. Use the targeted checks above, then require the hardware preflight
below to pass its Blinka metadata and GPIO compatibility checks.

The display package follows Adafruit's Raspberry Pi/CircuitPython approach:

- [CircuitPython on Raspberry Pi](https://learn.adafruit.com/circuitpython-on-raspberrypi-linux/installing-circuitpython-on-raspberry-pi)
- [Adafruit 2.0-inch ST7789 Python setup](https://learn.adafruit.com/2-0-inch-320-x-240-color-ips-tft-display/python-wiring-and-setup)

## 3. Enable SPI and reboot

Enable the R4's hardware SPI interface:

```bash
sudo raspi-config nonint do_spi 0
sudo reboot
```

Reconnect after the reboot and require the SPI node:

```bash
ssh team11@R4_IP_ADDRESS
test -e /dev/spidev0.0
```

If that command returns nonzero, stop before testing the LCD. Running the
caption service without a working SPI node can still serve the dashboard, but
it cannot prove LCD output.

## 4. Wire the LCD with the R4 powered off

Shut down the R4 and remove power before moving jumper wires:

```bash
sudo poweroff
```

Wire the Adafruit 2.0-inch 320x240 ST7789 display as follows. GPIO numbers are
Broadcom names, not sequential physical-header numbers.

| LCD label | R4 connection | Physical pin | Purpose |
| --- | --- | ---: | --- |
| `VIN` | 3.3V | 1 or 17 | Display power |
| `GND` | Ground | 6 | Common ground |
| `SCK` / `CLK` | GPIO11 | 23 | SPI clock |
| `MOSI` | GPIO10 | 19 | SPI data from R4 |
| `TFTCS` / `CS` | GPIO8 / CE0 | 24 | Display chip select |
| `D/C` | GPIO25 | 22 | Data/command select |
| `RST` | GPIO24 | 18 | Display reset |
| `BL` / `LITE` | disconnected, or held at 3.3V/high | — | Backlight |

`CE0` is the native hardware chip-select owned by `/dev/spidev0.0`. When
`LCD_CS_PIN=CE0`, the display adapter leaves chip-select to the SPI driver and
does not claim GPIO8 a second time. A different symbolic chip-select remains a
manual GPIO setting.

Leave `MISO`, SD-card, and touchscreen pins disconnected for this feature. When
`BL` is disconnected because the display board pulls it high, leave
`LCD_BACKLIGHT_PIN=` blank. Do not connect `BL` to a GPIO unless the
configuration and voltage have been deliberately verified.

The corresponding application settings are:

```dotenv
LCD_ENABLED=true
LCD_CS_PIN=CE0
LCD_DC_PIN=D25
LCD_RESET_PIN=D24
LCD_BACKLIGHT_PIN=
LCD_ROTATION=90
LCD_BAUDRATE=24000000
```

The photo alone is not proof of the final wiring. The real static LCD test in
step 7 is the acceptance check.

## 5. Confirm the USB devices

Reconnect power, the ESP32 USB cable, and the USB microphone.

List ALSA capture names:

```bash
arecord -L
```

Require `plughw:CARD=Device,DEV=0` in that output. The `plughw` layer converts
the microphone's native format to the caption service's mono 24 kHz signed
16-bit PCM contract.

The exact raw capture shape can be checked without creating an audio file:

```bash
arecord \
  --quiet \
  --device plughw:CARD=Device,DEV=0 \
  --format S16_LE \
  --channels 1 \
  --rate 24000 \
  --file-type raw \
  --samples 24000 \
  /dev/null
```

Require the stable ESP32 serial path too:

```bash
test -e \
  /dev/serial/by-id/usb-Adafruit_Feather_ESP32-S3_70:04:1d:ce:00:1c-if00
```

The caption diagnostic only observes whether that path exists. It never opens
the serial port, so it cannot interfere with the real flex stream.

## 6. Create the candidate configuration

Create an ignored, candidate-local `.env`:

```bash
cp .env.example .env
chmod 600 .env
```

Keep the established runtime roots and real serial source. Set these values:

```dotenv
SENSOR_SOURCE=serial
SERIAL_PORT=/dev/serial/by-id/usb-Adafruit_Feather_ESP32-S3_70:04:1d:ce:00:1c-if00
SERIAL_BAUD=115200

DATA_ROOT=/home/team11/asl-glove-runtime/recordings
MODEL_ROOT=/home/team11/asl-glove-runtime/models

WEB_HOST=127.0.0.1
WEB_PORT=8001

CAPTION_SERVICE_ENABLED=true
OPENAI_API_KEY=
CAPTION_MODEL=gpt-realtime-whisper
CAPTION_DELAY=low

AUDIO_DEVICE=plughw:CARD=Device,DEV=0
AUDIO_SAMPLE_RATE=24000
AUDIO_CHUNK_MS=20
AUDIO_RMS_THRESHOLD=500
AUDIO_SILENCE_MS=700
AUDIO_SOFT_COMMIT_MS=4000
AUDIO_MAX_UTTERANCE_MS=10000

LCD_ENABLED=true
LCD_CS_PIN=CE0
LCD_DC_PIN=D25
LCD_RESET_PIN=D24
LCD_BACKLIGHT_PIN=
LCD_ROTATION=90
LCD_BAUDRATE=24000000
```

Leave `OPENAI_API_KEY=` blank for the first hardware and safe-error checks.
Later, paste the real key after the equals sign only in this ignored R4 file.
Never put it in Git, a browser request, terminal output, screenshots, or the
diagnostic command line.

## 7. Run the real hardware diagnostics

The diagnostic refuses to claim hardware success on a non-R4 host. It returns
exit code `2` and `SKIP` when real R4 hardware checks were not run. On the R4,
each line is explicitly labeled:

- `PASS`: the real check completed;
- `WARN`: the observation is real but needs another check or human confirmation;
- `FAIL`: the requested hardware or configuration check failed;
- `SKIP`: the real hardware check was not run.

Show the command contract:

```bash
.venv/bin/python scripts/check_caption_hardware.py --help
```

Run the non-opening preflight first:

```bash
.venv/bin/python scripts/check_caption_hardware.py \
  --env .env \
  --check preflight
```

Preflight calls `arecord -L`, verifies the configured audio name, observes SPI
and stable serial paths, checks that classic `RPi.GPIO` is absent, and requires
the Bookworm `rpi-lgpio` module when the LCD is enabled. It reports only whether
an OpenAI credential is configured and never prints that credential. It also
rejects missing Blinka or an installed Blinka whose requirements name
`RPi.GPIO`, because that metadata identifies the piwheels rebuild even when
someone has manually removed the classic wheel.

Speak during the bounded microphone check:

```bash
.venv/bin/python scripts/check_caption_hardware.py \
  --env .env \
  --check audio \
  --capture-seconds 3
```

The raw PCM is held in process memory, measured, and discarded. A real device
name and nonzero RMS should be reported. No `.raw` or `.wav` file is created.
An RMS of zero is a warning, not fake microphone success.

Watch the real LCD during:

```bash
.venv/bin/python scripts/check_caption_hardware.py \
  --env .env \
  --check lcd \
  --lcd-hold-seconds 3
```

Successful ST7789 calls prove only that the driver accepted both SPI writes.
The display is write-only, so software cannot read visible pixels back or prove
the panel, backlight, and wiring are working. The command therefore always
reports:

```text
WARN LCD: SPI writes completed; visually confirm LCD STATIC TEST then NOT LISTENING
```

A person must see the static `LCD STATIC TEST` frame followed by the exact
`NOT LISTENING` state before recording the LCD check as accepted. A
software-rendered image, successful SPI call, or test double is not visual
confirmation.

After individual troubleshooting, run all checks:

```bash
.venv/bin/python scripts/check_caption_hardware.py \
  --env .env \
  --check all \
  --capture-seconds 3 \
  --lcd-hold-seconds 3
```

The diagnostic intentionally does not call OpenAI. Live transcription requires
the separate acceptance check below and a real key.

## 8. Start safely on candidate port 8001

First prove that the candidate dashboard works without claiming the ESP32 is
connected. Keep the existing production process running and start the candidate
with explicit demo sensor data:

```bash
cd /home/team11/deployments/asl-glove-speech-<12-char-sha>
.venv/bin/python scripts/run_dashboard.py --env .env --demo --port 8001
```

From the Mac, open a separate loopback tunnel:

```bash
ssh -L 8001:127.0.0.1:8001 team11@R4_IP_ADDRESS
```

Open <http://127.0.0.1:8001/captions>. With the key still blank:

1. The page loads and shows that listening is off.
2. The LCD and mirror show `NOT LISTENING`.
3. The listening control is disabled and the page says
   `Caption listening is unavailable on this R4.`
4. The dashboard remains available.

The disabled control cannot issue a start request. From a second R4 shell, send
the explicit localhost request instead:

```bash
curl --silent --show-error --include \
  -X PUT \
  -H 'Content-Type: application/json' \
  -d '{"enabled":true}' \
  http://127.0.0.1:8001/api/captions/listening
```

Require HTTP 503 and a sanitized body whose message names only the missing
setting:

```text
HTTP/1.1 503 Service Unavailable
...
{"detail":{"code":"caption_api_key_missing","message":"OPENAI_API_KEY is required to start caption listening on this R4."}}
```

No credential value may appear in the response, browser, or server log.

This proves safe missing-key behavior only. It is not transcription success.

## 9. Verify real OpenAI transcription and mirroring

Stop the candidate, add the real credential to `.env`, and restart the same
candidate command. Then use the `/captions` toggle:

1. Turn listening on. The status moves through `STARTING...` to `LISTENING`.
2. Speak clearly into the USB microphone.
3. Confirm the same partial and finalized words appear on the dashboard and LCD.
4. Turn listening off.
5. Confirm both surfaces clear all spoken text and show exact
   `NOT LISTENING`.
6. Turn listening on, disconnect the browser, and confirm R4 captioning remains
   active until an explicit stop or process shutdown.
7. Reconnect the browser and confirm it resumes from current R4 state without
   browser-side recognition or stored history.
8. Unplug the microphone while listening and confirm a safe error is shown,
   the credential is absent, and the service can return to off.
9. Disconnect Wi-Fi or block OpenAI temporarily and confirm the failure is
   explicit rather than fabricated transcript text.

Do not claim this step complete from automated tests, the LCD static frame, or
a blank-key response. It requires the real microphone, network, OpenAI
connection, dashboard, and LCD.

## 10. Verify captions alongside the real flex stream

Two processes cannot safely own the same serial device. Stop the existing
production dashboard before the candidate's real-serial check. Then start the
candidate without `--demo`:

```bash
.venv/bin/python scripts/run_dashboard.py --env .env --port 8001
```

While captions are actively listening:

1. Open `/` or `/predict` in one browser tab and `/captions` in another.
2. Confirm the header reports `SERIAL / REAL`, not demo.
3. Move each flex sensor and confirm fresh 50 Hz ESP32 packets continue.
4. Speak and confirm the dashboard/LCD caption mirror updates.
5. Stop listening and require `NOT LISTENING`.
6. Confirm flex packets continue after caption stop.

Only this simultaneous check proves the optional microphone/API/LCD work did
not replace or starve the Friday sensor path.

## Rollback

Rollback does not delete the candidate or modify data:

1. Stop the candidate with `Ctrl-C` or the candidate service stop command.
2. Confirm no candidate process still owns the serial port or port `8001`.
3. Return to `/home/team11/asl-glove`.
4. Start the previously deployed command on its original port.
5. Confirm `SERIAL / REAL` and fresh flex packets.

Because the candidate has a separate source directory and virtual environment,
rollback does not require reinstalling packages or checking out files in the
current production deployment.

## Troubleshooting

### The diagnostic exits with code 2

It did not identify the host as an R4. Run hardware checks over SSH on the R4,
not on the development Mac. Do not interpret `SKIP` as a pass.

### `arecord` is missing

Install `alsa-utils`, then rerun `arecord -L` and preflight.

### The microphone name is missing

Reconnect the USB microphone, rerun `arecord -L`, and update `AUDIO_DEVICE`
with the stable `plughw:CARD=...,DEV=0` name. Avoid numeric `hw:1,0` card
indexes because USB enumeration can change.

### RMS is zero or much lower than speech

Speak during the capture, check microphone gain/input selection with ALSA
tools, and confirm another process is not holding the device. Tune
`AUDIO_RMS_THRESHOLD` only after measuring the real room; do not lower it just
to make a test appear green.

### `/dev/spidev0.0` is missing

Rerun `sudo raspi-config nonint do_spi 0`, reboot, and check the node again.
Do not proceed from a mock-rendered image.

### LCD initialization or drawing fails

Power off before rechecking VIN voltage, common ground, SCK GPIO11, MOSI
GPIO10, CS GPIO8, D/C GPIO25, and RST GPIO24. Confirm the candidate environment
was created fresh with `--system-site-packages` and the documented
official-PyPI install command, then repeat the metadata, GPIO import, and
targeted preflight verification. Leave `LCD_BACKLIGHT_PIN` blank when `BL` is
disconnected or pulled high.

### The caption page loads but listening will not start

If `OPENAI_API_KEY` is blank, the disabled UI control and unavailable message
are expected. Use the documented localhost `curl` request to verify the
sanitized HTTP 503. Otherwise, restart the candidate after editing `.env`,
verify Wi-Fi/DNS, and inspect only sanitized application errors. Never paste
the key into the browser console.

### Captions work but the flex dashboard disconnects

Stop the candidate and check which process owns the stable ESP32 serial device.
Never switch silently to demo mode. Restart exactly one real dashboard and
require `SERIAL / REAL` with fresh packet timestamps.
