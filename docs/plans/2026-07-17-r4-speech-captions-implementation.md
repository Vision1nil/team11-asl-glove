# R4 Speech Captions Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add dashboard-controlled OpenAI live transcription that captures the R4's real USB microphone and mirrors ephemeral captions to the dashboard and 320x240 ST7789 LCD.

**Architecture:** A `CaptionController` owns an ALSA `arecord` subprocess and one server-side OpenAI Realtime WebSocket session. Pure audio segmentation and transcript assembly components feed one additive dashboard state section; a Pillow renderer mirrors that state to an optional ST7789 hardware adapter without coupling LCD failures to transcription.

**Tech Stack:** Python 3.11, FastAPI, asyncio subprocesses, websockets 15, OpenAI Realtime transcription, Pillow, Adafruit Blinka, Adafruit CircuitPython RGB Display, plain HTML/CSS/JavaScript, pytest, Ruff.

---

### Task 1: Caption configuration and dependency boundaries

**Files:**
- Modify: `pyproject.toml`
- Modify: `constraints.txt`
- Modify: `.env.example`
- Modify: `src/asl_glove/settings.py`
- Modify: `tests/test_settings.py`

**Step 1: Write failing settings tests**

Add tests that specify:

- captions are disabled and listening is off by default;
- `OPENAI_API_KEY` is optional at process startup but required by a method used
  when listening starts;
- no error contains the key value;
- `CAPTION_MODEL` defaults to `gpt-realtime-whisper`;
- delay accepts only `minimal`, `low`, `medium`, `high`, or `xhigh`;
- audio sample rate is fixed at 24000;
- the audio frame defaults to 20 ms and positive
  chunk/silence/soft-commit/maximum-duration values are validated;
- RMS threshold is non-negative;
- LCD enablement, pin names, rotation, and baud rate are parsed.

**Step 2: Run the tests to verify RED**

Run:

```bash
.venv/bin/python -m pytest tests/test_settings.py -v
```

Expected: failures because caption settings and validation methods do not exist.

**Step 3: Implement minimal settings**

Extend immutable `Settings` with:

- `caption_service_enabled`;
- `openai_api_key`;
- `caption_model`;
- `caption_delay`;
- `audio_device`;
- fixed `audio_sample_rate=24000`;
- `audio_chunk_ms`;
- `audio_rms_threshold`;
- `audio_silence_ms`;
- `audio_soft_commit_ms`;
- `audio_max_utterance_ms`;
- `lcd_enabled`;
- `lcd_cs_pin`, `lcd_dc_pin`, `lcd_reset_pin`;
- `lcd_backlight_pin`;
- `lcd_rotation`;
- `lcd_baudrate`.

Add `require_caption_api_key()` that returns the key or raises a sanitized
`SettingsError`.

Add `Pillow>=11,<13` as a normal dependency. Pin websockets 15 for the
`additional_headers` API. Add an `r4` optional dependency group containing
`adafruit-circuitpython-rgb-display>=3.14,<4`; it brings in Blinka and
BusDevice. Document empty `OPENAI_API_KEY` and hardware settings in
`.env.example`.

**Step 4: Verify GREEN**

Run the focused settings tests and the full suite.

**Step 5: Commit**

```bash
git add pyproject.toml constraints.txt .env.example src/asl_glove/settings.py tests/test_settings.py
git commit -m "build: define R4 caption configuration"
```

### Task 2: Pure caption state and dashboard hub integration

**Files:**
- Create: `src/asl_glove/captions.py`
- Create: `tests/test_captions.py`
- Modify: `src/asl_glove/hub.py`
- Modify: `tests/test_hub.py`

**Step 1: Write failing state tests**

Specify:

- default state is unavailable, disabled, cleared, and `not_listening`;
- enabling starts a fresh session with no prior text;
- partial text is associated with an item identifier;
- a completed item replaces its partial and is appended once;
- duplicate completion events do not duplicate text;
- finalized history is bounded;
- disabling clears all text and returns the exact LCD view model
  `NOT LISTENING`;
- the hub permits only the additive `captions` operational section and sensor
  updates preserve it.

**Step 2: Verify RED**

Run:

```bash
.venv/bin/python -m pytest tests/test_captions.py tests/test_hub.py -v
```

Expected: import failures and missing `captions` state.

**Step 3: Implement minimal state**

Create immutable caption snapshot/status types and a small transcript assembler
keyed by OpenAI `item_id`. Expose JSON-safe dashboard and LCD view models. Add
the default `captions` section and allow it through `SensorHub.patch_sections`.

**Step 4: Verify GREEN**

Run focused and full tests.

**Step 5: Commit**

```bash
git add src/asl_glove/captions.py src/asl_glove/hub.py tests/test_captions.py tests/test_hub.py
git commit -m "feat: add shared caption state"
```

### Task 3: PCM energy and deterministic utterance segmentation

**Files:**
- Create: `src/asl_glove/audio.py`
- Create: `tests/test_audio.py`

**Step 1: Write failing pure-domain tests**

Use generated little-endian PCM fixtures to cover:

- RMS of silence and a known constant waveform;
- silence does not produce outbound audio;
- 200 ms of pre-roll is emitted when sustained speech begins;
- a very short onset is cleared as a false start rather than committed;
- active speech chunks are appended in order;
- configured silence emits exactly one commit;
- the first silence dip after the soft limit emits a commit;
- the hard maximum utterance duration forces a commit;
- a new utterance can start after a commit;
- malformed odd-length PCM is rejected;
- shutdown does not commit an all-silence buffer;
- stopping clears, rather than commits, an unfinished utterance.

**Step 2: Verify RED**

Run:

```bash
.venv/bin/python -m pytest tests/test_audio.py -v
```

Expected: missing audio module.

**Step 3: Implement minimal pure logic**

Implement `pcm16_rms`, `AudioAppend`, `AudioCommit`, `AudioClear`, and
`PcmUtteranceSegmenter.feed()`. Use 20 ms frames and keep time in
chunk/sample counts so tests do not sleep.

**Step 4: Verify GREEN**

Run focused and full tests.

**Step 5: Commit**

```bash
git add src/asl_glove/audio.py tests/test_audio.py
git commit -m "feat: segment USB microphone speech"
```

### Task 4: Real ALSA microphone source

**Files:**
- Modify: `src/asl_glove/audio.py`
- Modify: `tests/test_audio.py`

**Step 1: Write failing process-lifecycle tests**

With an injected async process factory, verify:

- the exact `arecord` command uses the configured device, S16_LE, one channel,
  24 kHz, raw output, and a 480-frame period;
- stderr and a non-zero early exit become an actionable microphone error;
- chunks come only from stdout;
- normal close terminates and waits for the process;
- timeout escalates from terminate to kill;
- cancellation still closes the child process;
- there is no demo/fallback microphone source.

**Step 2: Verify RED**

Run:

```bash
.venv/bin/python -m pytest tests/test_audio.py -v
```

Expected: missing `ArecordMicrophone` behavior.

**Step 3: Implement minimal async source**

Use `asyncio.create_subprocess_exec` with pipes. Implement an async context
manager and chunk iterator. Sanitize process errors and never include
credentials.

**Step 4: Verify GREEN**

Run focused and full tests.

**Step 5: Commit**

```bash
git add src/asl_glove/audio.py tests/test_audio.py
git commit -m "feat: capture the real R4 USB microphone"
```

### Task 5: OpenAI Realtime transcription transport

**Files:**
- Create: `src/asl_glove/openai_transcription.py`
- Create: `tests/test_openai_transcription.py`

**Step 1: Write failing protocol tests**

Use an injected fake WebSocket connector to specify:

- the URL contains `model=gpt-realtime-whisper`;
- authorization is sent in `additional_headers`;
- the key never appears in exceptions or public state;
- `session.update` has `type: transcription`, 24 kHz PCM, language `en`, and
  configured delay, and `turn_detection: null`;
- the transport waits for `session.updated` before allowing microphone capture;
- PCM bytes are base64 encoded in `input_audio_buffer.append`;
- utterance boundaries send `input_audio_buffer.commit`;
- false starts and explicit stop send `input_audio_buffer.clear`;
- delta and completion events call the state sink with `item_id`;
- empty completions are ignored;
- explicit API `error` and transcription `failed` events raise a sanitized
  provider error;
- `input_audio_buffer.committed` is accepted as a lifecycle acknowledgement;
- safe unknown events are ignored;
- cancellation closes microphone and WebSocket tasks;
- connection failure is reported without retrying forever.

**Step 2: Verify RED**

Run:

```bash
.venv/bin/python -m pytest tests/test_openai_transcription.py -v
```

Expected: missing transport module.

**Step 3: Implement minimal transport**

Build one server-side session using `websockets.connect`. Run sender and
receiver tasks under structured cancellation. Wait for `session.updated`
before declaring the transport ready or opening the microphone. Keep all
protocol JSON in small pure helper functions.

**Step 4: Verify GREEN**

Run focused and full tests.

**Step 5: Commit**

```bash
git add src/asl_glove/openai_transcription.py tests/test_openai_transcription.py
git commit -m "feat: stream audio to OpenAI transcription"
```

### Task 6: LCD frame renderer and isolated ST7789 adapter

**Files:**
- Create: `src/asl_glove/lcd.py`
- Create: `tests/test_lcd.py`

**Step 1: Write failing renderer tests**

Cover:

- every frame is RGB and exactly 320x240;
- disabled state contains the `NOT LISTENING` layout;
- starting and listening states produce distinct headers;
- finalized text wraps by measured width;
- only the newest fitting lines remain visible;
- partial text uses the reserved partial region;
- long unbroken text cannot overflow the frame;
- injected hardware receives one image per changed semantic state;
- duplicate state does not redraw;
- rapid partial updates coalesce through a queue of one and redraw at no more
  than about 4 Hz;
- disabled startup does not import any GPIO/display package;
- hardware/import failure is returned as `display_error` rather than raised
  into transcription.

**Step 2: Verify RED**

Run:

```bash
.venv/bin/python -m pytest tests/test_lcd.py -v
```

Expected: missing LCD module.

**Step 3: Implement minimal rendering and adapter**

Use Pillow for an off-screen frame and pixel-measured wrapping. Load DejaVu Sans
from the configured/system path with a safe bundled/default fallback. Import
`board`, `digitalio`, and `adafruit_rgb_display.st7789` only inside the real
hardware factory. Resolve configured pin names against `board`; validate
rotation against `0`, `90`, `180`, and `270`. Put blocking SPI writes behind a
latest-value worker with a queue of one.

**Step 4: Verify GREEN**

Run focused and full tests.

**Step 5: Commit**

```bash
git add src/asl_glove/lcd.py tests/test_lcd.py
git commit -m "feat: render captions on the ST7789 LCD"
```

### Task 7: Idempotent caption controller and FastAPI lifecycle

**Files:**
- Modify: `src/asl_glove/captions.py`
- Modify: `tests/test_captions.py`
- Modify: `src/asl_glove/web.py`
- Modify: `tests/test_web.py`

**Step 1: Write failing controller/API tests**

Specify:

- start publishes `starting`, awaits worker readiness, then publishes
  `listening`;
- two start calls produce one worker;
- stop publishes `stopping`, cancels/awaits the worker, clears all text, and
  publishes `not_listening`;
- stop closes the microphone first and clears an unfinished provider buffer;
- two stop calls are safe;
- start and stop requests are serialized;
- worker failure publishes a sanitized error and returns to off;
- LCD failure updates `display_error` while dashboard transcription continues;
- `PUT /api/captions/listening` accepts only strict `{"enabled": boolean}`;
- unavailable captions return HTTP 503 with a structured safe error;
- WebSocket clients receive caption updates;
- app shutdown stops the controller.

**Step 2: Verify RED**

Run:

```bash
.venv/bin/python -m pytest tests/test_captions.py tests/test_web.py -v
```

Expected: missing controller and endpoint behavior.

**Step 3: Implement minimal controller and route**

Add the injected controller to `create_app`, store it in `app.state`, integrate
shutdown into the existing nested cleanup, and add the strict desired-state
request model and route.

**Step 4: Verify GREEN**

Run focused and full tests.

**Step 5: Commit**

```bash
git add src/asl_glove/captions.py src/asl_glove/web.py tests/test_captions.py tests/test_web.py
git commit -m "feat: control caption listening from FastAPI"
```

### Task 8: Compose real R4 services

**Files:**
- Modify: `src/asl_glove/launcher.py`
- Modify: `tests/test_launcher.py`
- Modify: `src/asl_glove/settings.py`
- Modify: `tests/test_settings.py`

**Step 1: Write failing composition tests**

Verify:

- disabled caption service does not construct mic, API, or LCD hardware;
- enabled service with no key starts the dashboard but marks captions
  unavailable;
- enabled and configured service wires real `ArecordMicrophone`,
  `gpt-realtime-whisper`, `CaptionController`, and optional ST7789 output;
- `--demo` affects only the sensor source and never creates demo audio;
- no configuration repr or error exposes the API key.

**Step 2: Verify RED**

Run:

```bash
.venv/bin/python -m pytest tests/test_launcher.py tests/test_settings.py -v
```

Expected: launcher does not compose captions.

**Step 3: Implement minimal composition**

Create small factories so tests can inject collaborators. Pass the caption
controller to `create_app`. Initialize the LCD to `NOT LISTENING` without
opening the microphone.

**Step 4: Verify GREEN**

Run focused and full tests.

**Step 5: Commit**

```bash
git add src/asl_glove/launcher.py src/asl_glove/settings.py tests/test_launcher.py tests/test_settings.py
git commit -m "feat: wire R4 caption services"
```

### Task 9: Offline dashboard caption page

**Files:**
- Create: `src/asl_glove/static/captions.html`
- Create: `src/asl_glove/static/captions.js`
- Modify: `src/asl_glove/static/styles.css`
- Modify: `src/asl_glove/static/index.html`
- Modify: `src/asl_glove/static/train.html`
- Modify: `src/asl_glove/static/predict.html`
- Modify: `src/asl_glove/web.py`
- Modify: `tests/test_static_dashboard.py`
- Modify: `tests/test_web.py`

**Step 1: Write failing static and route tests**

Require:

- `/captions` serves the packaged page;
- navigation links to captions from all dashboard pages;
- one `aria-pressed` start/stop button;
- status and transcript `aria-live` regions;
- finalized and partial transcript regions;
- API/LCD error regions;
- JavaScript sends exact desired state to
  `PUT /api/captions/listening`;
- JavaScript renders only server WebSocket state;
- control is disabled during `starting` and `stopping`;
- off state clears the DOM and reads `NOT LISTENING`;
- no external URL, CDN, gradient, React, polling interval, or browser audio API;
- responsive, focus-visible, and reduced-motion rules remain present.

**Step 2: Verify RED**

Run:

```bash
.venv/bin/python -m pytest tests/test_static_dashboard.py tests/test_web.py -v
```

Expected: missing page, route, controls, and script.

**Step 3: Implement minimal UI**

Add the dedicated operational caption page using existing visual tokens. Reuse
the existing `/ws` state stream and a small local request helper. Keep the
browser free of credentials and audio capture.

**Step 4: Verify GREEN**

Run focused and full tests.

**Step 5: Commit**

```bash
git add src/asl_glove/static src/asl_glove/web.py tests/test_static_dashboard.py tests/test_web.py
git commit -m "feat: add mirrored caption dashboard"
```

### Task 10: R4 deployment and end-to-end verification

**Files:**
- Modify: `README.md`
- Create: `docs/r4-speech-captions.md`
- Create: `scripts/check_caption_hardware.py`
- Create: `tests/test_caption_hardware_script.py`

**Step 1: Write failing command-contract tests**

Verify the diagnostic script:

- has `--help`;
- lists/checks the configured ALSA device without recording audio to disk;
- can render a static LCD test frame;
- never prints the API key;
- clearly labels checks skipped off the R4;
- does not provide simulated success.

**Step 2: Verify RED**

Run:

```bash
.venv/bin/python -m pytest tests/test_caption_hardware_script.py -v
```

Expected: missing script behavior.

**Step 3: Implement diagnostics and documentation**

Document:

- `sudo raspi-config` SPI enablement;
- `sudo apt install alsa-utils fonts-dejavu libgpiod-dev python3-libgpiod`;
- `pip install -e '.[r4]'`;
- `arecord -L` and stable `AUDIO_DEVICE`;
- the confirmed ST7789 wiring/configuration;
- setting `OPENAI_API_KEY` in the untracked R4 `.env`;
- starting the dashboard;
- exact microphone, API, mirrored dashboard, LCD, stop/clear, disconnect, and
  concurrent flex-stream checks.

**Step 4: Run automated verification**

Run:

```bash
.venv/bin/python -m pytest -v
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

Expected: zero failures and zero lint/format errors. A known dependency warning
must be reported separately rather than hidden.

**Step 5: Run local application smoke checks**

Start with caption service disabled and confirm existing sensor demo behavior is
unchanged. Start with captions enabled but a blank key and confirm the
dashboard remains available while start returns a safe configuration error.

**Step 6: Run real R4 checks when access, key, mic, and LCD are available**

Do not claim these from automated fakes. Verify real `arecord`, SPI rendering,
OpenAI connection, spoken caption mirroring, stop/clear behavior, mic unplug,
and simultaneous real ESP32 serial input.

**Step 7: Commit**

```bash
git add README.md docs/r4-speech-captions.md scripts/check_caption_hardware.py tests/test_caption_hardware_script.py
git commit -m "docs: add repeatable R4 caption deployment"
```
