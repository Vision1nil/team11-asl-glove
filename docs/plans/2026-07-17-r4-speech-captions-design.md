# R4 Speech Captions Design

## Purpose

Add an optional speech-captioning path to the existing R4 dashboard without
changing the Friday glove path:

```text
Friday glove path (unchanged)
flex sensors -> ESP32 -> USB serial -> R4 -> FastAPI/WebSocket -> dashboard

Optional caption path
USB microphone -> R4 -> OpenAI Realtime transcription
                         |
                         +-> dashboard caption page
                         |
                         +-> 2.0-inch ST7789 LCD
```

The user starts and stops microphone capture with an explicit dashboard
control. While listening, partial and finalized text is mirrored on the web
dashboard and LCD. Turning listening off immediately stops capture, clears all
in-memory captions, and renders `NOT LISTENING` on the LCD.

This is not part of the Friday flex-only prototype scope. It is an isolated
optional service that can be integrated after the existing dashboard branch
without adding an IMU, runtime TTS, React, cloud hosting, accounts, or automatic
retraining.

## Confirmed product behavior

- Listening is off after every R4 service start.
- The dashboard exposes one rectangular start/stop control with
  `aria-pressed`; it does not infer state locally.
- The browser sends an explicit desired state (`enabled: true` or
  `enabled: false`) rather than an ambiguous "toggle" command.
- The R4 is the source of truth for `starting`, `listening`, `stopping`,
  `not_listening`, and `error`.
- Captions are mirrored from one backend state to the dashboard and LCD.
- Finalized captions remain visible during the active session until newer text
  pushes old text out of the bounded in-memory history.
- Turning listening off clears partial text and finalized history everywhere.
- The LCD then displays `NOT LISTENING`.
- Audio and transcripts are not written to disk.
- The API key is read from `OPENAI_API_KEY` on the R4 and is never sent to
  browser JavaScript or committed to Git.
- Missing hardware, credentials, or internet must produce an honest unavailable
  or error state. No demo microphone or fabricated transcript may silently
  replace the real path.

## Approaches considered

### Browser microphone connected directly to a cloud API

This would avoid R4 audio capture, but it would use the laptop or phone
microphone rather than the USB microphone physically connected to the R4. It
would also complicate credential security and stop captioning when the browser
disconnects.

### Fixed audio files sent to a request-response transcription endpoint

This is easy to implement but does not provide the responsive partial text
needed for live captions. It also encourages saving temporary recordings.

### Chosen: R4 server-side Realtime transcription

The R4 captures its real USB microphone, keeps a server-side WebSocket open to
OpenAI, and broadcasts caption state through the dashboard's existing
WebSocket. This keeps the key off the browser, uses the attached microphone,
continues if the browser reconnects, and mirrors one authoritative transcript
to both outputs.

## OpenAI protocol

The implementation uses the current OpenAI Realtime transcription session with
`gpt-realtime-whisper`:

- WebSocket URL:
  `wss://api.openai.com/v1/realtime?model=gpt-realtime-whisper`
- Authentication: `Authorization: Bearer <OPENAI_API_KEY>` from the R4 process.
- Session type: `transcription`.
- Input format: signed 16-bit, little-endian, mono PCM at 24 kHz.
- Language hint: English (`en`).
- Initial latency setting: `low`, configurable for real-microphone evaluation.
- Audio event: `input_audio_buffer.append` with base64-encoded PCM.
- Utterance boundary event: `input_audio_buffer.commit`.
- Partial event:
  `conversation.item.input_audio_transcription.delta`.
- Final event:
  `conversation.item.input_audio_transcription.completed`.

The selected model does not use server-side voice activity detection in this
session contract. The R4 therefore owns a small, deterministic utterance
segmenter and manually commits complete speech turns.

## Audio capture and utterance boundaries

The real default audio source is ALSA's `arecord`, launched as an asynchronous
subprocess:

```text
arecord --quiet
        --device <configured ALSA device>
        --format S16_LE
        --channels 1
        --rate 24000
        --file-type raw
        --period-size 480
```

The device defaults to `default` but should be set on the R4 to a stable
`plughw:CARD=<USB-card-name>,DEV=0` identifier discovered with `arecord -L`.
The `plughw` layer converts a microphone that natively exposes 48 kHz to the
24 kHz model contract. Numeric card indexes are allowed for diagnosis but are
not recommended because USB enumeration order can change.

The R4 reads 20 ms frames. A pure PCM segmenter:

1. Holds about 200 ms of pre-roll so the first consonant is not clipped.
2. Calculates RMS energy for each chunk.
3. Starts an utterance only after energy crosses the configured threshold for
   a short onset window, rejecting very short false starts.
4. Streams the pre-roll and active chunks to OpenAI.
5. Commits after a configurable run of silence, initially 700 ms.
6. After roughly 4 seconds, commits at the first useful silence dip so partial
   results cannot remain pending indefinitely.
7. Commits at a hard maximum utterance duration, initially 10 seconds, so a
   noisy room cannot grow an unbounded API buffer.
8. Clears a false-start or interrupted provider buffer rather than treating it
   as a completed phrase.
9. Ignores all-silence intervals instead of sending or saving them.

The energy threshold is configuration, not a universal constant. The hardware
smoke test records the USB microphone's quiet-room and speaking levels before
the threshold is accepted.

## Caption state and concurrency

The existing dashboard state gains one additive section:

```json
{
  "captions": {
    "available": false,
    "enabled": false,
    "status": "not_listening",
    "message": "Not listening",
    "partial": "",
    "finalized": [],
    "last_error": null,
    "display_error": null
  }
}
```

A `CaptionController` owns one worker task and protects start/stop transitions
with an async lock. Repeated start or stop requests are idempotent. A second
browser cannot accidentally invert the first browser's action.

Start sequence:

1. Validate that the caption service, API key, real microphone command, and LCD
   configuration are available.
2. Publish `starting`.
3. Open the OpenAI WebSocket and send the transcription session configuration.
4. Wait for `session.updated`; only then open the real microphone.
5. After both resources are ready, publish `listening`.
6. Stream audio and process transcript events until stopped or failed.

Stop sequence:

1. Publish `stopping`.
2. Stop accepting audio and close the microphone subprocess.
3. Send `input_audio_buffer.clear` for any unfinished phrase. Turning listening
   off never commits speech the user explicitly discarded.
4. Cancel sender/receiver tasks and close the OpenAI WebSocket.
5. Discard all partial and finalized text.
6. Publish `not_listening`.
7. Render `NOT LISTENING` on the LCD.

The FastAPI lifespan always calls stop, so process shutdown cannot leave
`arecord` running.

## Dashboard

Captions use a dedicated `/captions` page within the existing local dashboard.
This minimizes merge conflicts with concurrent signal, training, prediction,
and IMU work.

The page follows the established operational design:

- No React.
- No external assets or CDNs.
- No gradients.
- Restrained paper, ink, cobalt, and amber colors.
- Square/rectangular status treatment rather than circular badge styling.
- One large caption reading area mirrored from backend state.
- A visually distinct but restrained partial line.
- Explicit service, microphone, network/API, and LCD status text.
- Keyboard-operable start/stop control with a visible focus state.
- `aria-live` regions for state and transcript changes.
- Responsive single-column behavior on narrow screens.
- Reduced-motion support.

The existing `/ws` stream carries the `captions` section. A reconnecting browser
receives the current snapshot immediately. The browser does not keep a second
caption history or perform speech recognition.

## LCD

The connected display is Adafruit product 4311: a 2.0-inch, 320x240 ST7789 IPS
TFT using 4-wire SPI. It is a pixel display controlled by user-space Python,
not an HDMI monitor or Linux console.

The R4 adapter uses:

- Adafruit Blinka for Raspberry Pi pin/SPI access.
- Adafruit CircuitPython RGB Display's ST7789 driver.
- Pillow for pixel-accurate text measurement, wrapping, and frame rendering.
- A latest-value worker with a queue of one, so slow SPI writes coalesce
  transcript deltas instead of blocking FastAPI or building a stale backlog.

Pins remain configuration because the photo does not prove each obscured wire:

- chip select, default `CE0`;
- data/command, default `D25`;
- reset, default `D24`;
- backlight, unmanaged by default because this board pulls it high;
- rotation, default `90` for a 320x240 landscape canvas;
- SPI baud rate, default 24 MHz but configurable.

The renderer creates a complete 320x240 RGB off-screen frame and sends it only
when caption state changes. It wraps by measured pixel width, not character
count, retains the newest complete lines that fit, and caps partial-caption
redraws at about 4 Hz. All GPIO/display imports are lazy, so a Mac development
environment and an R4 with LCD support disabled do not import hardware modules.
The LCD shows:

- `NOT LISTENING` when disabled;
- `STARTING...` while microphone/API startup is in progress;
- a small `LISTENING` header, recent finalized lines, and the current partial
  line while active;
- a short actionable error if startup fails, followed by `NOT LISTENING`.

LCD failure never stops transcription. The dashboard continues to mirror text
and exposes `display_error`.

## Errors and recovery

- Missing `OPENAI_API_KEY`: start is rejected; state remains off and names the
  missing setting.
- Missing `arecord`: start is rejected with the required package named.
- USB microphone absent or busy: the `arecord` exit/stderr message is surfaced,
  audio is not simulated, and state returns to off.
- OpenAI authentication, quota, rate-limit, or network failure: close both
  resources, discard unsent/buffered audio rather than replaying stale speech,
  expose a concise error, then return to off.
- Invalid or unknown API event: ignore safe unknown event types; surface
  explicit API `error` and transcription `failed` events.
- Empty transcript: do not add a blank finalized entry.
- Duplicate completion: deduplicate by OpenAI `item_id`.
- Out-of-order completion: associate partial and final text by `item_id`; never
  concatenate unrelated turns.
- LCD import, SPI, or pin failure: record `display_error`; keep dashboard
  captions running.
- Browser disconnect: captioning continues until an explicit stop or service
  shutdown.
- R4 service shutdown: stop microphone and API connection, then attempt to
  render `NOT LISTENING`.

## Testing

All behavior changes follow test-driven development.

Hardware-independent automated tests cover:

- settings validation without printing secrets;
- default off/cleared caption state;
- idempotent and serialized start/stop transitions;
- silence, pre-roll, onset, false-start clear, silence/soft/hard commits, and
  maximum-duration segmentation;
- exact OpenAI session, append, clear, and commit event shapes;
- waiting for `session.updated` before microphone startup;
- delta/completion assembly and `item_id` deduplication;
- API error events and cancellation cleanup;
- `arecord` command construction and process termination;
- LCD line wrapping and 320x240 frame output;
- LCD deduplication, latest-frame coalescing, import fencing, and failure
  isolation;
- REST desired-state endpoint and WebSocket broadcasts;
- dashboard markup, accessibility, offline assets, and server-driven control;
- application lifespan cleanup.

Manual R4 verification covers:

1. SPI enabled and a static LCD frame rendered.
2. `arecord -L` identifies the USB mic and confirms its stable `plughw` name.
3. A raw microphone level check establishes the RMS threshold.
4. A real API key and Wi-Fi connection establish the OpenAI session.
5. Spoken phrases appear on both dashboard and LCD.
6. Turning off clears both outputs and shows `NOT LISTENING`.
7. Unplugging the microphone produces an honest error with no fake fallback.
8. The flex-sensor dashboard remains live while captions are running.

The automated suite does not claim live OpenAI, USB microphone, or SPI success
without those real hardware checks.
