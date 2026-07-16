# ESP32 to R4 Flex-Sensor Dashboard Design

## Purpose

Build the Friday prototype as a complete vertical slice: five flex sensors are sampled by an ESP32, streamed over USB serial to a Raspberry Pi 4 Model B (the **R4**), normalized and classified on the R4, and displayed in a local browser dashboard. The prototype recognizes a small set of distinct static handshapes. It is not continuous ASL translation.

## Decisions already locked

- Compute device: Raspberry Pi 4 Model B (R4).
- Sensor controller: ESP32 using the Arduino framework.
- Friday inputs: five flex sensors only.
- Primary transport: ESP32 USB serial to an R4 USB port.
- Primary output: live dashboard plus terminal logs.
- Model: recording-level summary features with a Random Forest baseline.
- Website: FastAPI, WebSocket, and plain offline HTML/CSS/JavaScript.
- Deferred: IMU, 3D mapping, distance, microphone, speech-to-text, React, cloud hosting, and automatic retraining.

## Current hardware state

The R4's USB-C cable currently supplies power but does not expose a macOS USB gadget network interface. A host named `raspberrypi.local` is reachable over the campus network, but the existing Mac SSH key is not authorized and its current host key differs from the saved entry. The ESP32 is not currently enumerated on the Mac. Local scaffolding and automated tests can proceed; flashing and R4 deployment require the hardware to be attached and authenticated.

## Approaches considered

### Full application shell

Create the long-term React dashboard, database, audio services, device framework, and ML system immediately. This offers more final-product structure but adds multiple build systems and too many unproven layers before Friday.

### Unstructured scripts only

Create independent scripts for reading, calibration, collection, training, and inference. This is fast initially, but packet parsing, normalization, and feature logic would be duplicated between scripts and the website.

### Chosen: small shared core plus thin commands

Put hardware-independent behavior in a small Python package and expose it through thin scripts and a FastAPI dashboard. The real serial source is the default runtime. Deterministic replay/demo data is allowed only as an explicit development and test mode. This keeps the Friday build small without making it disposable.

## Runtime architecture

```text
five flex voltage dividers
          |
          v
ESP32 ADC1 pins, 50 Hz
          |
          | newline-delimited JSON over USB serial
          v
R4 serial reader -> packet validation -> active calibration
          |                                  |
          |                                  v
          |                         normalized rolling window
          |                                  |
          |                                  v
          |                         features -> Random Forest
          |                                  |
          |                                  v
          |                     confirmation + neutral reset
          v                                  |
FastAPI sensor hub <--------------------------+
          |
          | WebSocket
          v
local browser dashboard
```

## ESP32 firmware contract

The firmware uses five configurable ADC1-capable pins, a 12-bit ADC reading, a 50 Hz sample schedule, and 115200 baud serial output. Pin values must remain configuration constants because “ESP32” describes a board family, not one exact layout.

Each serial line is one compact JSON object:

```json
{"schema_version":1,"sequence":4382,"timestamp_ms":87640,"flex":[432,618,502,711,355]}
```

The ESP32 performs stable sampling only. It does not normalize values, assign labels, train a model, or run inference. Keeping those behaviors on the R4 prevents firmware and model behavior from drifting apart.

## Calibration and data collection

Calibration stores straight and bent reference values for each named finger. Normalization uses `(raw - straight) / (bent - straight)`, clamps the result to `[0, 1]`, and rejects a sensor whose straight-to-bent span is too small. This works whether bending raises or lowers the ADC value.

One labeled recording is one model example. A recording contains metadata plus the complete stable sensor window. Raw readings remain immutable. The first feature vector contains the median and standard deviation of each normalized finger channel. Splits occur by collection session, never by individual sensor row.

## Inference semantics

Random Forest `predict_proba` is treated as a model score, not a guaranteed calibrated probability. The initial `0.80` threshold is configurable and must be validated on held-out sessions. The runtime maintains a rolling window, predicts at a fixed interval, requires repeated agreement, applies a cooldown, and requires neutral before the same class can be confirmed again.

The document's one-second response target is tight: a 0.5-second filled window plus five predictions spaced 100 ms apart consumes roughly 0.9 seconds before rendering and transport overhead. The implementation records end-to-end latency and keeps confirmation count configurable instead of promising that timing in advance.

## Dashboard design

The dashboard is a compact lab instrument, not a marketing page. A white/off-white workspace uses a dark ink frame, thin dividers, restrained cobalt for active data, and amber only for attention. Status is expressed through text, rules, and small square markers rather than bright red/green fills or pill badges.

The main pane shows five live normalized traces and current raw values. A narrower control rail contains connection state, packet rate, calibration state, collection label/session/count, and model state. The prediction area shows candidate, score, stability progress, confirmed output, cooldown, and neutral-reset state. The layout collapses to a single column on a phone. It uses locally bundled assets only and respects reduced-motion preferences.

## Errors and recovery

- Malformed packet: count and report it; do not crash the stream.
- Sequence gap: expose packet-loss count.
- Frozen stream: mark the ESP32 disconnected after a timeout; never keep presenting stale readings as live.
- Missing calibration: show raw data but block normalized collection and inference.
- Bad calibration span: name the exact finger and require recalibration.
- Missing model: keep the sensor dashboard usable and show inference as unavailable.
- Unknown model schema: reject the artifact instead of guessing.
- Serial reconnect: retry with bounded backoff and expose the current port/error.

## Verification targets

- Firmware packet examples pass the same parser used by the R4.
- Each finger value updates and packet rate remains close to 50 Hz.
- Normalization covers increasing and decreasing sensor directions.
- Data is saved as complete recordings with label, session, calibration ID, and raw rows.
- Training holds out complete sessions and reports per-class metrics and a confusion matrix.
- Dashboard loads without external network access and shows disconnects honestly.
- A stable pose is confirmed once, does not repeat while held, and can fire again only after neutral reset.
