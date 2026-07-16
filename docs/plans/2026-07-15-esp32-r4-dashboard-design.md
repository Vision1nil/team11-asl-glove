# ESP32 to R4 Flex-Sensor Dashboard Design

## Purpose

Build the Friday prototype as a complete vertical slice: five flex sensors are sampled by an ESP32, streamed over USB serial to a Raspberry Pi 4 Model B (the **R4**), normalized and classified on the R4, and displayed in a local browser dashboard. The prototype recognizes a small set of distinct static handshapes. It is not continuous ASL translation.

## Decisions already locked

- Compute device: Raspberry Pi 4 Model B (R4).
- Sensor controller: ESP32 using the Arduino framework.
- Friday inputs: five flex sensors only.
- Primary transport: ESP32 USB serial to an R4 USB port.
- Primary output: live dashboard plus terminal logs.
- Model: compare K-nearest neighbors and Random Forest on held-out recording sessions, then select from measured macro F1, false activations, and latency.
- Website: FastAPI, WebSocket, and plain offline HTML/CSS/JavaScript.
- Deferred: IMU, 3D mapping, distance, microphone, speech-to-text, React, cloud hosting, and automatic retraining.

## Current hardware state

The R4 is confirmed as a Raspberry Pi 4 Model B Rev 1.5 with 8 GB RAM, Raspberry Pi OS/Debian Bookworm 12 (`aarch64`), Python 3.11, Git, systemd, and roughly 49 GB free. Key-based SSH access works as `team11@10.103.209.114`, the `team11` user is already in the `dialout` group, and Raspberry Pi Connect remains available as a recovery path. No ESP32 serial device was attached during the audit, so its exact board variant, USB serial device name, ADC pins, flex-sensor resistances, and voltage-divider wiring are still unverified hardware inputs.

The same audit found an EXT4 bad block-bitmap checksum on `/dev/mmcblk0p2`; `fstrim` failed with `Structure needs cleaning`, and systemd is degraded. This is a deployment blocker even though the root filesystem was still mounted read/write. The R4 was shut down cleanly, and the team decided to use a new microSD card, reimage it, and restore Raspberry Pi Connect plus key-based SSH. Until that is complete, development stays local on the Mac and nothing is installed on the R4.

USB-C power to the R4 is not the sensor transport. The ESP32 will connect to one of the R4's USB-A host ports with a data-capable USB cable; that connection supplies the serial stream and may also power the ESP32 during bench testing.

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
          |                    features -> selected classifier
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

The firmware uses five configurable ADC1-capable pins, a 12-bit ADC reading, a 50 Hz sample schedule, and 115200 baud serial output. Pin values must remain unresolved configuration values because “ESP32” describes a board family, not one exact layout. The ignored local `.env` file holds `FLEX_PIN_THUMB`, `FLEX_PIN_INDEX`, `FLEX_PIN_MIDDLE`, `FLEX_PIN_RING`, and `FLEX_PIN_PINKY` as blank placeholders until the board and wiring are inspected. A tracked `.env.example` documents the same contract. Firmware receives the verified values as compile-time definitions; it must not ship with guessed operational defaults.

Each serial line is one compact JSON object:

```json
{"schema_version":1,"boot_id":305419896,"sequence":4382,"timestamp_ms":87640,"flex":[432,618,502,711,355]}
```

The ESP32 generates a 32-bit `boot_id` once at startup and includes it in every packet. `sequence` and `timestamp_ms` are also unsigned 32-bit values. A changed `boot_id` tells the R4 to reset transport baselines and end any active recording; unchanged counters use modulo arithmetic at rollover. The ESP32 otherwise performs stable sampling only. It does not normalize values, assign labels, train a model, or run inference. Keeping those behaviors on the R4 prevents firmware and model behavior from drifting apart.

## Calibration and data collection

Calibration stores straight and bent reference values for each named finger. Normalization uses `(raw - straight) / (bent - straight)`, clamps the result to `[0, 1]`, and rejects a sensor whose straight-to-bent span is too small. This works whether bending raises or lowers the ADC value.

One labeled recording is one model example. A recording contains metadata plus the complete stable sensor window. Raw readings remain immutable. The first feature vector contains the median and standard deviation of each normalized finger channel. Splits occur by collection session, never by individual sensor row.

## Gill003 reference implementation decision

The public [`Gill003/Smart-Sign-Language-Translator-Glove`](https://github.com/Gill003/Smart-Sign-Language-Translator-Glove) repository is useful as a hardware and interaction reference, not as our software base. It demonstrates five flex voltage dividers, an at-rest label, short-window classification, a vote-based score, and a basic cooldown concept. Those ideas are compatible with this project.

Its architecture is not compatible with our target: it performs collection, KNN inference, and web serving on the ESP32, includes MPU-6050 features, embeds a tiny dataset in firmware, uses fixed calibration divisors and blocking delays, and does not show a held-out evaluation. The repository also has no license, so its code must not be copied. Our implementation keeps the ESP32 as a sampler and places the evolving software on the R4.

The reference project's 1 kOhm divider resistor is not automatically correct for our flex sensors. The fixed resistor must be chosen from the measured unbent sensor resistance and the safe ESP32 ADC voltage range. ADC1-capable pins are preferred; board-specific input-only restrictions, attenuation, and optional input filtering must be verified before soldering.

## Model selection and inference semantics

K-nearest neighbors and Random Forest are both baselines, not preselected winners. Each uses the exact same recording-level split and feature schema. The comparison report includes per-class precision/recall/F1, macro F1, confusion matrix, neutral false-activation rate, artifact size, and R4 inference latency. The selected model and decision reason are saved in artifact metadata.

Any confidence-like output is treated as a model score, not a guaranteed calibrated probability. For KNN it is the neighbor vote fraction; for Random Forest it is the tree vote fraction returned by `predict_proba`. The initial `0.80` threshold is configurable and must be validated on held-out sessions. The runtime maintains a rolling window, predicts at a fixed interval, requires repeated agreement, applies a cooldown, and requires neutral before the same class can be confirmed again.

Python, NumPy, scikit-learn, and joblib versions are locked before a Mac-trained artifact is transferred to the R4, and those versions are recorded in the artifact manifest. Joblib is pickle-backed: only project-owned model paths are eligible, and a sidecar SHA-256 plus manifest is checked before `joblib.load`. An unknown or untrusted artifact is rejected without deserializing it.

The document's one-second response target is tight: a 0.5-second filled window plus five predictions spaced 100 ms apart consumes roughly 0.9 seconds before rendering and transport overhead. The implementation records end-to-end latency and keeps confirmation count configurable instead of promising that timing in advance.

## Dashboard design

The dashboard is a compact lab instrument, not a marketing page. A white/off-white workspace uses a dark ink frame, thin dividers, restrained cobalt for active data, and amber only for attention. Status is expressed through text, rules, and small square markers rather than bright red/green fills or pill badges.

The main pane shows five live normalized traces and current raw values. A narrower control rail contains connection state, packet rate, calibration state, collection label/session/count, and model state. The prediction area shows candidate, score, stability progress, confirmed output, cooldown, and neutral-reset state. The layout collapses to a single column on a phone. It uses locally bundled assets only and respects reduced-motion preferences.

Development and default R4 serving bind to `127.0.0.1`. Mac access uses an SSH tunnel by default, which enables remote viewing without exposing an unauthenticated dashboard to the campus network. Binding to `0.0.0.0` is a separate, visible deployment choice allowed only on a trusted or restricted network.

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
- KNN and Random Forest are compared on the same held-out sessions before one is selected.
- Dashboard loads without external network access and shows disconnects honestly.
- A stable pose is confirmed once, does not repeat while held, and can fire again only after neutral reset.

## Checkpoint A: hardware-to-dashboard foundation

The first deliberate stopping point is reached when the private GitHub repository is connected; the environment and pin contract is documented with unresolved pin placeholders; the ESP32 firmware and versioned serial protocol are scaffolded; serial parsing, calibration, recording boundaries, and explicit source selection are tested; the FastAPI/WebSocket dashboard runs locally; and the same build passes a health/dashboard smoke test on the R4.

Checkpoint A does **not** claim that real flex-sensor recognition works. Pin assignments, resistor choice, live calibration ranges, dataset collection, KNN-versus-Random-Forest results, and the Friday accuracy/latency acceptance test require the physical ESP32 and sensor wiring. Those are the next hardware-dependent phase.
