# A/B/C Training and Prediction Dashboard Design

## Lean scope

Tomorrow's prototype recognizes only three button-triggered static handshapes:

- `A`
- `B`
- `C`

There is no IMU, motion recognition, continuous recognition, neutral training class, word builder, cloud service, account system, or automatic retraining. A low-score result may display `UNCERTAIN`, but that is an output guard rather than a trained class.

The physical path remains:

```text
five flex sensors -> ESP32 -> USB serial -> R4 -> FastAPI/WebSocket -> browser
```

## Capture contract

The ESP32 continues to emit five raw ADC channels at 50 Hz. The R4 owns the user workflow and derives the training capture at 10 Hz; the firmware is not slowed down. Every accepted serial packet is published to a bounded in-process packet feed with its R4 monotonic receive time. Timed captures consume that feed directly rather than repeatedly reading the dashboard's latest-value snapshot.

One capture is:

- 500 ms server-owned countdown.
- Three-second server-owned collection window.
- Exactly 30 unique packets selected at absolute 100 ms deadlines: `+0.1 s` through `+3.0 s` after collection begins.
- Five raw flex readings per packet.
- 150 flex readings total, plus packet metadata.
- One immutable recording with label, collection session, timestamp, calibration ID, and raw rows.

For each deadline, the collector waits for the earliest unique packet received at or after that deadline. This tolerates normal event-loop and serial jitter without accumulating sleep drift. The collector fails rather than saving partial data when the source disconnects, becomes stale, restarts, crosses a packet-counter rollover, or cannot provide all 30 samples before the bounded timeout. Extra 50 Hz packets and repeated dashboard reads are ignored.

For tomorrow, feature normalization uses a documented full ADC-range profile from 0 through 4095 rather than pretending that a physical straight/bent calibration has occurred. Each recording trims five samples from each edge and becomes ten model values: median and standard deviation for each of the five flex channels.

## One service, two interfaces

One FastAPI process owns the serial port, capture controller, dataset, model, and WebSocket state. Two browser pages consume that shared backend:

### `/train`

- Fixed label selector containing A, B, and C.
- Current collection session identifier and a `New session` action.
- `Record gesture` action.
- Visible 500 ms countdown and three-second sample progress.
- Per-label recording counts and recent capture result.
- `Train Random Forest` action, enabled only when every label has enough recordings.
- Held-out recording metrics and current model status.

### `/predict`

- Sensor and model readiness.
- `Start prediction` action.
- Visible three-second hold progress.
- One prediction after exactly the same 30-sample/ten-feature transformation used during training.
- Large A, B, C, or `UNCERTAIN` result with model score.
- `Predict again` action after completion.

The root page links to both modes and retains live transport diagnostics. These are separate interfaces, not separate backend processes, so they cannot compete for the ESP32 serial device.

## Workflow state

The server is authoritative for timing and uses these states:

```text
idle -> countdown -> recording -> saving/training/predicting -> complete
                                                        \-> error
```

Only one operation that can change capture, dataset, or model state may run at once. A single server-owned lock covers training capture, prediction capture, and model training. Commands return an operation identifier; WebSocket updates carry that identifier so a reconnect or late completion cannot be mistaken for a newer action. Closing or refreshing a browser does not stop the server operation. FastAPI lifespan owns all background tasks, surfaces task failures as workflow errors, and cancels and awaits tasks during shutdown.

WebSocket state carries the operation identifier, active mode, label, session, sample count, required count, remaining milliseconds, error, dataset counts, model status, metrics, predicted label, and score.

## Dataset and model

Raw recordings remain immutable and outside Git. `DATA_ROOT` and `MODEL_ROOT` are explicit absolute settings; on the R4 they live outside the deployed source directory so an update cannot fragment or overwrite runtime data. A recording is written to a same-filesystem staging directory, fully validated, and atomically renamed into place. A failed write removes its staging directory and never exposes a partial recording.

The model receives one ten-value feature vector per complete recording; adjacent sensor rows are never split into train and test data. Training and prediction both call the same pure packet-window feature function, with a regression test proving an identical window yields identical values through either path.

Random Forest is the only lean-model implementation. Training requires at least five complete recordings per class. Within each class, recording identifiers are deterministically shuffled with a fixed seed; exactly two recordings per class are held out, at least three per class are used for the small evaluation fit, and the final runtime model is then refit on all valid recordings. The report clearly labels this as a small held-out prototype check and includes accuracy, macro F1, per-class metrics, and a confusion matrix.

Each model is an immutable versioned artifact directory, created through a same-filesystem staging directory and atomic rename. Its manifest includes the allowed labels, ordered feature schema, calibration ID, NumPy and scikit-learn versions, score threshold, metrics, training recording identifiers, and a dataset fingerprint. A SHA-256 digest binds the manifest to the model bytes. A small current-model pointer is also atomically replaced. Only a descendant of the configured model root is eligible for loading, and paths, hashes, labels, schema, calibration, and library compatibility are checked before `joblib.load` is called.

Saving any new valid recording changes the dataset fingerprint and marks the existing model as stale. A stale model remains inspectable but prediction is blocked until the user explicitly retrains it.

## Error handling

- No sensor source: disable timed actions and name the missing serial device.
- Demo source: allow interface testing but preserve the generated-data warning.
- Another capture or training operation active: return HTTP 409 and keep it intact.
- Invalid label: return HTTP 422; only A, B, or C are accepted.
- Incomplete capture or ESP32 reboot: save nothing and show the exact failure.
- Insufficient dataset: keep training disabled and show missing counts by label.
- Missing or incompatible model: prediction is blocked without disturbing live traces.
- Score below threshold: display `UNCERTAIN`; do not force A, B, or C.

## Visual direction

Both pages extend the existing offline lab-instrument aesthetic: off-white workspace, dark ink rules, restrained cobalt for active data, amber for attention, square status markers, editorial typography, no gradients, no CDN, and no badge-heavy styling.

The training page uses an asymmetric capture console beside a dense dataset ledger. The prediction page centers a deliberately oversized output chamber so the confirmed letter can be read across a room. Motion is limited to countdown/progress transitions and respects reduced-motion settings.

## Verification and R4 handoff

Behavior is developed test-first on the Mac. Completion requires the full Python suite, Ruff, package/wheel checks, browser verification at desktop and narrow widths, and a real Uvicorn WebSocket smoke test.

The work has three explicit checkpoints:

1. Backend checkpoint: reliable packet feed, atomic recording, shared features, model artifact, workflow lock, and API pass locally.
2. Browser checkpoint: `/train` and `/predict` complete the tested demo workflow locally.
3. R4 checkpoint: clean install, demo smoke test, then real serial acceptance when the ESP32 is physically detected.

Before model work, a disposable R4 virtual environment verifies that the pinned NumPy, scikit-learn, and joblib versions install on Bookworm/aarch64; this avoids discovering a platform dependency blocker at final handoff. After local verification, tracked code is transferred to the R4, installed into a separate clean virtual environment, and smoke-tested in explicit demo mode. Real A/B/C collection and model acceptance remain blocked until the ESP32 and flex sensors appear as a serial device on the R4.
