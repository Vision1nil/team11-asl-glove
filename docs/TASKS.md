# Team 11 ASL Glove Task Board

This board is ordered by dependency. A checked software task still requires the listed hardware proof before the overall phase is complete.

## Phase 0: lock the plan and repository

- [x] Confirm Raspberry Pi 4 Model B as the R4 and verify SSH access.
- [x] Confirm ESP32 as the flex-sensor controller.
- [x] Audit the Gill003 reference repository and record reuse/no-reuse decisions.
- [x] Lock the real Friday path: flex sensors -> ESP32 -> USB serial -> R4 -> FastAPI/WebSocket -> dashboard.
- [x] Define Checkpoints A, B, and C.
- [ ] Image a new R4 microSD card, restore Raspberry Pi Connect and key-based SSH, then verify that systemd and current-boot kernel filesystem checks are clean.
- [ ] Update the Google master plan (currently blocked because the connected Google account has view-only permission).
- [ ] Create private GitHub repository `team11-asl-glove`, add `origin`, and push `main`.
- [ ] Push `feature/esp32-dashboard` and open a draft pull request after Checkpoint A.

## Phase 1: repository and configuration

- [x] Add Python packaging, developer tooling, README, and reproducible install commands.
- [x] Add tracked `.env.example` and ignored `.env` with blank five-finger ADC pin placeholders.
- [x] Reject partial, duplicate, or invalid real pin configuration.
- [x] Make `serial` the default source and require an explicit setting for demo mode.
- [ ] Create immutable raw-data, calibration, model, report, and test-fixture boundaries.

## Phase 2: ESP32 and wire contract

- [x] Define versioned newline-delimited JSON packets and actionable validation errors.
- [x] Add representative firmware packet fixtures to Python contract tests.
- [x] Define `boot_id`, unsigned 32-bit counter bounds, rollover semantics, and recording restart boundaries.
- [x] Scaffold non-blocking 50 Hz ESP32 firmware with configurable ADC1 pins and 115200 baud output.
- [ ] Identify the exact board, install its Espressif Arduino core, and compile for the exact ESP32 FQBN.
- [ ] Flash and prove all five ADC channels change independently after wiring.

## Phase 3: R4 data foundation

- [x] Implement real serial ingestion, reconnect/backoff, malformed-line counts, sequence gaps, rollover/restart handling, and host-clock stale detection.
- [x] Implement direction-safe calibration with minimum-span validation and stable profile IDs.
- [x] Store complete immutable recordings with session, label, calibration, timestamps, and raw rows.
- [x] Extract named recording-level features and reject too-short/transition-heavy windows.
- [ ] Add thin inspect, calibrate, and collect commands.

## Phase 4: local service and dashboard

- [x] Implement the in-process state hub, health/status API, and WebSocket stream.
- [x] Build the offline dashboard with five live traces, connection truth, calibration/collection state, and prediction state.
- [x] Verify desktop and narrow layouts, keyboard focus, reduced motion, reconnects, and zero CDN requests.
- [x] Keep demo mode visibly labeled and impossible to confuse with a connected ESP32.

## Checkpoint A: hardware-to-dashboard foundation

- [x] Full Python test suite, Ruff checks, and dashboard contract tests pass locally.
- [ ] App installs in a clean R4 virtual environment.
- [ ] R4 health endpoint and dashboard load from the Mac through an SSH tunnel.
- [ ] Use a loopback bind plus SSH tunnel by default; expose a LAN bind only as an explicit trusted-network choice.
- [ ] With hardware attached: firmware compiles/flashes and real serial packets reach the R4 dashboard.
- [ ] Without hardware attached: the missing device is reported honestly and the remaining hardware proof is listed.

## Phase 5: measured recognition baseline

- [ ] Verify exact ESP32 pins, flex-sensor unbent resistances, divider resistors, attenuation, and safe voltage range.
- [ ] Collect multiple recording sessions for four to five distinct static classes plus neutral.
- [ ] Split by complete recording session only.
- [ ] Compare KNN and Random Forest on identical held-out sessions.
- [ ] Report per-class metrics, macro F1, confusion matrix, neutral false activations, size, and R4 latency.
- [ ] Save the selected model with schema, features, labels, calibration contract, and decision metadata.
- [ ] Lock Python/NumPy/scikit-learn/joblib versions for Mac-to-R4 artifact compatibility.
- [ ] Verify an owned-path manifest and SHA-256 before any joblib deserialization.
- [ ] Implement score threshold, consecutive agreement, cooldown, neutral reset, and single-fire behavior.

## Checkpoint B: recognition baseline

- [ ] Held-out results justify the selected model and threshold.
- [ ] A held pose fires once, cannot repeat until neutral, and can fire again after re-arming.
- [ ] Unknown/ambiguous poses are rejected instead of forced into a known class.

## Checkpoint C: Friday acceptance

- [ ] Run the complete real hardware path on the R4.
- [ ] Measure end-to-end latency, disconnect behavior, false activations, and class quality.
- [ ] Record passed targets, misses, evidence, and the next hardware/software action.
- [ ] Defer two-way microphone, speech-to-text, speaker/TTS, and wearable display work until after this checkpoint.
