# Team 11 ASL Glove Task Board

This board is ordered by dependency. A checked software task still requires the listed hardware proof before the overall phase is complete.

## Phase 0: lock the plan and repository

- [x] Confirm Raspberry Pi 4 Model B as the R4 and verify SSH access.
- [x] Confirm ESP32 as the flex-sensor controller.
- [x] Audit the Gill003 reference repository and record reuse/no-reuse decisions.
- [x] Lock the real Friday path: flex sensors -> ESP32 -> USB serial -> R4 -> FastAPI/WebSocket -> dashboard.
- [x] Define Checkpoints A, B, and C.
- [x] Image a new R4 microSD card and restore Raspberry Pi Connect and key-based SSH.
- [x] Verify system services, Raspberry Pi Connect services, and current-boot filesystem/storage checks are clean.
- [ ] Update the Google master plan (currently blocked because the connected Google account has view-only permission).
- [x] Create private GitHub repository `team11-asl-glove`, add `origin`, and push `main`.
- [x] Push `feature/esp32-dashboard` and open draft pull request #1 after Checkpoint A.

## Phase 1: repository and configuration

- [x] Add Python packaging, developer tooling, README, and reproducible install commands.
- [x] Add tracked `.env.example` and ignored `.env` with blank five-finger ADC pin placeholders.
- [x] Reject partial, duplicate, or invalid real pin configuration.
- [x] Make `serial` the default source and require an explicit setting for demo mode.
- [x] Create immutable raw-data, calibration, model, report, and test-fixture boundaries.

## Phase 2: ESP32 and wire contract

- [x] Define versioned newline-delimited JSON packets and actionable validation errors.
- [x] Add representative firmware packet fixtures to Python contract tests.
- [x] Define `boot_id`, unsigned 32-bit counter bounds, rollover semantics, and recording restart boundaries.
- [x] Scaffold non-blocking 50 Hz ESP32 firmware with configurable ADC1 pins and 115200 baud output.
- [x] Identify the Adafruit Feather ESP32-S3 2MB PSRAM, install Espressif core 3.3.10 on the R4, and compile for its exact FQBN.
- [x] Flash a tested read-only pin probe and verify valid JSON arrives over USB serial.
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
- [x] App installs in a clean R4 virtual environment and all 294 deployed tests pass.
- [x] R4 loopback health endpoint and all three dashboard pages pass an explicit-demo smoke test.
- [x] R4 health endpoint and dashboard load from the Mac through an SSH tunnel.
- [x] Use a loopback bind plus SSH tunnel by default; expose a LAN bind only as an explicit trusted-network choice.
- [x] With hardware attached: firmware compiles/flashes and real serial packets reach the R4 dashboard.
- [ ] Without hardware attached: the missing device is reported honestly and the remaining hardware proof is listed.

## Phase 5: A/B/C lean recognition

- [x] Lock the lean classes to static A, B, and C with no IMU or neutral training class.
- [x] Implement a 500 ms countdown and exact 30-sample, three-second capture at 10 Hz.
- [x] Store immutable recording-level examples and split evaluation by whole recordings.
- [x] Train one deterministic Random Forest baseline and report held-out accuracy, macro F1, per-class metrics, and confusion matrix.
- [x] Save models behind an owned-path manifest, compatibility checks, and SHA-256 verification.
- [x] Mark a model stale when the dataset changes and require explicit retraining.
- [x] Implement separate `/train` and `/predict` interfaces over one server-owned serial connection.
- [x] Add immutable named datasets with explicit create/select behavior.
- [x] Bind sessions and captures to the active dataset revision.
- [x] List and activate saved models against their exact historical dataset revision.
- [x] Add exact-confirmation deletion for saved models and dataset cascades.
- [x] Add offline-first Train and Predict management controls.
- [x] Add an idempotent legacy A/B/C migration with dry-run mode.
- [ ] Verify exact ESP32 pins, flex-sensor divider safety, and independent movement.
- [ ] Collect at least five real recordings for each of A, B, and C.
- [ ] Train the first real model and review its held-out recording metrics.
- [ ] Run repeated real A/B/C predictions and record uncertain or confused poses.

## Checkpoint B: lean recognition baseline

- [ ] Held-out real-recording results justify the selected model and 0.60 uncertainty threshold.
- [ ] Each button-triggered three-second hold returns A, B, C, or `UNCERTAIN`.
- [ ] Repeated predictions work without restarting the server or reopening the serial device.

## Checkpoint C: Friday acceptance

- [ ] Run the complete real hardware path on the R4.
- [ ] Measure end-to-end latency, disconnect behavior, false activations, and class quality.
- [ ] Record passed targets, misses, evidence, and the next hardware/software action.
- [ ] Defer two-way microphone, speech-to-text, speaker/TTS, and wearable display work until after this checkpoint.
