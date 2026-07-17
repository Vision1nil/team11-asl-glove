# A/B/C Training and Prediction Dashboard Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add two R4-served web interfaces that collect labeled A/B/C captures and run one button-triggered Random Forest prediction from the same three-second sensor contract.

**Architecture:** The existing 50 Hz serial worker remains the only hardware reader. It publishes every accepted packet and its R4 monotonic receive time to a bounded packet feed. A server-side workflow coordinator selects 30 packets against absolute 100 ms deadlines, persists recordings and models atomically, and serializes capture/training operations behind one lock. FastAPI exposes typed JSON commands while WebSocket remains the live state channel for both offline pages.

**Tech Stack:** Python 3.11, FastAPI, asyncio, NumPy, scikit-learn RandomForestClassifier, joblib, plain HTML/CSS/JavaScript, pytest, Ruff.

---

### Task 0: Prove R4 ML dependency compatibility

**Files:**
- Modify: `pyproject.toml`
- Create: `constraints.txt`
- R4 target: disposable `~/asl-glove-ml-smoke` virtual environment

**Step 1:** Pin mutually compatible NumPy, scikit-learn, and joblib versions in the project and constraints file rather than relying on broad ranges.

**Step 2:** Transfer only the dependency metadata to the R4, create a disposable Python 3.11 virtual environment, install with the constraints file, and run an import/version/one-row Random Forest fit smoke test.

**Step 3:** Remove only the disposable smoke environment. Do not deploy the application or touch runtime data.

**Step 4:** Verify the Mac environment against the same pins and commit with `build: pin lean model dependencies`.

### Task 1: Packet feed and atomic operational hub updates

**Files:**
- Create: `src/asl_glove/packet_feed.py`
- Modify: `src/asl_glove/hub.py`
- Modify: `src/asl_glove/sources.py`
- Create: `tests/test_packet_feed.py`
- Modify: `tests/test_hub.py`
- Modify: `tests/test_sensor_sources.py` only if the source timestamp contract needs coverage

**Step 1:** Write failing tests for a bounded packet feed that publishes an immutable packet envelope with monotonic R4 receive time, lets consumers take a cursor and wait for the next envelope, preserves sequence order, does not mistake repeated reads for new packets, and wakes waiters safely.

**Step 2:** Write failing tests for an atomic `patch_sections()` API that updates only named top-level workflow sections, preserves source/transport state, deep-copies input, rejects unknown sections, increments the hub version only on change, and wakes WebSocket waiters.

**Step 3:** Run the focused tests and verify the missing behavior fails.

**Step 4:** Implement the packet feed, publish each returned source packet from `run_sensor_source()`, and implement the smallest locked hub update.

**Step 5:** Run focused tests and the full suite.

**Step 6:** Commit with `feat: publish packets for timed workflows`.

### Task 2: Three-second capture controller

**Files:**
- Create: `src/asl_glove/capture.py`
- Create: `tests/test_capture.py`

**Step 1:** Write failing tests for constants `ALLOWED_LABELS=("A", "B", "C")`, 500 ms countdown, 100 ms sampling, 30 required unique packets, label validation, stale/disconnected/reboot/counter-rollover failure, exact progress publication, and no partial window on error.

**Step 2:** Use injected sleep/monotonic clock, a packet-feed cursor taken after countdown, and real `SensorHub` status so tests run instantly. Lock the wall-clock contract to 30 absolute deadlines at `+0.1` through `+3.0` seconds; select the earliest unique packet received at or after each deadline without accumulating sleep drift. Verify RED with `python -m pytest tests/test_capture.py -v`.

**Step 3:** Implement one packet-window capture primitive used by both training and prediction. Keep the browser out of timing decisions. Reject an ESP32 restart or unsigned counter rollover for the current lean capture rather than allowing inconsistent recording validation.

**Step 4:** Verify focused and full suites.

**Step 5:** Commit with `feat: capture three-second gesture windows`.

### Task 3: Dataset catalog and lean feature profile

**Files:**
- Create: `src/asl_glove/dataset.py`
- Create: `tests/test_dataset.py`
- Modify: `src/asl_glove/settings.py`
- Modify: `tests/test_settings.py`
- Modify: `tests/test_launcher.py`
- Modify: `tests/test_sensor_sources.py` if required settings affect source fixtures
- Modify: `src/asl_glove/recordings.py`
- Modify: `tests/test_recordings.py`
- Modify: `src/asl_glove/features.py`
- Modify: `tests/test_features.py`
- Modify: `.env.example`

**Step 1:** Write failing tests for required absolute `DATA_ROOT` and `MODEL_ROOT` settings, safe session/recording identifiers, A/B/C counts, deterministic ordering, corrupt/incompatible recording reporting, and a clearly named full-range ADC profile for the no-calibration lean path.

**Step 2:** Write failing tests proving a recording is created through a same-filesystem staging directory and atomically renamed only after all files validate; failed writes leave neither a visible recording nor staging debris.

**Step 3:** Write failing tests for a shared pure `extract_window_features(packets, profile)` primitive and assert bit-identical output when the recording wrapper and prediction path receive identical packets.

**Step 4:** Verify RED, then implement the absolute settings, atomic recording writer, filesystem catalog, and shared feature primitive. Keep runtime data outside source control and keep corrupt/incompatible recordings visible as errors rather than silently training around them.

**Step 5:** Verify that every 30-row recording trims to 20 stable rows and yields exactly the existing ten median/std features.

**Step 6:** Commit with `feat: persist A B C recordings atomically`.

### Task 4: Random Forest training and trusted artifact

**Files:**
- Create: `src/asl_glove/modeling.py`
- Create: `tests/test_modeling.py`

**Step 1:** Write failing tests for minimum five recordings per class; deterministic per-class shuffling; an exact two-recordings-per-class holdout; ten-feature schema; A/B/C-only labels; accuracy/macro-F1/per-class/confusion metrics; refit-on-all behavior; model score output; and `UNCERTAIN` thresholding.

**Step 2:** Write failing artifact tests for same-filesystem staging and atomic version-directory rename, atomic current pointer, manifest/model SHA-256 binding before `joblib.load`, owned-path enforcement, labels/schema/calibration/library compatibility, recording IDs, and dataset fingerprint.

**Step 3:** Verify RED, then implement a fixed-seed `RandomForestClassifier`, guarded artifact save/load, model staleness check, and prediction result. Never split sensor rows.

**Step 4:** Verify focused and full suites.

**Step 5:** Commit with `feat: train A B C random forest`.

### Task 5: Workflow coordinator and API contract

**Files:**
- Create: `src/asl_glove/workflows.py`
- Create: `tests/test_workflows.py`
- Modify: `src/asl_glove/web.py`
- Modify: `src/asl_glove/launcher.py`
- Modify: `tests/test_web.py`
- Modify: `tests/test_launcher.py`

**Step 1:** Write failing tests for dataset summary, new-session creation, asynchronous capture start, one global operation lock, HTTP 409 busy responses, training readiness, background model training, prediction blocking without a current compatible model, three-second prediction completion, operation-ID state publication, exception publication, and lifespan cancellation/awaiting.

**Step 2:** Specify Pydantic request and response schemas and test these routes:

```text
GET  /api/dataset
POST /api/sessions
POST /api/captures/training
POST /api/model/train
GET  /api/model
POST /api/captures/prediction
```

Async command routes return HTTP 202 with `operation_id`. Any incompatible active operation returns 409, an invalid label returns 422, and unavailable sensor/model/dataset states return explicit readiness errors. Every workflow WebSocket update includes `operation_id`.

**Step 3:** Implement dependency-injected workflow services, run blocking filesystem/model work with `asyncio.to_thread`, and let FastAPI lifespan track all operation tasks. Shutdown cancels and awaits unfinished tasks; no task exception is lost.

**Step 4:** Verify focused tests, real lifespan behavior, and full suite.

**Step 5:** Commit with `feat: expose gesture workflow API`.

### Task 6: Route and offline page contracts

**Files:**
- Modify: `src/asl_glove/web.py`
- Modify: `tests/test_web.py`
- Create: `src/asl_glove/static/train.html`
- Create: `src/asl_glove/static/train.js`
- Create: `src/asl_glove/static/predict.html`
- Create: `src/asl_glove/static/predict.js`
- Modify: `src/asl_glove/static/index.html`
- Modify: `src/asl_glove/static/styles.css`
- Modify: `tests/test_static_dashboard.py`
- Modify: `tests/test_package_assets.py`

**Step 1:** Write failing tests for `/train` and `/predict`, fixed A/B/C options, required action/progress/result elements, local assets only, no gradients/CDNs/React, accessible labels/focus/live regions, and wheel package inclusion.

**Step 2:** Verify RED.

**Step 3:** Add semantic HTML shells and shared navigation while preserving the existing lab-instrument design system.

**Step 4:** Verify focused tests.

**Step 5:** Commit with `feat: add training and prediction pages`.

### Task 7: Training page interaction

**Files:**
- Modify: `src/asl_glove/static/train.js`
- Modify: `src/asl_glove/static/styles.css`
- Modify: `tests/test_static_dashboard.py`

**Step 1:** Add failing source-contract tests for fixed label submission, busy disabling, countdown/recording progress, WebSocket reconnect, per-label counts, new-session action, training readiness, training request, metrics rendering, demo warning, and actionable errors.

**Step 2:** Verify RED, then implement minimal browser behavior against the tested API/state schema.

**Step 3:** Verify focused and full suites.

**Step 4:** Commit with `feat: operate A B C training dashboard`.

### Task 8: Prediction page interaction

**Files:**
- Modify: `src/asl_glove/static/predict.js`
- Modify: `src/asl_glove/static/styles.css`
- Modify: `tests/test_static_dashboard.py`

**Step 1:** Add failing source-contract tests for model/sensor readiness, start prediction, exact hold progress, result clearing, large A/B/C/UNCERTAIN output, score rendering, predict-again behavior, and error state.

**Step 2:** Verify RED, implement, and verify GREEN.

**Step 3:** Run the full suite.

**Step 4:** Commit with `feat: add button-triggered letter prediction`.

### Task 9: Local integration and visual verification — browser checkpoint

**Files:**
- Modify: `README.md`
- Modify: `docs/TASKS.md`
- Modify: `.env.example`

**Step 1:** Start explicit demo mode and verify `/`, `/train`, and `/predict` through real Uvicorn/WebSocket networking.

**Step 2:** Exercise safe API failures and a deterministic test workflow without presenting demo data as hardware evidence.

**Step 3:** Inspect desktop and 390 px layouts, keyboard navigation, countdown/result hierarchy, no horizontal overflow, reduced motion, and browser console warnings.

**Step 4:** Build a wheel and prove all pages/assets work from a non-editable temporary install.

**Step 5:** Run `python -m pytest`, `python -m ruff check .`, `python -m ruff format --check .`, and `git diff --check`.

**Step 6:** Commit with `docs: document A B C dashboard workflow`.

### Task 10: R4 transfer and smoke test — R4 checkpoint

**Files:**
- R4 target: `~/asl_gloves`

**Step 1:** Recheck R4 system/filesystem health and verify no ESP32 serial device is present or name the detected stable `/dev/serial/by-id/...` path.

**Step 2:** Transfer tracked source without `.git`, `.venv`, local recordings, models, calibration files, or secrets.

**Step 3:** Create a clean R4 virtual environment and install `.[dev]` using `constraints.txt` so the test and formatting tools are present and model-library versions match the artifact contract.

**Step 4:** Run the full test suite on the R4, then launch explicit demo mode bound to loopback.

**Step 5:** Verify health, both pages, and WebSocket through an SSH tunnel from the Mac.

**Step 6:** Stop the temporary server. Do not enable a boot service until real hardware behavior is accepted.

**Step 7:** Record the remaining real-hardware blockers and commit any deployment documentation corrections.

## Scope checkpoints

- **Backend checkpoint (Tasks 0–5):** packet timing, atomic data/model storage, shared features, Random Forest, lock, tasks, and typed API work end to end under tests.
- **Browser checkpoint (Tasks 6–9):** both offline interfaces complete the explicit demo workflow and pass visual/package verification.
- **R4 checkpoint (Task 10):** clean constrained install and demo smoke test succeed; real hardware remains a separately named acceptance step.

If schedule pressure appears, retain every backend correctness requirement and the two core page flows. Defer only cosmetic animation, extended metrics presentation, and nonessential root-dashboard rearrangement.
