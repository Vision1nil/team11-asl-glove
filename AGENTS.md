# Project Instructions

- After every material step, explain exactly what changed in understandable terms.
- Treat the Raspberry Pi 4 Model B as the **R4** in user-facing communication.
- Keep Friday's primary path real: flex sensors -> ESP32 -> USB serial -> R4 -> FastAPI/WebSocket -> dashboard.
- Simulation or replay may support development and automated tests, but it must never silently replace the real serial path.
- Keep ESP32 ADC pin assignments configurable until the exact board variant and wiring are verified.
- Do not add IMU, speech-to-text, runtime TTS, React, cloud hosting, user accounts, or automatic retraining to the Friday scope.
- Use recording-level train/test splits. Never split adjacent sensor rows randomly across train and test sets.
- Keep raw recordings immutable and out of Git.
- Use test-driven development for behavior changes and verify the complete suite before claiming completion.
- Preserve a simple offline-first dashboard with restrained colors, no gradients, no circular badge-heavy status styling, and no dependency on external CDNs.
