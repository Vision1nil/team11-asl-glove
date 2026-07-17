#include <Arduino.h>
#include <inttypes.h>

// Temporary Feather ESP32-S3 wiring probe. This reads exposed analog-capable
// header pins only; it does not infer which pin belongs to which finger.
constexpr uint8_t PROBE_PINS[] = {A0, A1, A2, A3, A4, A5, 5, 6, 9, 10, 11, 12, 13};
constexpr size_t PROBE_PIN_COUNT = sizeof(PROBE_PINS) / sizeof(PROBE_PINS[0]);
constexpr uint32_t PROBE_PERIOD_MS = 100;

uint32_t sequence = 0;
uint32_t next_probe_ms = 0;

void emit_probe() {
  uint16_t values[PROBE_PIN_COUNT];
  for (size_t index = 0; index < PROBE_PIN_COUNT; ++index) {
    values[index] = static_cast<uint16_t>(analogRead(PROBE_PINS[index]));
  }

  Serial.printf(
      "{\"probe_version\":1,\"sequence\":%" PRIu32
      ",\"values\":{\"A0\":%u,\"A1\":%u,\"A2\":%u,\"A3\":%u,"
      "\"A4\":%u,\"A5\":%u,\"D5\":%u,\"D6\":%u,\"D9\":%u,"
      "\"D10\":%u,\"D11\":%u,\"D12\":%u,\"D13\":%u}}\n",
      sequence,
      values[0],
      values[1],
      values[2],
      values[3],
      values[4],
      values[5],
      values[6],
      values[7],
      values[8],
      values[9],
      values[10],
      values[11],
      values[12]);
  sequence += 1;
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  for (const uint8_t pin : PROBE_PINS) {
    pinMode(pin, INPUT);
  }
  next_probe_ms = millis();
}

void loop() {
  const uint32_t now = millis();
  if (static_cast<int32_t>(now - next_probe_ms) < 0) {
    yield();
    return;
  }

  next_probe_ms += PROBE_PERIOD_MS;
  if (static_cast<int32_t>(now - next_probe_ms) >= 0) {
    next_probe_ms = now + PROBE_PERIOD_MS;
  }
  emit_probe();
}
