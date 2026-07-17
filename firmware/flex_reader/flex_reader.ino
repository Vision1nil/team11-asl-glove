#include <Arduino.h>
#include <esp_system.h>
#include <inttypes.h>

#include "config.h"

#ifndef ARDUINO_ARCH_ESP32
#error "This firmware requires an ESP32 Arduino board target"
#endif

#if !defined(FLEX_PIN_THUMB) || !defined(FLEX_PIN_INDEX) || \
    !defined(FLEX_PIN_MIDDLE) || !defined(FLEX_PIN_RING) || \
    !defined(FLEX_PIN_PINKY)
#error "All five flex sensor pin macros must be defined"
#endif

#if FLEX_PIN_THUMB < 0 || FLEX_PIN_INDEX < 0 || FLEX_PIN_MIDDLE < 0 || \
    FLEX_PIN_RING < 0 || FLEX_PIN_PINKY < 0
#error "Flex sensor pins are not configured; copy config.example.h to config.h and verify the board"
#endif

#if FLEX_PIN_THUMB == FLEX_PIN_INDEX || FLEX_PIN_THUMB == FLEX_PIN_MIDDLE || \
    FLEX_PIN_THUMB == FLEX_PIN_RING || FLEX_PIN_THUMB == FLEX_PIN_PINKY || \
    FLEX_PIN_INDEX == FLEX_PIN_MIDDLE || FLEX_PIN_INDEX == FLEX_PIN_RING || \
    FLEX_PIN_INDEX == FLEX_PIN_PINKY || FLEX_PIN_MIDDLE == FLEX_PIN_RING || \
    FLEX_PIN_MIDDLE == FLEX_PIN_PINKY || FLEX_PIN_RING == FLEX_PIN_PINKY
#error "Flex sensor pins must be unique"
#endif

constexpr uint8_t FLEX_PINS[5] = {
    FLEX_PIN_THUMB, FLEX_PIN_INDEX, FLEX_PIN_MIDDLE, FLEX_PIN_RING, FLEX_PIN_PINKY};
constexpr uint32_t SAMPLE_PERIOD_MS = 20;

uint32_t boot_id = 0;
uint32_t sequence = 0;
uint32_t next_sample_ms = 0;

void emit_sample(uint32_t timestamp_ms) {
  uint16_t flex[5];
  for (size_t index = 0; index < 5; ++index) {
    flex[index] = static_cast<uint16_t>(analogRead(FLEX_PINS[index]));
  }

  // The JSON "flex" array is always thumb, index, middle, ring, pinky.
  Serial.printf(
      "{\"schema_version\":1,\"boot_id\":%" PRIu32
      ",\"sequence\":%" PRIu32 ",\"timestamp_ms\":%" PRIu32
      ",\"flex\":[%u,%u,%u,%u,%u]}\n",
      boot_id,
      sequence,
      timestamp_ms,
      flex[0],
      flex[1],
      flex[2],
      flex[3],
      flex[4]);
  sequence += 1;
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  for (const uint8_t pin : FLEX_PINS) {
    pinMode(pin, INPUT);
  }
  boot_id = esp_random();
  next_sample_ms = millis();
}

void loop() {
  const uint32_t now = millis();
  if (static_cast<int32_t>(now - next_sample_ms) < 0) {
    yield();
    return;
  }

  next_sample_ms += SAMPLE_PERIOD_MS;
  if (static_cast<int32_t>(now - next_sample_ms) >= 0) {
    next_sample_ms = now + SAMPLE_PERIOD_MS;
  }
  emit_sample(now);
}
