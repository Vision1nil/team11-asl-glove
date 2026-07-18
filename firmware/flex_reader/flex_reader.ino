#include <Arduino.h>
#include <esp_system.h>
#include <inttypes.h>

#include "config.h"

#if ENABLE_MPU6050
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Wire.h>
#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#endif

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

#if ENABLE_MPU6050
constexpr uint8_t WHO_AM_I_REGISTER = 0x75;
constexpr uint8_t EXPECTED_WHO_AM_I = 0x68;
constexpr uint8_t SENSOR_FRAME_REGISTER = 0x3B;
constexpr size_t SENSOR_FRAME_BYTES = 14;
constexpr float GYRO_LSB_PER_DEGREE_PER_SECOND = 65.5f;
constexpr float SAMPLE_PERIOD_SECONDS = SAMPLE_PERIOD_MS / 1000.0f;
constexpr size_t GYRO_BIAS_SAMPLE_COUNT = 25;
constexpr int32_t GYRO_MDPS_WIRE_LIMIT = 500000;
constexpr int32_t ANGLE_MDEG_WIRE_LIMIT = 2000000;
constexpr float GYRO_DPS_WIRE_LIMIT =
    static_cast<float>(GYRO_MDPS_WIRE_LIMIT) / 1000.0f;
constexpr float ANGLE_DEG_WIRE_LIMIT =
    static_cast<float>(ANGLE_MDEG_WIRE_LIMIT) / 1000.0f;
constexpr char CAPTURE_START_PREFIX[] = "CAPTURE_START ";
constexpr size_t CAPTURE_COMMAND_BUFFER_SIZE = 32;

Adafruit_MPU6050 imu;
bool imu_ready = false;
char capture_command_buffer[CAPTURE_COMMAND_BUFFER_SIZE];
size_t capture_command_length = 0;
bool capture_command_overflow = false;
bool bias_calibration_active = false;
size_t bias_calibration_sample_count = 0;
float gyro_bias_accumulator[3] = {0.0f, 0.0f, 0.0f};
float gyro_bias_dps[3] = {0.0f, 0.0f, 0.0f};
float angle_deg[3] = {0.0f, 0.0f, 0.0f};
float previous_corrected_gyro_dps[3] = {0.0f, 0.0f, 0.0f};
uint32_t pending_capture_id = 0;
uint32_t active_capture_id = 0;
uint32_t last_completed_capture_id = 0;
#endif

uint32_t boot_id = 0;
uint32_t sequence = 0;
uint32_t next_sample_ms = 0;

#if ENABLE_MPU6050
bool read_register(uint8_t address, uint8_t register_address, uint8_t *value) {
  Wire.beginTransmission(address);
  Wire.write(register_address);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }

  const size_t received = Wire.requestFrom(address, static_cast<uint8_t>(1));
  if (received != 1 || Wire.available() != 1) {
    return false;
  }

  *value = static_cast<uint8_t>(Wire.read());
  return true;
}

bool read_sensor_frame(uint8_t address, uint8_t *frame) {
  Wire.beginTransmission(address);
  Wire.write(SENSOR_FRAME_REGISTER);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }

  const size_t received = Wire.requestFrom(address, SENSOR_FRAME_BYTES);
  if (received != SENSOR_FRAME_BYTES) {
    return false;
  }

  for (size_t index = 0; index < SENSOR_FRAME_BYTES; ++index) {
    if (Wire.available() < 1) {
      return false;
    }
    frame[index] = static_cast<uint8_t>(Wire.read());
  }
  return true;
}

int16_t decode_signed_axis(const uint8_t *frame, size_t offset) {
  const uint16_t combined =
      (static_cast<uint16_t>(frame[offset]) << 8) | frame[offset + 1];
  return static_cast<int16_t>(combined);
}

float clamp_symmetric(float value, float limit) {
  if (value > limit) {
    return limit;
  }
  if (value < -limit) {
    return -limit;
  }
  return value;
}

bool initialize_imu() {
  Wire.begin(SDA, SCL);
  Wire.setClock(100000);

  uint8_t who_am_i = 0;
  const uint8_t address = MPU6050_I2C_ADDRESS;
  if (!read_register(address, WHO_AM_I_REGISTER, &who_am_i) ||
      who_am_i != EXPECTED_WHO_AM_I ||
      !imu.begin(MPU6050_I2C_ADDRESS, &Wire)) {
    return false;
  }

  imu.setGyroRange(MPU6050_RANGE_500_DEG);
  imu.setFilterBandwidth(MPU6050_BAND_21_HZ);
  imu.setSampleRateDivisor(19);
  return true;
}

bool parse_capture_command(const char *command, uint32_t *capture_token) {
  constexpr size_t prefix_length = sizeof(CAPTURE_START_PREFIX) - 1;
  if (strncmp(command, CAPTURE_START_PREFIX, prefix_length) != 0) {
    return false;
  }

  const char *value = command + prefix_length;
  if (*value < '0' || *value > '9') {
    return false;
  }

  errno = 0;
  char *end = nullptr;
  const unsigned long long parsed = strtoull(value, &end, 10);
  if (errno != 0 || *end != '\0' || parsed == 0 || parsed > UINT32_MAX) {
    return false;
  }

  *capture_token = static_cast<uint32_t>(parsed);
  return true;
}

void start_bias_calibration(uint32_t capture_token) {
  if (capture_token == pending_capture_id ||
      capture_token == active_capture_id ||
      capture_token == last_completed_capture_id) {
    return;
  }

  pending_capture_id = capture_token;
  bias_calibration_sample_count = 0;
  for (size_t axis = 0; axis < 3; ++axis) {
    gyro_bias_accumulator[axis] = 0.0f;
  }
  bias_calibration_active = true;
}

void process_serial_commands() {
  while (Serial.available() > 0) {
    const int next_byte = Serial.read();
    if (next_byte < 0) {
      return;
    }

    const char character = static_cast<char>(next_byte);
    if (character == '\n') {
      if (!capture_command_overflow && capture_command_length > 0) {
        capture_command_buffer[capture_command_length] = '\0';
        uint32_t capture_token = 0;
        if (parse_capture_command(capture_command_buffer, &capture_token)) {
          start_bias_calibration(capture_token);
        }
      }
      capture_command_length = 0;
      capture_command_overflow = false;
      continue;
    }
    if (character == '\r' || capture_command_overflow) {
      continue;
    }
    if (capture_command_length + 1 >= CAPTURE_COMMAND_BUFFER_SIZE) {
      capture_command_length = 0;
      capture_command_overflow = true;
      continue;
    }
    capture_command_buffer[capture_command_length] = character;
    capture_command_length += 1;
  }
}

bool collect_bias_sample(const float gyro_dps[3]) {
  if (!bias_calibration_active) {
    return false;
  }

  for (size_t axis = 0; axis < 3; ++axis) {
    gyro_bias_accumulator[axis] += gyro_dps[axis];
  }
  bias_calibration_sample_count += 1;
  if (bias_calibration_sample_count < GYRO_BIAS_SAMPLE_COUNT) {
    return false;
  }

  for (size_t axis = 0; axis < 3; ++axis) {
    gyro_bias_dps[axis] =
        gyro_bias_accumulator[axis] / GYRO_BIAS_SAMPLE_COUNT;
    angle_deg[axis] = 0.0f;
    previous_corrected_gyro_dps[axis] = 0.0f;
  }
  last_completed_capture_id = active_capture_id;
  active_capture_id = pending_capture_id;
  pending_capture_id = 0;
  bias_calibration_active = false;
  return true;
}

void emit_sample(uint32_t timestamp_ms) {
  uint16_t flex[5];
  for (size_t index = 0; index < 5; ++index) {
    flex[index] = static_cast<uint16_t>(analogRead(FLEX_PINS[index]));
  }

  uint8_t frame[SENSOR_FRAME_BYTES];
  if (!imu_ready || !read_sensor_frame(MPU6050_I2C_ADDRESS, frame)) {
    return;
  }

  const int16_t gyro_raw[3] = {
      decode_signed_axis(frame, 8),
      decode_signed_axis(frame, 10),
      decode_signed_axis(frame, 12),
  };
  float gyro_dps[3];
  for (size_t axis = 0; axis < 3; ++axis) {
    gyro_dps[axis] =
        static_cast<float>(gyro_raw[axis]) / GYRO_LSB_PER_DEGREE_PER_SECOND;
  }

  const bool capture_started = collect_bias_sample(gyro_dps);
  float corrected_gyro_dps[3];
  int32_t gyro_mdps[3];
  int32_t angle_mdeg[3];
  for (size_t axis = 0; axis < 3; ++axis) {
    corrected_gyro_dps[axis] = clamp_symmetric(
        gyro_dps[axis] - gyro_bias_dps[axis], GYRO_DPS_WIRE_LIMIT);
    if (active_capture_id != 0 && !bias_calibration_active &&
        !capture_started) {
      angle_deg[axis] +=
          0.5f * (previous_corrected_gyro_dps[axis] +
                  corrected_gyro_dps[axis]) *
          SAMPLE_PERIOD_SECONDS;
    }
    angle_deg[axis] =
        clamp_symmetric(angle_deg[axis], ANGLE_DEG_WIRE_LIMIT);
    gyro_mdps[axis] =
        static_cast<int32_t>(lroundf(corrected_gyro_dps[axis] * 1000.0f));
    angle_mdeg[axis] =
        static_cast<int32_t>(lroundf(angle_deg[axis] * 1000.0f));
    previous_corrected_gyro_dps[axis] = corrected_gyro_dps[axis];
  }

  // The JSON "flex" array is always thumb, index, middle, ring, pinky.
  Serial.printf(
      "{\"schema_version\":2,\"message_type\":\"sample\",\"boot_id\":%" PRIu32
      ",\"sequence\":%" PRIu32 ",\"timestamp_ms\":%" PRIu32
      ",\"capture_id\":%" PRIu32 ",\"flex\":[%u,%u,%u,%u,%u]"
      ",\"gyro_mdps\":[%" PRId32 ",%" PRId32 ",%" PRId32 "]"
      ",\"angle_mdeg\":[%" PRId32 ",%" PRId32 ",%" PRId32 "]}\n",
      boot_id,
      sequence,
      timestamp_ms,
      active_capture_id,
      flex[0],
      flex[1],
      flex[2],
      flex[3],
      flex[4],
      gyro_mdps[0],
      gyro_mdps[1],
      gyro_mdps[2],
      angle_mdeg[0],
      angle_mdeg[1],
      angle_mdeg[2]);
  sequence += 1;
}
#else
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
#endif

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  for (const uint8_t pin : FLEX_PINS) {
    pinMode(pin, INPUT);
  }
  boot_id = esp_random();
#if ENABLE_MPU6050
  imu_ready = initialize_imu();
#endif
  next_sample_ms = millis();
}

void loop() {
#if ENABLE_MPU6050
  process_serial_commands();
#endif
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
  yield();
}
