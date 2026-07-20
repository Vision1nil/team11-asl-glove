#include <Arduino.h>
#include <esp_system.h>
#include <inttypes.h>

#include "config.h"

#ifndef IMU_BACKEND_NONE
#define IMU_BACKEND_NONE 0
#endif
#ifndef IMU_BACKEND_MPU6050
#define IMU_BACKEND_MPU6050 1
#endif
#ifndef IMU_BACKEND_LSM6DS0
#define IMU_BACKEND_LSM6DS0 2
#endif
#ifndef IMU_BACKEND_LSM6DSO
#define IMU_BACKEND_LSM6DSO 3
#endif
#ifndef ENABLE_MPU6050
#define ENABLE_MPU6050 0
#endif
#ifndef IMU_BACKEND
#if ENABLE_MPU6050
#define IMU_BACKEND IMU_BACKEND_MPU6050
#else
#define IMU_BACKEND IMU_BACKEND_NONE
#endif
#endif

#if IMU_BACKEND == IMU_BACKEND_MPU6050
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Wire.h>
#endif

#if IMU_BACKEND == IMU_BACKEND_LSM6DS0 || \
    IMU_BACKEND == IMU_BACKEND_LSM6DSO
#include <Wire.h>
#endif

#if IMU_BACKEND != IMU_BACKEND_NONE
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#endif

#ifndef ARDUINO_ARCH_ESP32
#error "This firmware requires an ESP32 Arduino board target"
#endif

#if IMU_BACKEND < IMU_BACKEND_NONE || IMU_BACKEND > IMU_BACKEND_LSM6DSO
#error "IMU_BACKEND must select a supported compile-time backend"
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

#if (IMU_BACKEND == IMU_BACKEND_LSM6DS0 || \
     IMU_BACKEND == IMU_BACKEND_LSM6DSO) && \
    (!defined(IMU_SDA_PIN) || !defined(IMU_SCL_PIN) || \
     IMU_SDA_PIN < 0 || IMU_SCL_PIN < 0 || \
     IMU_SDA_PIN == IMU_SCL_PIN)
#error "LSM6 SDA and SCL pins must be configured and unique"
#endif

#if (IMU_BACKEND == IMU_BACKEND_LSM6DS0 || \
     IMU_BACKEND == IMU_BACKEND_LSM6DSO) && \
    (!defined(IMU_I2C_ADDRESS) || \
     (IMU_I2C_ADDRESS != 0x6A && IMU_I2C_ADDRESS != 0x6B))
#error "LSM6 production backends require a verified 0x6A or 0x6B address"
#endif

constexpr uint8_t FLEX_PINS[5] = {
    FLEX_PIN_THUMB, FLEX_PIN_INDEX, FLEX_PIN_MIDDLE, FLEX_PIN_RING, FLEX_PIN_PINKY};
constexpr uint32_t SAMPLE_PERIOD_MS = 20;

#if IMU_BACKEND != IMU_BACKEND_NONE
constexpr float SAMPLE_PERIOD_SECONDS = SAMPLE_PERIOD_MS / 1000.0f;
constexpr size_t GYRO_BIAS_SAMPLE_COUNT = 25;
constexpr int32_t GYRO_MDPS_WIRE_LIMIT = 500000;
constexpr int32_t ANGLE_MDEG_WIRE_LIMIT = 2000000;
constexpr float GYRO_DPS_WIRE_LIMIT =
    static_cast<float>(GYRO_MDPS_WIRE_LIMIT) / 1000.0f;
constexpr float ANGLE_DEG_WIRE_LIMIT =
    static_cast<float>(ANGLE_MDEG_WIRE_LIMIT) / 1000.0f;
constexpr float ACCEL_MG_WIRE_LIMIT = 16000.0f;
constexpr uint32_t IMU_RETRY_PERIOD_MS = 1000;
constexpr size_t SCHEMA_V2_PACKET_BYTES = 512;
constexpr char CAPTURE_START_PREFIX[] = "CAPTURE_START ";
constexpr size_t CAPTURE_COMMAND_BUFFER_SIZE = 32;

struct ImuSample {
  float gyro_dps[3];
  float accel_mg[3];
};

bool imu_ready = false;
uint32_t next_imu_retry_ms = 0;
char capture_command_buffer[CAPTURE_COMMAND_BUFFER_SIZE];
size_t capture_command_length = 0;
bool capture_command_overflow = false;
bool bias_calibration_active = false;
bool gyro_bias_ready = false;
size_t bias_calibration_sample_count = 0;
float gyro_bias_accumulator[3] = {0.0f, 0.0f, 0.0f};
float gyro_bias_dps[3] = {0.0f, 0.0f, 0.0f};
float angle_deg[3] = {0.0f, 0.0f, 0.0f};
float previous_corrected_gyro_dps[3] = {0.0f, 0.0f, 0.0f};
uint32_t pending_capture_id = 0;
uint32_t active_capture_id = 0;
uint32_t last_completed_capture_id = 0;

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

bool write_register(uint8_t address, uint8_t register_address, uint8_t value) {
  Wire.beginTransmission(address);
  Wire.write(register_address);
  Wire.write(value);
  return Wire.endTransmission() == 0;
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
#endif

#if IMU_BACKEND == IMU_BACKEND_MPU6050
constexpr uint8_t WHO_AM_I_REGISTER = 0x75;
constexpr uint8_t EXPECTED_WHO_AM_I = 0x68;
constexpr uint8_t SENSOR_FRAME_REGISTER = 0x3B;
constexpr size_t SENSOR_FRAME_BYTES = 14;
constexpr float ACCEL_LSB_PER_G = 16384.0f;
constexpr float GYRO_LSB_PER_DEGREE_PER_SECOND = 65.5f;

Adafruit_MPU6050 imu;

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

bool read_imu_sample(ImuSample *sample) {
  uint8_t frame[SENSOR_FRAME_BYTES];
  if (!read_sensor_frame(MPU6050_I2C_ADDRESS, frame)) {
    return false;
  }

  const int16_t accel_raw[3] = {
      decode_signed_axis(frame, 0),
      decode_signed_axis(frame, 2),
      decode_signed_axis(frame, 4),
  };
  const int16_t gyro_raw[3] = {
      decode_signed_axis(frame, 8),
      decode_signed_axis(frame, 10),
      decode_signed_axis(frame, 12),
  };
  for (size_t axis = 0; axis < 3; ++axis) {
    sample->gyro_dps[axis] =
        static_cast<float>(gyro_raw[axis]) / GYRO_LSB_PER_DEGREE_PER_SECOND;
    sample->accel_mg[axis] =
        static_cast<float>(accel_raw[axis]) * 1000.0f / ACCEL_LSB_PER_G;
  }
  return true;
}
#endif

#if IMU_BACKEND == IMU_BACKEND_LSM6DS0 || \
    IMU_BACKEND == IMU_BACKEND_LSM6DSO
constexpr uint8_t LSM6_WHO_AM_I_REGISTER = 0x0F;
constexpr uint8_t LSM6DS0_EXPECTED_WHO_AM_I = 0x68;
constexpr uint8_t LSM6DS0_CTRL_REG1_G = 0x10;
constexpr uint8_t LSM6DS0_CTRL_REG1_G_VALUE = 0x68;
constexpr uint8_t LSM6DS0_CTRL_REG6_XL = 0x20;
constexpr uint8_t LSM6DS0_CTRL_REG6_XL_VALUE = 0x00;
constexpr uint8_t LSM6DS0_CTRL_REG8 = 0x22;
constexpr uint8_t LSM6DS0_CTRL_REG8_VALUE = 0x44;
constexpr uint8_t LSM6DS0_GYRO_REGISTER = 0x18;
constexpr uint8_t LSM6DS0_ACCEL_REGISTER = 0x28;
constexpr uint8_t LSM6DSO_EXPECTED_WHO_AM_I = 0x6C;
constexpr uint8_t LSM6DSO_CTRL1_XL = 0x10;
constexpr uint8_t LSM6DSO_CTRL1_XL_VALUE = 0x40;
constexpr uint8_t LSM6DSO_CTRL2_G = 0x11;
constexpr uint8_t LSM6DSO_CTRL2_G_VALUE = 0x44;
constexpr uint8_t LSM6DSO_CTRL3_C = 0x12;
constexpr uint8_t LSM6DSO_CTRL3_C_VALUE = 0x44;
constexpr uint8_t LSM6DSO_GYRO_REGISTER = 0x22;
constexpr uint8_t LSM6DSO_ACCEL_REGISTER = 0x28;
constexpr size_t LSM6_BURST_BYTES = 6;
constexpr float LSM6_GYRO_MDPS_PER_LSB = 17.5f;
constexpr float LSM6_ACCEL_MG_PER_LSB = 0.061f;

bool read_lsm6_burst(uint8_t address, uint8_t start_register, uint8_t *frame) {
  Wire.beginTransmission(address);
  Wire.write(start_register);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }

  const size_t received = Wire.requestFrom(address, LSM6_BURST_BYTES);
  if (received != LSM6_BURST_BYTES) {
    return false;
  }

  for (size_t index = 0; index < LSM6_BURST_BYTES; ++index) {
    if (Wire.available() < 1) {
      return false;
    }
    frame[index] = static_cast<uint8_t>(Wire.read());
  }
  return true;
}

int16_t decode_little_endian_axis(const uint8_t *frame, size_t offset) {
  const uint16_t combined =
      static_cast<uint16_t>(frame[offset]) |
      (static_cast<uint16_t>(frame[offset + 1]) << 8);
  return static_cast<int16_t>(combined);
}

bool initialize_imu() {
  Wire.begin(IMU_SDA_PIN, IMU_SCL_PIN);
  Wire.setClock(100000);

  uint8_t who_am_i = 0;
  const uint8_t address = IMU_I2C_ADDRESS;
  if (!read_register(address, LSM6_WHO_AM_I_REGISTER, &who_am_i)) {
    return false;
  }

#if IMU_BACKEND == IMU_BACKEND_LSM6DS0
  if (who_am_i != LSM6DS0_EXPECTED_WHO_AM_I) {
    return false;
  }
  return write_register(address, LSM6DS0_CTRL_REG6_XL,
                        LSM6DS0_CTRL_REG6_XL_VALUE) &&
         write_register(address, LSM6DS0_CTRL_REG8,
                        LSM6DS0_CTRL_REG8_VALUE) &&
         write_register(address, LSM6DS0_CTRL_REG1_G,
                        LSM6DS0_CTRL_REG1_G_VALUE);
#else
  if (who_am_i != LSM6DSO_EXPECTED_WHO_AM_I) {
    return false;
  }
  return write_register(address, LSM6DSO_CTRL1_XL,
                        LSM6DSO_CTRL1_XL_VALUE) &&
         write_register(address, LSM6DSO_CTRL2_G,
                        LSM6DSO_CTRL2_G_VALUE) &&
         write_register(address, LSM6DSO_CTRL3_C,
                        LSM6DSO_CTRL3_C_VALUE);
#endif
}

bool read_imu_sample(ImuSample *sample) {
  uint8_t gyro_frame[LSM6_BURST_BYTES];
  uint8_t accel_frame[LSM6_BURST_BYTES];
#if IMU_BACKEND == IMU_BACKEND_LSM6DS0
  constexpr uint8_t gyro_register = LSM6DS0_GYRO_REGISTER;
  constexpr uint8_t accel_register = LSM6DS0_ACCEL_REGISTER;
#else
  constexpr uint8_t gyro_register = LSM6DSO_GYRO_REGISTER;
  constexpr uint8_t accel_register = LSM6DSO_ACCEL_REGISTER;
#endif
  if (!read_lsm6_burst(IMU_I2C_ADDRESS, gyro_register, gyro_frame) ||
      !read_lsm6_burst(IMU_I2C_ADDRESS, accel_register, accel_frame)) {
    return false;
  }

  const int16_t gyro_raw[3] = {
      decode_little_endian_axis(gyro_frame, 0),
      decode_little_endian_axis(gyro_frame, 2),
      decode_little_endian_axis(gyro_frame, 4),
  };
  const int16_t accel_raw[3] = {
      decode_little_endian_axis(accel_frame, 0),
      decode_little_endian_axis(accel_frame, 2),
      decode_little_endian_axis(accel_frame, 4),
  };
  for (size_t axis = 0; axis < 3; ++axis) {
    sample->gyro_dps[axis] =
        static_cast<float>(gyro_raw[axis]) * LSM6_GYRO_MDPS_PER_LSB / 1000.0f;
    sample->accel_mg[axis] =
        static_cast<float>(accel_raw[axis]) * LSM6_ACCEL_MG_PER_LSB;
  }
  return true;
}
#endif

uint32_t boot_id = 0;
uint32_t sequence = 0;
uint32_t next_sample_ms = 0;

#if IMU_BACKEND != IMU_BACKEND_NONE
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

void begin_bias_calibration() {
  bias_calibration_sample_count = 0;
  for (size_t axis = 0; axis < 3; ++axis) {
    gyro_bias_accumulator[axis] = 0.0f;
  }
  bias_calibration_active = true;
}

void start_live_bias_calibration() {
  pending_capture_id = 0;
  active_capture_id = 0;
  last_completed_capture_id = 0;
  gyro_bias_ready = false;
  begin_bias_calibration();
}

void discard_serial_input();

void mark_imu_available() {
  discard_serial_input();
  imu_ready = true;
  discard_serial_input();
  start_live_bias_calibration();
}

void start_bias_calibration(uint32_t capture_token) {
  if (!imu_ready) {
    return;
  }
  if (capture_token == pending_capture_id ||
      capture_token == active_capture_id ||
      capture_token == last_completed_capture_id) {
    return;
  }

  if (active_capture_id != 0) {
    last_completed_capture_id = active_capture_id;
  }
  active_capture_id = 0;
  pending_capture_id = capture_token;
  gyro_bias_ready = false;
  for (size_t axis = 0; axis < 3; ++axis) {
    angle_deg[axis] = 0.0f;
    previous_corrected_gyro_dps[axis] = 0.0f;
  }
  begin_bias_calibration();
}

void reset_capture_command_parser() {
  capture_command_length = 0;
  capture_command_overflow = false;
  memset(capture_command_buffer, 0, sizeof(capture_command_buffer));
}

void discard_serial_input() {
  while (Serial.available() > 0) {
    Serial.read();
  }
  reset_capture_command_parser();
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
      reset_capture_command_parser();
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
  gyro_bias_ready = true;
  active_capture_id = pending_capture_id;
  pending_capture_id = 0;
  bias_calibration_active = false;
  return true;
}

void mark_imu_unavailable(uint32_t now) {
  imu_ready = false;
  pending_capture_id = 0;
  active_capture_id = 0;
  last_completed_capture_id = 0;
  bias_calibration_active = false;
  gyro_bias_ready = false;
  bias_calibration_sample_count = 0;
  reset_capture_command_parser();
  for (size_t axis = 0; axis < 3; ++axis) {
    gyro_bias_accumulator[axis] = 0.0f;
    gyro_bias_dps[axis] = 0.0f;
    angle_deg[axis] = 0.0f;
    previous_corrected_gyro_dps[axis] = 0.0f;
  }
  next_imu_retry_ms = now + IMU_RETRY_PERIOD_MS;
}

void service_imu_recovery(uint32_t now) {
  if (imu_ready ||
      static_cast<int32_t>(now - next_imu_retry_ms) < 0) {
    return;
  }
  if (initialize_imu()) {
    mark_imu_available();
    return;
  }
  next_imu_retry_ms = now + IMU_RETRY_PERIOD_MS;
}

void emit_sample(uint32_t timestamp_ms) {
  uint16_t flex[5];
  for (size_t index = 0; index < 5; ++index) {
    flex[index] = static_cast<uint16_t>(analogRead(FLEX_PINS[index]));
  }

  if (!imu_ready) {
    return;
  }
  ImuSample imu_sample;
  if (!read_imu_sample(&imu_sample)) {
    mark_imu_unavailable(timestamp_ms);
    return;
  }

  const bool capture_started = collect_bias_sample(imu_sample.gyro_dps);
  float corrected_gyro_dps[3];
  float accel_mg_float[3];
  int32_t gyro_mdps[3];
  int32_t angle_mdeg[3];
  int32_t accel_mg[3];
  for (size_t axis = 0; axis < 3; ++axis) {
    corrected_gyro_dps[axis] = clamp_symmetric(
        imu_sample.gyro_dps[axis] - gyro_bias_dps[axis], GYRO_DPS_WIRE_LIMIT);
    if (gyro_bias_ready && !bias_calibration_active &&
        !capture_started) {
      angle_deg[axis] +=
          0.5f * (previous_corrected_gyro_dps[axis] +
                  corrected_gyro_dps[axis]) *
          SAMPLE_PERIOD_SECONDS;
    }
    angle_deg[axis] =
        clamp_symmetric(angle_deg[axis], ANGLE_DEG_WIRE_LIMIT);
    accel_mg_float[axis] =
        clamp_symmetric(imu_sample.accel_mg[axis], ACCEL_MG_WIRE_LIMIT);
    gyro_mdps[axis] =
        static_cast<int32_t>(lroundf(corrected_gyro_dps[axis] * 1000.0f));
    angle_mdeg[axis] =
        static_cast<int32_t>(lroundf(angle_deg[axis] * 1000.0f));
    accel_mg[axis] =
        static_cast<int32_t>(lroundf(accel_mg_float[axis]));
    previous_corrected_gyro_dps[axis] = corrected_gyro_dps[axis];
  }

  // The JSON "flex" array is always thumb, index, middle, ring, pinky.
  char schema_v2_packet[SCHEMA_V2_PACKET_BYTES];
  const int packet_bytes = snprintf(schema_v2_packet, sizeof(schema_v2_packet),
      "{\"schema_version\":2,\"message_type\":\"sample\",\"boot_id\":%" PRIu32
      ",\"sequence\":%" PRIu32 ",\"timestamp_ms\":%" PRIu32
      ",\"capture_id\":%" PRIu32 ",\"flex\":[%u,%u,%u,%u,%u]"
      ",\"gyro_mdps\":[%" PRId32 ",%" PRId32 ",%" PRId32 "]"
      ",\"angle_mdeg\":[%" PRId32 ",%" PRId32 ",%" PRId32 "]"
      ",\"accel_mg\":[%" PRId32 ",%" PRId32 ",%" PRId32 "]}\n",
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
      angle_mdeg[2],
      accel_mg[0],
      accel_mg[1],
      accel_mg[2]);
  if (packet_bytes < 0 ||
      static_cast<size_t>(packet_bytes) >= sizeof(schema_v2_packet)) {
    return;
  }
  Serial.write(reinterpret_cast<const uint8_t *>(schema_v2_packet),
               static_cast<size_t>(packet_bytes));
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
#if IMU_BACKEND != IMU_BACKEND_NONE
  const uint32_t now = millis();
  if (initialize_imu()) {
    mark_imu_available();
  } else {
    mark_imu_unavailable(now);
  }
#endif
  next_sample_ms = millis();
}

void loop() {
#if IMU_BACKEND != IMU_BACKEND_NONE
  if (imu_ready) {
    process_serial_commands();
  } else {
    discard_serial_input();
  }
#endif
  const uint32_t now = millis();
#if IMU_BACKEND != IMU_BACKEND_NONE
  service_imu_recovery(now);
#endif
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
