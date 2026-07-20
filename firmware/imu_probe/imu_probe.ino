#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Arduino.h>
#include <Wire.h>
#include <esp_timer.h>
#include <inttypes.h>

constexpr uint8_t MPU6050_ADDRESSES[] = {0x68, 0x69};
constexpr uint8_t WHO_AM_I_REGISTER = 0x75;
constexpr uint8_t EXPECTED_WHO_AM_I = 0x68;
constexpr uint8_t SENSOR_FRAME_REGISTER = 0x3B;
constexpr size_t SENSOR_FRAME_BYTES = 14;
constexpr float ACCEL_LSB_PER_G = 8192.0f;
constexpr float GYRO_LSB_PER_DEGREE_PER_SECOND = 65.5f;
constexpr int64_t SAMPLE_PERIOD_US = 100000;
constexpr int64_t DISCOVERY_PERIOD_US = 1000000;

enum class ProbeState : uint8_t {
  kDiscovering,
  kSampling,
};

Adafruit_MPU6050 imu;
ProbeState probe_state = ProbeState::kDiscovering;
uint8_t active_address = 0;
uint8_t active_who_am_i = 0;
uint32_t sequence = 0;
int64_t next_action_us = 0;

bool address_acknowledges(uint8_t address) {
  Wire.beginTransmission(address);
  return Wire.endTransmission() == 0;
}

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

void emit_error(int64_t timestamp_us, const char *code, uint8_t address,
                int16_t who_am_i) {
  Serial.printf(
      "{\"diagnostic_version\":1,\"probe\":\"mpu6050\",\"event\":\"error\","
      "\"timestamp_us\":%" PRId64 ",\"code\":\"%s\",\"address\":%u,"
      "\"who_am_i\":%d}\n",
      timestamp_us,
      code,
      address,
      who_am_i);
}

void emit_ready(int64_t timestamp_us) {
  Serial.printf(
      "{\"diagnostic_version\":1,\"probe\":\"mpu6050\",\"event\":\"ready\","
      "\"timestamp_us\":%" PRId64 ",\"address\":%u,\"who_am_i\":%u,"
      "\"accel_range_g\":4,\"gyro_range_dps\":500,\"bandwidth_hz\":21,"
      "\"sample_rate_divisor\":9}\n",
      timestamp_us,
      active_address,
      active_who_am_i);
}

bool discover_sensor(int64_t timestamp_us) {
  bool address_found = false;

  for (const uint8_t address : MPU6050_ADDRESSES) {
    if (!address_acknowledges(address)) {
      continue;
    }
    address_found = true;

    uint8_t who_am_i = 0;
    if (!read_register(address, WHO_AM_I_REGISTER, &who_am_i)) {
      emit_error(timestamp_us, "who_am_i_read_failed", address, -1);
      continue;
    }
    if (who_am_i != EXPECTED_WHO_AM_I) {
      emit_error(timestamp_us, "unexpected_who_am_i", address, who_am_i);
      continue;
    }
    if (!imu.begin(address, &Wire)) {
      emit_error(timestamp_us, "imu_begin_failed", address, who_am_i);
      continue;
    }

    imu.setAccelerometerRange(MPU6050_RANGE_4_G);
    imu.setGyroRange(MPU6050_RANGE_500_DEG);
    imu.setFilterBandwidth(MPU6050_BAND_21_HZ);
    imu.setSampleRateDivisor(9);

    active_address = address;
    active_who_am_i = who_am_i;
    sequence = 0;
    emit_ready(timestamp_us);
    return true;
  }

  if (!address_found) {
    emit_error(timestamp_us, "device_not_found", 0, -1);
  }
  return false;
}

bool emit_sample(int64_t timestamp_us) {
  uint8_t frame[SENSOR_FRAME_BYTES];
  if (!read_sensor_frame(active_address, frame)) {
    emit_error(timestamp_us, "imu_read_failed", active_address, active_who_am_i);
    return false;
  }

  const int16_t accel_x_raw = decode_signed_axis(frame, 0);
  const int16_t accel_y_raw = decode_signed_axis(frame, 2);
  const int16_t accel_z_raw = decode_signed_axis(frame, 4);
  const int16_t gyro_x_raw = decode_signed_axis(frame, 8);
  const int16_t gyro_y_raw = decode_signed_axis(frame, 10);
  const int16_t gyro_z_raw = decode_signed_axis(frame, 12);

  const float accel_x_m_s2 =
      static_cast<float>(accel_x_raw) * SENSORS_GRAVITY_STANDARD / ACCEL_LSB_PER_G;
  const float accel_y_m_s2 =
      static_cast<float>(accel_y_raw) * SENSORS_GRAVITY_STANDARD / ACCEL_LSB_PER_G;
  const float accel_z_m_s2 =
      static_cast<float>(accel_z_raw) * SENSORS_GRAVITY_STANDARD / ACCEL_LSB_PER_G;
  const float gyro_x_rad_s =
      static_cast<float>(gyro_x_raw) * DEG_TO_RAD / GYRO_LSB_PER_DEGREE_PER_SECOND;
  const float gyro_y_rad_s =
      static_cast<float>(gyro_y_raw) * DEG_TO_RAD / GYRO_LSB_PER_DEGREE_PER_SECOND;
  const float gyro_z_rad_s =
      static_cast<float>(gyro_z_raw) * DEG_TO_RAD / GYRO_LSB_PER_DEGREE_PER_SECOND;

  Serial.printf(
      "{\"diagnostic_version\":1,\"probe\":\"mpu6050\",\"event\":\"sample\","
      "\"sequence\":%" PRIu32 ",\"timestamp_us\":%" PRId64
      ",\"address\":%u,\"who_am_i\":%u,"
      "\"accel_m_s2\":{\"x\":%.6f,\"y\":%.6f,\"z\":%.6f},"
      "\"gyro_rad_s\":{\"x\":%.6f,\"y\":%.6f,\"z\":%.6f}}\n",
      sequence,
      timestamp_us,
      active_address,
      active_who_am_i,
      accel_x_m_s2,
      accel_y_m_s2,
      accel_z_m_s2,
      gyro_x_rad_s,
      gyro_y_rad_s,
      gyro_z_rad_s);
  sequence += 1;
  return true;
}

void setup() {
  Serial.begin(115200);
  Wire.begin(SDA, SCL);
  Wire.setClock(100000);
  next_action_us = esp_timer_get_time();
}

void loop() {
  const int64_t now_us = esp_timer_get_time();
  if (now_us < next_action_us) {
    yield();
    return;
  }

  if (probe_state == ProbeState::kDiscovering) {
    if (discover_sensor(now_us)) {
      probe_state = ProbeState::kSampling;
      next_action_us = now_us + SAMPLE_PERIOD_US;
    } else {
      next_action_us = now_us + DISCOVERY_PERIOD_US;
    }
    yield();
    return;
  }

  if (!emit_sample(now_us)) {
    probe_state = ProbeState::kDiscovering;
    next_action_us = now_us + DISCOVERY_PERIOD_US;
    yield();
    return;
  }

  next_action_us += SAMPLE_PERIOD_US;
  if (now_us >= next_action_us) {
    next_action_us = now_us + SAMPLE_PERIOD_US;
  }
  yield();
}
