#include <Arduino.h>
#include <Wire.h>
#include <inttypes.h>

#ifndef IMU_SDA_PIN
#define IMU_SDA_PIN SDA
#endif

#ifndef IMU_SCL_PIN
#define IMU_SCL_PIN SCL
#endif

constexpr uint8_t LSM6_ADDRESSES[] = {0x6A, 0x6B};
constexpr uint8_t WHO_AM_I_REGISTER = 0x0F;
constexpr uint8_t LSM6DS0_WHO_AM_I = 0x68;
constexpr uint8_t LSM6DSO_WHO_AM_I = 0x6C;
constexpr uint32_t PROBE_PERIOD_MS = 1000;

uint32_t next_probe_ms = 0;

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

const char *variant_for_identity(uint8_t identity) {
  if (identity == LSM6DS0_WHO_AM_I) {
    return "lsm6ds0";
  }
  if (identity == LSM6DSO_WHO_AM_I) {
    return "lsm6dso";
  }
  return nullptr;
}

void emit_match(uint32_t timestamp_ms, uint8_t address, uint8_t identity) {
  if (identity == LSM6DS0_WHO_AM_I) {
    Serial.printf(
        "{\"diagnostic_version\":1,\"probe\":\"lsm6_identity\","
        "\"event\":\"match\",\"timestamp_ms\":%" PRIu32
        ",\"address\":\"0x%02X\",\"register\":\"0x0F\","
        "\"identity\":\"0x%02X\",\"variant\":\"lsm6ds0\"}\n",
        timestamp_ms,
        address,
        identity);
    return;
  }
  Serial.printf(
      "{\"diagnostic_version\":1,\"probe\":\"lsm6_identity\","
      "\"event\":\"match\",\"timestamp_ms\":%" PRIu32
      ",\"address\":\"0x%02X\",\"register\":\"0x0F\","
      "\"identity\":\"0x%02X\",\"variant\":\"lsm6dso\"}\n",
      timestamp_ms,
      address,
      identity);
}

void emit_multiple_matches(uint32_t timestamp_ms, size_t match_count) {
  Serial.printf(
      "{\"diagnostic_version\":1,\"probe\":\"lsm6_identity\","
      "\"event\":\"multiple_matches\",\"timestamp_ms\":%" PRIu32
      ",\"address\":\"0x00\",\"register\":\"0x0F\","
      "\"identity\":-1,\"match_count\":%u}\n",
      timestamp_ms,
      static_cast<unsigned int>(match_count));
}

void emit_unknown_identity(uint32_t timestamp_ms, uint8_t address,
                           uint8_t identity) {
  Serial.printf(
      "{\"diagnostic_version\":1,\"probe\":\"lsm6_identity\","
      "\"event\":\"unknown_identity\",\"timestamp_ms\":%" PRIu32
      ",\"address\":\"0x%02X\",\"register\":\"0x0F\","
      "\"identity\":\"0x%02X\",\"match_count\":0}\n",
      timestamp_ms,
      address,
      identity);
}

void emit_no_match(uint32_t timestamp_ms) {
  Serial.printf(
      "{\"diagnostic_version\":1,\"probe\":\"lsm6_identity\","
      "\"event\":\"no_match\",\"timestamp_ms\":%" PRIu32
      ",\"address\":\"0x00\",\"register\":\"0x0F\","
      "\"identity\":-1,\"match_count\":0}\n",
      timestamp_ms);
}

void probe_identities(uint32_t timestamp_ms) {
  size_t match_count = 0;
  size_t unknown_count = 0;
  uint8_t matched_address = 0;
  uint8_t matched_identity = 0;
  uint8_t unknown_address = 0;
  uint8_t unknown_identity = 0;

  for (const uint8_t address : LSM6_ADDRESSES) {
    uint8_t identity = 0;
    if (!read_register(address, WHO_AM_I_REGISTER, &identity)) {
      continue;
    }

    if (variant_for_identity(identity) == nullptr) {
      unknown_count += 1;
      unknown_address = address;
      unknown_identity = identity;
      continue;
    }

    match_count += 1;
    matched_address = address;
    matched_identity = identity;
  }

  if (match_count > 1) {
    emit_multiple_matches(timestamp_ms, match_count);
    return;
  }
  if (unknown_count > 0) {
    emit_unknown_identity(timestamp_ms, unknown_address, unknown_identity);
    return;
  }
  if (match_count == 1 && unknown_count == 0) {
    emit_match(timestamp_ms, matched_address, matched_identity);
    return;
  }
  emit_no_match(timestamp_ms);
}

void setup() {
  Serial.begin(115200);
  Wire.begin(IMU_SDA_PIN, IMU_SCL_PIN);
  Wire.setClock(100000);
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
  probe_identities(now);
  yield();
}
