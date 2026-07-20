#pragma once

// Copy this file to config.h only after the exact ESP32 board and wiring are known.
// Every selected GPIO must be unique and verified as ADC1-capable for that board.
#define IMU_BACKEND_NONE 0
#define IMU_BACKEND_MPU6050 1
#define IMU_BACKEND_LSM6DS0 2
#define IMU_BACKEND_LSM6DSO 3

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

#ifndef MPU6050_I2C_ADDRESS
#define MPU6050_I2C_ADDRESS 0x68
#endif

#ifndef IMU_SDA_PIN
#define IMU_SDA_PIN -1
#endif

#ifndef IMU_SCL_PIN
#define IMU_SCL_PIN -1
#endif

#ifndef IMU_I2C_ADDRESS
#define IMU_I2C_ADDRESS 0x6A
#endif

#define FLEX_PIN_THUMB -1
#define FLEX_PIN_INDEX -1
#define FLEX_PIN_MIDDLE -1
#define FLEX_PIN_RING -1
#define FLEX_PIN_PINKY -1
