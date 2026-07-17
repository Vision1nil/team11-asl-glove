#pragma once

// Copy this file to config.h only after the exact ESP32 board and wiring are known.
// Every selected GPIO must be unique and verified as ADC1-capable for that board.
#ifndef ENABLE_MPU6050
#define ENABLE_MPU6050 0
#endif

#ifndef MPU6050_I2C_ADDRESS
#define MPU6050_I2C_ADDRESS 0x68
#endif

#define FLEX_PIN_THUMB -1
#define FLEX_PIN_INDEX -1
#define FLEX_PIN_MIDDLE -1
#define FLEX_PIN_RING -1
#define FLEX_PIN_PINKY -1
