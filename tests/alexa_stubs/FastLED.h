// Host stub: the Arduino pieces alexa.h uses (map, constrain, String, Serial, delay, FastLED.setBrightness).
#pragma once
#include <stdint.h>
#include <string>
#include "stub_state.h"

using String = std::string;
inline long map(long x, long in_min, long in_max, long out_min, long out_max) {
  return (x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min;
}
template <class T> T constrain(T x, T lo, T hi) { return x < lo ? lo : x > hi ? hi : x; }
inline void delay(unsigned) {}

struct SerialStub {
  void begin(unsigned) { stub.serial_begin++; }
  void println(const char *) {}
};
inline SerialStub Serial;

struct FastLEDStub {
  void setBrightness(uint8_t b) { stub.fastled_set_brightness++; stub.last_fastled_brightness = b; }
};
inline FastLEDStub FastLED;
