#pragma once
#include "FastLED.h"
struct SinricProLight {
  void onPowerState(bool (*f)(const String &, bool &)) { stub.on_power = f; }
  void onBrightness(bool (*f)(const String &, int &)) { stub.on_brightness = f; }
  void onAdjustBrightness(bool (*f)(const String &, int &)) { stub.on_adjust = f; }
};
