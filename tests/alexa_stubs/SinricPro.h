#pragma once
#include "FastLED.h"
#include "SinricProLight.h"
#include "FastLED.h"
#include "freertos.h"
struct SinricProStub {
  SinricProLight light;
  SinricProLight &operator[](const char *) { return light; }
  void onConnected(void (*f)()) { stub.on_connected = f; }
  void onDisconnected(void (*f)()) { stub.on_disconnected = f; }
  void restoreDeviceStates(bool) {}
  void begin(const char *, const char *) {}
  void handle() {}
};
inline SinricProStub SinricPro;
