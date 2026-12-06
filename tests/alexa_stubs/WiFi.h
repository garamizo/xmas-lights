#pragma once
#include "stub_state.h"
struct WiFiStub {
  void setSleep(bool) {}
  void setAutoReconnect(bool) {}
  void begin(const char *, const char *) { stub.wifi_begin++; }
};
inline WiFiStub WiFi;
