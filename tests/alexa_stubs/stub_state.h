// Call records shared by the host stubs of Arduino/common/alexa.h.
#pragma once
#include <functional>
#include <string>

struct StubState {
  int fastled_set_brightness = 0, last_fastled_brightness = -1;
  int wifi_begin = 0, serial_begin = 0;
  bool task_create_fails = false;
  int task_core = -1, task_priority = -1;
  unsigned task_stack = 0;
  std::function<bool(const std::string &, bool &)> on_power;
  std::function<bool(const std::string &, int &)> on_brightness, on_adjust;
  void (*on_connected)() = nullptr, (*on_disconnected)() = nullptr;
};
inline StubState stub;
