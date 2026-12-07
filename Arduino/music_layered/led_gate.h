// The dark boot: the LEDs stay dark from power-up until the tree's on/off state is known (spec
// docs/superpowers/specs/2026-12-06-tree-telemetry-design.md). Pure (no Arduino includes), host-tested by
// tests/test_telemetry.py and, with alexa.h's restore window, by tests/test_alexa.py.
//
// Decision, once, in this order:
//   no_alexa  Alexa is not running (NO_ALEXA, its task failed, or the boot allocation failed): on at once;
//   restored  Sinric Pro's restore delivered a power callback: Alexa's state decides (off stays dark);
//   no_state  Sinric connected but no power callback within 5 s: on;
//   offline   not decided 60 s after boot (no WiFi or no Sinric): on, since Alexa cannot turn it on offline.
// The firmware starts its 0 -> level ramp at the decision and caps the brightness with Alexa's level, so a
// late "off" still turns the tree off.
#pragma once
#include <stdint.h>

namespace gate {

enum class Why : uint8_t { kWaiting, kRestored, kNoState, kOffline, kNoAlexa };

inline const char* why_name(Why w) {
  switch (w) {
    case Why::kRestored: return "restored";
    case Why::kNoState: return "no_state";
    case Why::kOffline: return "offline";
    case Why::kNoAlexa: return "no_alexa";
    default: return "waiting";
  }
}

constexpr int64_t kNoStateUs = 5000000;   // after the first Sinric connect
constexpr int64_t kOfflineUs = 60000000;  // after boot

struct Inputs {
  int64_t now_us;
  bool alexa;            // Alexa (Sinric Pro) is running
  int64_t connected_us;  // the first Sinric connect, -1 not yet
  int64_t power_us;      // the first power callback, -1 not yet
};

struct LedGate {
  Why why = Why::kWaiting;
  int64_t decided_us = -1;

  // True exactly once, on the step that decides.
  bool step(const Inputs& in) {
    if (why != Why::kWaiting) return false;
    if (!in.alexa) why = Why::kNoAlexa;
    else if (in.power_us >= 0) why = Why::kRestored;
    else if (in.connected_us >= 0 && in.now_us - in.connected_us >= kNoStateUs) why = Why::kNoState;
    else if (in.now_us >= kOfflineUs) why = Why::kOffline;
    else return false;
    decided_us = in.now_us;
    return true;
  }
};

// alexa.h's restore window: open from boot until 5 s after the first Sinric connect, whatever was decided, so a
// restored brightness that follows a restored power still only sets the level.
inline bool restore_window_open(const Inputs& in) {
  return in.alexa && (in.connected_us < 0 || in.now_us - in.connected_us < kNoStateUs);
}

}  // namespace gate
