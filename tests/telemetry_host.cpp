// Host driver for Arduino/music_layered/led_gate.h and telemetry.h. Usage: telemetry_host <scenario>; prints
// key=value lines the pytest parses (spaces inside a value printed as ~).
#include <stdio.h>
#include <string.h>

#include "led_gate.h"

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fputc('\n', stderr); return 1; } } while (0)

// Steps a gate every 10 ms over [0, end_ms]; connect/power at the given ms (-1: never). Prints the decision and
// whether the restore window is open at the `win_at` times.
static int run_gate(bool alexa, int64_t connect_ms, int64_t power_ms, int64_t end_ms, const int* win_at, int n_win,
                    const char* const* win_keys) {
  gate::LedGate g;
  int decisions = 0;
  for (int64_t ms = 0; ms <= end_ms; ms += 10) {
    gate::Inputs in{ms * 1000, alexa, connect_ms >= 0 && ms >= connect_ms ? connect_ms * 1000 : -1,
                    power_ms >= 0 && ms >= power_ms ? power_ms * 1000 : -1};
    if (g.step(in)) decisions++;
    for (int i = 0; i < n_win; i++)
      if (ms == win_at[i]) printf("%s=%d\n", win_keys[i], gate::restore_window_open(in) ? 1 : 0);
  }
  return decisions;
}

int main(int argc, char** argv) {
  CHECK(argc == 2, "usage: telemetry_host <scenario>");
  const char* s = argv[1];
  if (!strcmp(s, "gate_restored")) {
    const int at[] = {4000, 8000};
    const char* keys[] = {"window_at_4s", "window_at_8s"};
    gate::LedGate g;
    run_gate(true, 2000, 2300, 10000, at, 2, keys);
    for (int64_t ms = 0; ms <= 10000; ms += 10)
      if (g.step({ms * 1000, true, ms >= 2000 ? 2000000 : -1, ms >= 2300 ? 2300000 : -1})) break;
    printf("why=%s\ndecided_ms=%lld\n", gate::why_name(g.why), (long long)(g.decided_us / 1000));
  } else if (!strcmp(s, "gate_no_state")) {
    gate::LedGate g;
    for (int64_t ms = 0; ms <= 10000; ms += 10) g.step({ms * 1000, true, ms >= 2000 ? 2000000 : -1, -1});
    printf("why=%s\ndecided_ms=%lld\n", gate::why_name(g.why), (long long)(g.decided_us / 1000));
  } else if (!strcmp(s, "gate_offline")) {
    gate::LedGate g;
    for (int64_t ms = 0; ms <= 70000; ms += 10) {
      const gate::Inputs in{ms * 1000, true, -1, -1};
      g.step(in);
      if (ms == 70000) printf("window_at_70s=%d\n", gate::restore_window_open(in) ? 1 : 0);
    }
    printf("why=%s\ndecided_ms=%lld\n", gate::why_name(g.why), (long long)(g.decided_us / 1000));
  } else if (!strcmp(s, "gate_no_alexa")) {
    gate::LedGate g;
    for (int64_t ms = 0; ms <= 1000; ms += 10) g.step({ms * 1000, false, -1, -1});
    printf("why=%s\ndecided_ms=%lld\n", gate::why_name(g.why), (long long)(g.decided_us / 1000));
  } else if (!strcmp(s, "gate_once")) {
    printf("decisions=%d\n", run_gate(true, 2000, 9000, 80000, nullptr, 0, nullptr));
  } else {
    CHECK(false, "unknown scenario %s", s);
  }
  return 0;
}
