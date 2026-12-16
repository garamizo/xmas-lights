// Host driver for Arduino/common/alexa.h with stubs in alexa_stubs/. Usage: alexa_host <scenario>; the process
// prints key=value lines the pytest parses. Statics in alexa.h are per process, so one scenario per run.
#include <stdio.h>
#include <string.h>
#include "../Arduino/common/alexa.h"
#include "../Arduino/music_layered/led_gate.h"
#include "../Arduino/music_layered/power_store.h"

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fputc('\n', stderr); return 1; } } while (0)

static void fire(int kind, int v) {  // 0 power, 1 brightness, 2 adjust
  bool b = v != 0;
  if (kind == 0) stub.on_power("", b);
  else if (kind == 1) stub.on_brightness("", v);
  else stub.on_adjust("", v);
}

static int n_cb = 0;
static void observe(AlexaCb what, uint32_t packed, bool in_window) {  // prints cb<i>=<what>,<power>,<level>,<win>
  static const char *names[] = {"power", "level", "connected", "disconnected", "blocked_on"};
  printf("cb%d=%s,%d,%d,%d\n", n_cb++, names[(int)what], alexa_power_of(packed) ? 1 : 0, alexa_level_of(packed),
         in_window ? 1 : 0);
}

struct FakePrefs {
  int value = -1, writes = 0;
  bool fail = false;
  uint8_t getUChar(const char *key, uint8_t fallback) {
    return !strcmp(key, "power") && value >= 0 ? value : fallback;
  }
  size_t putUChar(const char *key, uint8_t power) {
    ++writes;
    if (fail || strcmp(key, "power")) return 0;
    value = power;
    return 1;
  }
};

static void connect_and_wait() {
  stub.on_connected();
  sim_now_us += 5000000;
}

// The sketch's dark boot, simulated in 10 ms steps: the observer keeps the first connect and power times (as
// the sketch does), the brightness is min(ramp 0 -> 64 over 3 s, Alexa's).
struct Step { int ms; int kind; int v; };  // kind 0 power, 1 brightness, 2 adjust, 3 connect, 4 disconnect
static int64_t first_connect_us = -1, first_power_us = -1;
static void sim_observe(AlexaCb what, uint32_t, bool) {
  if (what == AlexaCb::kConnected && first_connect_us < 0) first_connect_us = sim_now_us;
  if ((what == AlexaCb::kPower || what == AlexaCb::kBlockedOn) && first_power_us < 0) first_power_us = sim_now_us;
}
static int simulate(const Step *steps, int n_steps, const int *print_ms, const char *const *labels, int n_print,
                    int end_ms) {
  alexa_set_observer(sim_observe);
  if (!alexa_begin_sinric(64, 8192, true)) return 1;
  gate::LedGate g;
  int64_t ramp_start_us = -1;
  for (int ms = 0; ms <= end_ms; ms += 10) {
    sim_now_us = (int64_t)ms * 1000;
    for (int i = 0; i < n_steps; i++)
      if (steps[i].ms == ms) {
        if (steps[i].kind == 3) stub.on_connected();
        else if (steps[i].kind == 4) stub.on_disconnected();
        else fire(steps[i].kind, steps[i].v);
      }
    const gate::Inputs in{sim_now_us, true, first_connect_us, first_power_us};
    if (g.step(in)) ramp_start_us = sim_now_us;
    int ramp = 0;
    if (ramp_start_us >= 0) {
      const int64_t dt = sim_now_us - ramp_start_us;
      ramp = dt >= 3000000 ? 64 : (int)((64 * dt + 1500000) / 3000000);
    }
    const int bright = ramp < alexa_brightness() ? ramp : alexa_brightness();
    for (int i = 0; i < n_print; i++)
      if (print_ms[i] == ms) printf("bright_at_%s=%d\n", labels[i], bright);
  }
  return 0;
}
#define SIM(steps, prints, labels, end) \
  simulate(steps, sizeof steps / sizeof *steps, prints, labels, sizeof prints / sizeof *prints, end)

int main(int argc, char **argv) {
  CHECK(argc == 2, "usage: alexa_host <scenario>");
  const char *s = argv[1];
  if (!strcmp(s, "state_only")) {
    CHECK(alexa_begin_sinric(64, 8192, true), "begin_sinric returned false");
    connect_and_wait();
    fire(0, 0);
    printf("b0=%d\n", alexa_brightness());
    fire(1, 40);
    printf("b1=%d\n", alexa_brightness());
    fire(2, 10);
    printf("b2=%d\n", alexa_brightness());
    fire(0, 1);
    printf("b3=%d\n", alexa_brightness());
    printf("fastled_calls=%d\n", stub.fastled_set_brightness);
    printf("stack=%u core=%d prio=%d\n", stub.task_stack, stub.task_core, stub.task_priority);
    CHECK(alexa_task() != nullptr, "no task handle");
  } else if (!strcmp(s, "legacy")) {
    alexa_begin(255);
    fire(1, 40);
    printf("fastled=%d\nwifi_begin=%d\nstack=%u\n", stub.last_fastled_brightness, stub.wifi_begin, stub.task_stack);
  } else if (!strcmp(s, "no_wifi")) {
    CHECK(alexa_begin_sinric(255, 16384, false), "begin_sinric returned false");
    printf("wifi_begin=%d\nserial_begin=%d\n", stub.wifi_begin, stub.serial_begin);
  } else if (!strcmp(s, "task_failure")) {
    stub.task_create_fails = true;
    bool ok = alexa_begin_sinric(255, 16384, true);
    printf("ok=%d\nhandle_null=%d\n", ok, alexa_task() == nullptr);
  } else if (!strcmp(s, "levels")) {  // legacy semantics: 0 turns off, turn-on after 0 gives 100, adjust clamps
    CHECK(alexa_begin_sinric(100, 8192, true), "begin");
    connect_and_wait();
    fire(1, 0);
    printf("a=%d\n", alexa_brightness());
    fire(0, 1);
    printf("b=%d\n", alexa_brightness());
    fire(2, 50);
    printf("c=%d\n", alexa_brightness());
    fire(2, -500);
    printf("d=%d\n", alexa_brightness());
  } else if (!strcmp(s, "restore_off_then_level")) {  // no window call: it starts open
    alexa_set_observer(observe);
    CHECK(alexa_begin_sinric(100, 8192, true), "begin");
    fire(0, 0);
    fire(1, 80);
    printf("bright=%d\n", alexa_brightness());
  } else if (!strcmp(s, "restore_level_then_off")) {
    CHECK(alexa_begin_sinric(100, 8192, true), "begin");
    fire(1, 80);
    fire(0, 0);
    printf("bright=%d\n", alexa_brightness());
  } else if (!strcmp(s, "restore_level_then_on")) {
    CHECK(alexa_begin_sinric(100, 8192, true), "begin");
    fire(1, 80);
    fire(0, 1);
    printf("bright=%d\n", alexa_brightness());
  } else if (!strcmp(s, "window_closed")) {
    alexa_set_observer(observe);
    CHECK(alexa_begin_sinric(100, 8192, true), "begin");
    connect_and_wait();
    fire(0, 0);
    fire(1, 50);
    printf("bright=%d\n", alexa_brightness());
  } else if (!strcmp(s, "window_timing")) {
    CHECK(alexa_begin_sinric(100, 8192, true), "begin");
    sim_now_us = 70000000;
    printf("offline=%d\n", alexa_in_window());
    stub.on_connected();
    sim_now_us += 2000000;
    printf("early=%d\n", alexa_in_window());
    sim_now_us += 4000000;
    printf("late=%d\n", alexa_in_window());
  } else if (!strcmp(s, "connects")) {
    alexa_set_observer(observe);
    CHECK(alexa_begin_sinric(100, 8192, true), "begin");
    CHECK(stub.on_connected && stub.on_disconnected, "no connect callbacks");
    stub.on_connected();
    stub.on_disconnected();
    stub.on_connected();
  } else if (!strcmp(s, "legacy_window")) {  // the window is open, but alexa_begin is not state-only
    alexa_begin(255);
    fire(0, 0);
    fire(1, 40);
    printf("fastled=%d\n", stub.last_fastled_brightness);
  } else if (!strcmp(s, "combo_off_level_early")) {  // restored off + level 80 before the first gate step
    const Step st[] = {{0, 0, 0}, {0, 1, 80}, {2000, 3, 0}};
    const int pr[] = {3000, 10000};
    const char *lb[] = {"3", "10"};
    CHECK(!SIM(st, pr, lb, 10000), "sim");
  } else if (!strcmp(s, "combo_on")) {
    const Step st[] = {{2000, 3, 0}, {2100, 1, 50}, {2200, 0, 1}};
    const int pr[] = {2200, 6000};
    const char *lb[] = {"2.2", "6"};
    CHECK(!SIM(st, pr, lb, 7000), "sim");
  } else if (!strcmp(s, "combo_no_state_late_off")) {
    const Step st[] = {{2000, 3, 0}, {9000, 0, 0}};
    const int pr[] = {8000, 9100};
    const char *lb[] = {"8", "9.1"};
    CHECK(!SIM(st, pr, lb, 10000), "sim");
  } else if (!strcmp(s, "combo_offline_restore")) {
    const Step st[] = {{75000, 3, 0}, {75500, 0, 0}, {75500, 1, 80}};
    const int pr[] = {65000, 76000, 90000};
    const char *lb[] = {"65", "76", "90"};
    CHECK(!SIM(st, pr, lb, 90000), "sim");
  } else if (!strcmp(s, "store")) {
    FakePrefs prefs;
    PowerStore store;
    using R = PowerStore::Result;
    int out;
    CHECK(store.load(prefs) == -1 && store.flush(prefs, 0, out) == R::kIdle, "uninitialized");
    store.request(false);
    CHECK(store.flush(prefs, 1, out) == R::kSaved && prefs.value == 0, "initial off");
    PowerStore reboot;
    CHECK(reboot.load(prefs) == 0, "lost off");
    reboot.request(false);
    CHECK(reboot.flush(prefs, 2, out) == R::kIdle && prefs.writes == 1, "rewrote unchanged off");
    reboot.request(true);
    CHECK(reboot.flush(prefs, 3, out) == R::kSaved && prefs.value == 1, "on");
    reboot.request(true);
    CHECK(reboot.flush(prefs, 4, out) == R::kIdle && prefs.writes == 2, "rewrote unchanged on");
    PowerStore again;
    CHECK(again.load(prefs) == 1, "lost on");
    prefs.fail = true;
    again.request(false);
    CHECK(again.flush(prefs, 5, out) == R::kFailed && prefs.value == 1, "failed write");
    prefs.fail = false;
    CHECK(again.flush(prefs, 6, out) == R::kIdle && prefs.writes == 3, "retry storm");
    CHECK(again.flush(prefs, 5000005, out) == R::kSaved && prefs.value == 0, "retry");
    prefs.value = 3;
    CHECK(again.load(prefs) == -1, "corrupt key");
    printf("writes=%d\n", prefs.writes);
  } else if (!strcmp(s, "saved_off")) {
    FakePrefs prefs{0};
    PowerStore store;
    alexa_init_power(store.load(prefs) != 0);
    alexa_set_observer(observe);
    CHECK(alexa_begin_sinric(64, 8192, true), "begin");
    stub.on_connected();
    fire(1, 20);
    fire(0, 1);
    printf("blocked=%d\n", alexa_brightness());
    sim_now_us = 5000000;
    fire(0, 1);
    printf("live=%d\n", alexa_brightness());
  } else if (!strcmp(s, "saved_off_offline")) {
    alexa_init_power(false);
    const Step st[] = {{75000, 3, 0}, {78000, 0, 1}, {78030, 1, 20}, {80000, 1, 50}};
    const int pr[] = {65000, 79000, 80000};
    const char *lb[] = {"65", "79", "80"};
    CHECK(!SIM(st, pr, lb, 80000), "sim");
  } else if (!strcmp(s, "saved_off_no_state")) {
    alexa_init_power(false);
    const Step st[] = {{2000, 3, 0}, {11000, 0, 1}};
    const int pr[] = {10000, 11000};
    const char *lb[] = {"10", "11"};
    CHECK(!SIM(st, pr, lb, 11000), "sim");
  } else if (!strcmp(s, "overnight")) {
    CHECK(alexa_begin_sinric(64, 8192, true), "begin");
    connect_and_wait();
    fire(1, 20);
    fire(0, 0);
    // Dec 16, boot 700. The second reconnect brought ON 3518 ms after link-up.
    stub.on_disconnected();
    sim_now_us = 17518264000LL;
    stub.on_connected();
    sim_now_us += 3638000;
    fire(0, 0);
    sim_now_us += 33000;
    fire(1, 20);
    printf("first=%d\n", alexa_brightness());
    stub.on_disconnected();
    sim_now_us = 28397594000LL;
    stub.on_connected();
    sim_now_us += 3518000;
    bool on = true;
    stub.on_power("", on);
    printf("reply=%d second=%d\n", on, alexa_brightness());
    sim_now_us += 32000;
    fire(1, 20);
    printf("level=%d\n", alexa_brightness());
    sim_now_us += 1450000;
    fire(0, 1);
    printf("live=%d\n", alexa_brightness());
  } else if (!strcmp(s, "combo_reconnect")) {
    // Already off. Sinric reconnects and replays off, then 100% brightness 30 ms later.
    const Step st[] = {{0, 3, 0}, {6000, 0, 0}, {9000, 4, 0}, {10000, 3, 0},
                       {13730, 0, 0}, {13760, 1, 100}, {15000, 1, 50}};
    const int pr[] = {9000, 13760, 14990, 15000};
    const char *lb[] = {"9", "13.76", "14.99", "15"};
    CHECK(!SIM(st, pr, lb, 15000), "sim");
  } else if (!strcmp(s, "combo_reconnect_early")) {
    // Level arrives before the next frame. Another reconnect renews protection, even for adjustments.
    const Step st[] = {{0, 3, 0}, {6000, 0, 0}, {9000, 4, 0}, {10000, 3, 0}, {10000, 1, 80},
                       {10030, 0, 0}, {12000, 4, 0}, {13000, 3, 0}, {16000, 2, -30}, {16010, 0, 1}, {18000, 0, 1}};
    const int pr[] = {10000, 16000, 16010, 18000};
    const char *lb[] = {"10", "16", "16.01", "18"};
    CHECK(!SIM(st, pr, lb, 18000), "sim");
  } else if (!strcmp(s, "combo_edge")) {  // window closes 5 s after the 2 s connect
    const Step st[] = {{2000, 3, 0}, {2100, 0, 0}, {6900, 1, 80}, {7100, 1, 80}};
    const int pr[] = {7000, 7200};
    const char *lb[] = {"7.0", "7.2"};
    CHECK(!SIM(st, pr, lb, 8000), "sim");
  } else {
    CHECK(false, "unknown scenario %s", s);
  }
  return 0;
}
