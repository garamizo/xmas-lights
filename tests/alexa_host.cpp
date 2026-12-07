// Host driver for Arduino/common/alexa.h with stubs in alexa_stubs/. Usage: alexa_host <scenario>; the process
// prints key=value lines the pytest parses. Statics in alexa.h are per process, so one scenario per run.
#include <stdio.h>
#include <string.h>
#include "../Arduino/common/alexa.h"

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fputc('\n', stderr); return 1; } } while (0)

static void fire(int kind, int v) {  // 0 power, 1 brightness, 2 adjust
  bool b = v != 0;
  if (kind == 0) stub.on_power("", b);
  else if (kind == 1) stub.on_brightness("", v);
  else stub.on_adjust("", v);
}

static int n_cb = 0;
static void observe(AlexaCb what, uint32_t packed, bool in_window) {  // prints cb<i>=<what>,<power>,<level>,<win>
  static const char *names[] = {"power", "level", "connected", "disconnected"};
  printf("cb%d=%s,%d,%d,%d\n", n_cb++, names[(int)what], alexa_power_of(packed) ? 1 : 0, alexa_level_of(packed),
         in_window ? 1 : 0);
}

int main(int argc, char **argv) {
  CHECK(argc == 2, "usage: alexa_host <scenario>");
  const char *s = argv[1];
  if (!strcmp(s, "state_only")) {
    CHECK(alexa_begin_sinric(64, 8192, true), "begin_sinric returned false");
    alexa_restore_window(false);  // live commands (the restore window starts open)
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
    alexa_restore_window(false);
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
    fire(0, 0);
    alexa_restore_window(false);
    fire(1, 50);
    printf("bright=%d\n", alexa_brightness());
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
  } else {
    CHECK(false, "unknown scenario %s", s);
  }
  return 0;
}
