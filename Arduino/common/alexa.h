// Alexa (Sinric Pro) on/off and brightness for the tree firmware (music_layered uses the state-only mode below;
// alexa_begin's own-WiFi mode is kept for a simpler firmware).
// Call alexa_begin(max) after FastLED.addLeds. Starts on at `max`; Alexa's 100 % is `max`. WiFi connects
// in the background and Sinric Pro runs in its own task on core 0, so the patterns run without a network.
// The callbacks only set FastLED's brightness (one byte); loop() keeps drawing and showing on core 1.
// State-only mode (alexa_begin_sinric(.., true)) leaves FastLED alone: the firmware owns WiFi and the LED
// brightness and reads alexa_brightness() (power + level, one atomic word) in its draw loop.
// In state-only mode the restore window starts open and reopens for 5 s on every Sinric connection.
// Sinric Pro sends the stored power and brightness as two ordinary requests in either order.
// While the window is open, brightness and adjust requests set the level only. OFF always wins over
// a replayed ON, including an OFF loaded from NVS before the task starts. Live ON requests in these
// five seconds also need to be repeated. An optional observer (alexa_set_observer) runs inside each
// callback on the Sinric task with the resulting state and whether the window was open.
#pragma once
#include <atomic>
#include <esp_timer.h>
#include <FastLED.h>
#include <WiFi.h>
#include "SinricPro.h"
#include "SinricProLight.h"
#include "credentials.h"  // WIFI_SSID, WIFI_PASS, APP_KEY, APP_SECRET, LIGHT_ID; template credentials.example.h

// Packed state: bit 8 = power, bits 0..7 = level (Alexa brightness 0..100). Written by the Sinric task (core 0),
// read by the draw loop (core 1).
static std::atomic<uint32_t> alexa_state{(1u << 8) | 100u};
static uint8_t alexa_max = 255;
static bool alexa_state_only = false;
static TaskHandle_t alexa_task_handle = nullptr;
static std::atomic<bool> alexa_link{false};  // Sinric Pro connected (set by its task, read by the stats line)
// Only the Sinric task accesses the window. A restore can arrive before the next draw loop iteration.
static constexpr int64_t kAlexaRestoreUs = 5000000;
static int64_t alexa_last_connect_us = -1;

enum class AlexaCb : uint8_t { kPower, kLevel, kConnected, kDisconnected, kBlockedOn };
using AlexaObserver = void (*)(AlexaCb what, uint32_t packed_state, bool in_window);
static std::atomic<AlexaObserver> alexa_observer{nullptr};

static void alexa_set_observer(AlexaObserver f) { alexa_observer = f; }

static uint32_t alexa_pack(bool power, int level) { return (power ? 1u << 8 : 0u) | (uint32_t)level; }
static bool alexa_power_of(uint32_t s) { return s & (1u << 8); }
static int alexa_level_of(uint32_t s) { return s & 0xFF; }

// Called in setup before the Sinric task can deliver any commands.
static void alexa_init_power(bool power) { alexa_state = alexa_pack(power, 100); }

static uint8_t alexa_brightness() {
  uint32_t s = alexa_state.load();
  return alexa_power_of(s) ? map(alexa_level_of(s), 0, 100, 0, alexa_max) : 0;
}

static TaskHandle_t alexa_task() { return alexa_task_handle; }
static bool alexa_connected() { return alexa_link.load(); }

static void alexa_apply() {
  if (!alexa_state_only) FastLED.setBrightness(alexa_brightness());
}

static bool alexa_in_window() {
  return alexa_state_only && (alexa_last_connect_us < 0 || esp_timer_get_time() - alexa_last_connect_us < kAlexaRestoreUs);
}

static void alexa_notify(AlexaCb what, bool in_window) {
  if (AlexaObserver f = alexa_observer.load()) f(what, alexa_state.load(), in_window);
}

// A brightness or adjust request: sets the level, and the power from it (0 is off) unless the window is open.
static void alexa_set_level(int level) {
  const bool win = alexa_in_window();
  const bool power = win ? alexa_power_of(alexa_state.load()) : level > 0;
  alexa_state = alexa_pack(power, level);
  alexa_apply();
  alexa_notify(AlexaCb::kLevel, win);
}

static bool alexa_on_power(const String &, bool &state) {
  const bool win = alexa_in_window();
  const uint32_t current = alexa_state.load();
  if (win && state && !alexa_power_of(current)) {
    state = false;  // Sinric uses this reference for the reply. Report the actual state.
    alexa_notify(AlexaCb::kBlockedOn, win);
    return true;
  }
  int level = alexa_level_of(current);
  if (state && level == 0) level = 100;  // "turn on" after dimming to 0 must light up
  alexa_state = alexa_pack(state, level);
  alexa_apply();
  alexa_notify(AlexaCb::kPower, win);
  return true;
}

static bool alexa_on_brightness(const String &, int &brightness) {
  brightness = constrain(brightness, 0, 100);
  alexa_set_level(brightness);  // a brightness command also turns it on/off (outside the restore window)
  return true;
}

static bool alexa_on_adjust(const String &, int &delta) {
  delta = constrain(alexa_level_of(alexa_state.load()) + delta, 0, 100);  // Sinric Pro wants the new absolute level back
  alexa_set_level(delta);
  return true;
}

// Sinric Pro only: no WiFi or Serial calls (the caller owns them). Returns whether the task was created.
static bool alexa_begin_sinric(uint8_t max_brightness, uint32_t stack_bytes, bool state_only) {
  alexa_max = max_brightness;
  alexa_state_only = state_only;
  alexa_apply();
  SinricProLight &light = SinricPro[LIGHT_ID];
  light.onPowerState(alexa_on_power);
  light.onBrightness(alexa_on_brightness);
  light.onAdjustBrightness(alexa_on_adjust);
  SinricPro.onConnected([] {
    alexa_last_connect_us = esp_timer_get_time();
    alexa_link = true;
    Serial.println("Connected to SinricPro");
    alexa_notify(AlexaCb::kConnected, alexa_in_window());
  });
  SinricPro.onDisconnected([] {
    alexa_link = false;
    Serial.println("Disconnected from SinricPro");
    alexa_notify(AlexaCb::kDisconnected, alexa_in_window());
  });
  SinricPro.restoreDeviceStates(true);
  SinricPro.begin(APP_KEY, APP_SECRET);
  // Connect attempts block for seconds (WebSockets TCP + TLS); keep them off the drawing core.
  TaskHandle_t handle = nullptr;
  BaseType_t ok = xTaskCreatePinnedToCore([](void *) { for (;;) { SinricPro.handle(); delay(10); } }, "sinric",
                                          stack_bytes, nullptr, 1, &handle, 0);
  alexa_task_handle = ok == pdPASS ? handle : nullptr;
  return ok == pdPASS;
}

static void alexa_begin(uint8_t max_brightness) {
  Serial.begin(115200);
  WiFi.setSleep(false);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASS);  // no wait
  alexa_begin_sinric(max_brightness, 16384, false);
}
