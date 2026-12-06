// Alexa (Sinric Pro) on/off and brightness for the tree firmwares (patterns_3d, patterns_1d, patterns_layered,
// music_3d; music_layered in the state-only mode below).
// Call alexa_begin(max) after FastLED.addLeds. Starts on at `max`; Alexa's 100 % is `max`. WiFi connects
// in the background and Sinric Pro runs in its own task on core 0, so the patterns run without a network.
// The callbacks only set FastLED's brightness (one byte); loop() keeps drawing and showing on core 1.
// State-only mode (alexa_begin_sinric(.., true)) leaves FastLED alone: the firmware owns WiFi and the LED
// brightness and reads alexa_brightness() (power + level, one atomic word) in its draw loop.
#pragma once
#include <atomic>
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

static uint32_t alexa_pack(bool power, int level) { return (power ? 1u << 8 : 0u) | (uint32_t)level; }
static bool alexa_power_of(uint32_t s) { return s & (1u << 8); }
static int alexa_level_of(uint32_t s) { return s & 0xFF; }

static uint8_t alexa_brightness() {
  uint32_t s = alexa_state.load();
  return alexa_power_of(s) ? map(alexa_level_of(s), 0, 100, 0, alexa_max) : 0;
}

static TaskHandle_t alexa_task() { return alexa_task_handle; }
static bool alexa_connected() { return alexa_link.load(); }

static void alexa_apply() {
  if (!alexa_state_only) FastLED.setBrightness(alexa_brightness());
}

static bool alexa_on_power(const String &, bool &state) {
  int level = alexa_level_of(alexa_state.load());
  if (state && level == 0) level = 100;  // "turn on" after dimming to 0 must light up
  alexa_state = alexa_pack(state, level);
  alexa_apply();
  return true;
}

static bool alexa_on_brightness(const String &, int &brightness) {
  brightness = constrain(brightness, 0, 100);
  alexa_state = alexa_pack(brightness > 0, brightness);  // a brightness command also turns it on/off
  alexa_apply();
  return true;
}

static bool alexa_on_adjust(const String &, int &delta) {
  delta = constrain(alexa_level_of(alexa_state.load()) + delta, 0, 100);  // Sinric Pro wants the new absolute level back
  alexa_state = alexa_pack(delta > 0, delta);
  alexa_apply();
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
  SinricPro.onConnected([] { alexa_link = true; Serial.println("Connected to SinricPro"); });
  SinricPro.onDisconnected([] { alexa_link = false; Serial.println("Disconnected from SinricPro"); });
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
