// Alexa (Sinric Pro) on/off and brightness for the tree firmwares (xmas_light_alexa, blink_patterns).
// Call alexa_begin(max) after FastLED.addLeds. Starts on at `max`; Alexa's 100 % is `max`. WiFi connects
// in the background and Sinric Pro runs in its own task on core 0, so the patterns run without a network.
// The callbacks only set FastLED's brightness (one byte); loop() keeps drawing and showing on core 1.
#pragma once
#include <FastLED.h>
#include <WiFi.h>
#include "SinricPro.h"
#include "SinricProLight.h"
#include "credentials.h"  // WIFI_SSID, WIFI_PASS, APP_KEY, APP_SECRET, LIGHT_ID; template credentials.example.h

static bool alexa_power = true;
static int alexa_level = 100;  // Alexa brightness, 0..100
static uint8_t alexa_max = 255;

static void alexa_apply() { FastLED.setBrightness(alexa_power ? map(alexa_level, 0, 100, 0, alexa_max) : 0); }

static bool alexa_on_power(const String &, bool &state) {
  alexa_power = state;
  if (state && alexa_level == 0) alexa_level = 100;  // "turn on" after dimming to 0 must light up
  alexa_apply();
  return true;
}

static bool alexa_on_brightness(const String &, int &brightness) {
  alexa_level = brightness = constrain(brightness, 0, 100);
  alexa_power = alexa_level > 0;  // a brightness command also turns it on/off
  alexa_apply();
  return true;
}

static bool alexa_on_adjust(const String &, int &delta) {
  alexa_level = delta = constrain(alexa_level + delta, 0, 100);  // Sinric Pro wants the new absolute level back
  alexa_power = alexa_level > 0;
  alexa_apply();
  return true;
}

static void alexa_begin(uint8_t max_brightness) {
  alexa_max = max_brightness;
  alexa_apply();
  Serial.begin(115200);
  WiFi.setSleep(false);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASS);  // no wait
  SinricProLight &light = SinricPro[LIGHT_ID];
  light.onPowerState(alexa_on_power);
  light.onBrightness(alexa_on_brightness);
  light.onAdjustBrightness(alexa_on_adjust);
  SinricPro.onConnected([] { Serial.println("Connected to SinricPro"); });
  SinricPro.onDisconnected([] { Serial.println("Disconnected from SinricPro"); });
  SinricPro.restoreDeviceStates(true);
  SinricPro.begin(APP_KEY, APP_SECRET);
  // Connect attempts block for seconds (WebSockets TCP + TLS); keep them off the drawing core.
  xTaskCreatePinnedToCore([](void *) { for (;;) { SinricPro.handle(); delay(10); } }, "sinric", 16384, nullptr, 1,
                          nullptr, 0);
}
