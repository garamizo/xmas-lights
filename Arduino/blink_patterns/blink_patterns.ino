// Generic tree lights that need no calibration: patterns follow the bulb index only, not
// bulb positions. Cycles twinkle -> rainbow -> red/green blink -> candy-cane chase, each for
// PATTERN_S seconds. Alexa (Sinric Pro) turns it on/off and sets the brightness; it runs
// without WiFi too, starting on at full (LED_BRIGHTNESS) brightness.
#include <FastLED.h>
#include <WiFi.h>
#include "SinricPro.h"
#include "SinricProLight.h"
#include "../xmas_light_alexa/credentials.h"  // WIFI_SSID, WIFI_PASS, APP_KEY, APP_SECRET, LIGHT_ID

#ifndef LED_PIN
#define LED_PIN 13  // override with -DLED_PIN=N
#endif
#ifndef LED_COUNT
#define LED_COUNT 450  // override with -DLED_COUNT=N
#endif
#ifndef LED_BRIGHTNESS
#define LED_BRIGHTNESS 128  // Alexa's 100 %; half: candy cane lights 200 bulbs full white for hours; -DLED_BRIGHTNESS=1..255
#endif
static_assert(LED_COUNT > 0, "LED_COUNT must be positive");
static_assert(LED_BRIGHTNESS >= 1 && LED_BRIGHTNESS <= 255, "LED_BRIGHTNESS must be 1..255");

#define PATTERN_S 30
#define FRAME_MS 20

CRGB leds[LED_COUNT];
uint8_t frame = 0;  // wraps; drives the moving patterns

// Random bulbs flash a random colour and fade back to a dim warm glow.
void twinkle() {
  for (auto &c : leds) c.nscale8(240) += CRGB(2, 1, 0);  // settles near (34, 17, 0)
  if (random8() < 160) leds[random16(LED_COUNT)] = CHSV(random8(), 200, 255);
}

void rainbow() { fill_rainbow(leds, LED_COUNT, frame, 3); }

// Every other bulb red / green, swapping once a second.
void red_green() {
  bool swap = (millis() / 1000) & 1;
  for (int i = 0; i < LED_COUNT; i++) leds[i] = ((i & 1) ^ swap) ? CRGB::Red : CRGB::Green;
}

// Stripes of 5 red, 5 white, moving along the string.
void candy_cane() {
  int shift = (millis() / 150) % 10;
  for (int i = 0; i < LED_COUNT; i++) leds[i] = ((i + shift) % 10 < 5) ? CRGB::Red : CRGB::White;
}

bool power = true;
int level = 100;  // Alexa brightness, 0..100

void apply() { FastLED.setBrightness(power ? map(level, 0, 100, 0, LED_BRIGHTNESS) : 0); }

bool onPowerState(const String &, bool &state) {
  power = state;
  apply();
  return true;
}

bool onBrightness(const String &, int &brightness) {
  level = brightness = constrain(brightness, 0, 100);
  power = level > 0;  // like xmas_light_alexa: a brightness command also turns it on/off
  apply();
  return true;
}

bool onAdjustBrightness(const String &, int &delta) {
  level = delta = constrain(level + delta, 0, 100);  // Sinric Pro wants the new absolute level back
  power = level > 0;
  apply();
  return true;
}

void (*const PATTERNS[])() = {twinkle, rainbow, red_green, candy_cane};
const int NUM_PATTERNS = sizeof(PATTERNS) / sizeof(PATTERNS[0]);

void setup() {
  FastLED.addLeds<WS2811, LED_PIN, RGB>(leds, LED_COUNT).setCorrection(TypicalLEDStrip);
  apply();
  random16_add_entropy(esp_random());

  Serial.begin(115200);
  WiFi.setSleep(false);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASS);  // no wait: patterns start now, Sinric Pro connects once WiFi is up
  SinricProLight &light = SinricPro[LIGHT_ID];
  light.onPowerState(onPowerState);
  light.onBrightness(onBrightness);
  light.onAdjustBrightness(onAdjustBrightness);
  SinricPro.onConnected([] { Serial.println("Connected to SinricPro"); });
  SinricPro.onDisconnected([] { Serial.println("Disconnected from SinricPro"); });
  SinricPro.restoreDeviceStates(true);
  SinricPro.begin(APP_KEY, APP_SECRET);
  // Own task on core 0 (WiFi's core): connect attempts block for seconds and must not freeze the patterns.
  xTaskCreatePinnedToCore([](void *) { for (;;) { SinricPro.handle(); delay(10); } }, "sinric", 16384,
                          nullptr, 1, nullptr, 0);
}

void loop() {
  PATTERNS[(millis() / 1000 / PATTERN_S) % NUM_PATTERNS]();
  FastLED.show();
  frame++;
  delay(FRAME_MS);
}
