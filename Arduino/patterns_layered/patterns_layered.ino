// Layered 3D patterns: warm glow background plus rotating patterns, from the calibrated bulb positions.
// Alexa (Sinric Pro) turns it on/off and sets the brightness (alexa.h); it runs without WiFi too.
#include <FastLED.h>
// coordinates.h (NUM_LEDS, cartesian) comes in through geometry.h; it has no include guard, so include it once only.
#include "geometry.h"
#include "show.h"
#include "patterns.h"
#include "../common/alexa.h"  // needs ../common/credentials.h

#ifndef LED_PIN
#define LED_PIN     13  // LED strip control pin; override with -DLED_PIN=N
#endif
#define BRIGHTNESS  255  // Alexa's 100 %

// Front of the tree (the direction it is viewed from), as an offset in degrees from the side where bulb 0
// is (counter-clockwise seen from above; 0 = bulb 0 faces the viewer). Flat patterns (windmill, splash,
// rays) use the vertical plane facing it. Bulb 0's side is computed from coordinates.h at boot, so it
// follows recalibrations. Change it here or pass -DFRONT_DEG=N.
#ifndef FRONT_DEG
#define FRONT_DEG 0
#endif

CRGB leds[NUM_LEDS];
static Show show(PATTERNS, NUM_PATTERNS);

static uint32_t stats_start = 0;
static uint32_t stats_last = 0;
static uint32_t stats_frames = 0;
static uint32_t stats_worst_us = 0;

void setup() {
  FastLED.addLeds<WS2811, LED_PIN, RGB>(leds, NUM_LEDS).setCorrection(TypicalLEDStrip);
  random16_add_entropy(esp_random());
  const float front = bulb0_front_deg() + (float)(FRONT_DEG);
  geometry_init(front);
  alexa_begin(BRIGHTNESS);  // also Serial.begin(115200)
  Serial.printf("front %.1f deg (bulb 0 at %.1f, FRONT_DEG %.1f)\n", front, bulb0_front_deg(), (float)(FRONT_DEG));
  stats_start = stats_last = micros();
}

void loop() {
  compose(show, millis(), leds);
  FastLED.show();

  const uint32_t t = micros();
  const uint32_t dt = t - stats_last;  // unsigned: survives wraparound
  stats_last = t;
  stats_frames++;
  if (dt > stats_worst_us) stats_worst_us = dt;
  const uint32_t window = t - stats_start;
  if (window >= 10000000UL) {
    Serial.printf("fps %.1f, worst frame %.1f ms\n", stats_frames * 1e6f / window, stats_worst_us / 1000.0f);
    stats_start = t;
    stats_frames = 0;
    stats_worst_us = 0;
  }
  yield();
}
