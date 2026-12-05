// Layered 3D patterns: warm glow background plus rotating patterns, from the calibrated bulb positions.
// Alexa (Sinric Pro) turns it on/off and sets the brightness (alexa.h); it runs without WiFi too.
// Build with -DCOMPASS to show the eight azimuth sectors instead (to measure FRONT_DEG).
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

// Front of the tree (the direction it is viewed from): by default the side where bulb 0 is, computed from
// coordinates.h at boot, so it follows recalibrations. Flat patterns (windmill, splash, rays) use the
// vertical plane facing it. To override, pass -DFRONT_DEG=N or uncomment the line below (degrees
// counter-clockwise from +x seen from above; -DCOMPASS shows the eight sectors to read the angle).
// #define FRONT_DEG 0

CRGB leds[NUM_LEDS];
static Show show(PATTERNS, NUM_PATTERNS);

static uint32_t stats_start = 0;
static uint32_t stats_last = 0;
static uint32_t stats_frames = 0;
static uint32_t stats_worst_us = 0;

#ifdef COMPASS
static void print_sectors() {
  static const char *const names[8] = {"red", "orange", "yellow", "green", "aqua", "blue", "purple", "pink"};
  for (int s = 0; s < 8; s++)
    Serial.printf("sector %d: centre %d deg, hue %d (%s)\n", s, s * 45, s * 32, names[s]);
}
#endif

void setup() {
  FastLED.addLeds<WS2811, LED_PIN, RGB>(leds, NUM_LEDS).setCorrection(TypicalLEDStrip);
  random16_add_entropy(esp_random());
#ifdef FRONT_DEG
  const float front = FRONT_DEG;
  const char *front_src = "FRONT_DEG";
#else
  const float front = bulb0_front_deg();
  const char *front_src = "bulb 0";
#endif
  geometry_init(front);
  alexa_begin(BRIGHTNESS);  // also Serial.begin(115200)
  Serial.printf("front %.1f deg (%s)\n", front, front_src);
#ifdef COMPASS
  print_sectors();
#endif
  stats_start = stats_last = micros();
}

void loop() {
#ifdef COMPASS
  draw_compass(leds);
#else
  compose(show, millis(), leds);
#endif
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
#ifdef COMPASS
    print_sectors();  // so the monitor can be opened after boot
#endif
  }
  yield();
}
