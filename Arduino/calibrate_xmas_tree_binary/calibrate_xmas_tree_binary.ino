#include <FastLED.h>
#include "code_table.h"

#define NUM_LED_PER_STRIP 50

#ifndef LED_PIN
#define LED_PIN 13  // Ribeiros; override with -DLED_PIN=N
#endif
#ifndef LED_BRIGHTNESS
#define LED_BRIGHTNESS 255  // 1-255; override with -DLED_BRIGHTNESS=N if bulbs bloom on camera
#endif
static_assert(LED_BRIGHTNESS >= 1 && LED_BRIGHTNESS <= 255, "LED_BRIGHTNESS must be 1-255");

// Bit 1 green, bit 0 red: every bulb is lit in every slot, so the camera never loses it, and the
// calibration reads each slot as the bulb's colour (red vs green), not its brightness. One channel
// per bulb at all times: the supply carries all bulbs lit on one channel continuously (the old
// all-ON preamble load). The levels balance the two colours on camera; the detector's colour test
// (COLOUR_MIN, RED_MIN in src/xmas_lights/track_decode.py) depends on them: change both together.
#ifndef LED_GREEN
#define LED_GREEN 255  // provisional: replaced from the test_strips clip (plan Task 8)
#endif
#ifndef LED_RED
#define LED_RED 255  // provisional: replaced from the test_strips clip (plan Task 8)
#endif
static_assert(LED_GREEN >= 1 && LED_GREEN <= 255, "LED_GREEN must be 1-255");
static_assert(LED_RED >= 1 && LED_RED <= 255, "LED_RED must be 1-255");
#define ONE_COLOR CRGB(0, LED_GREEN, 0)
#define ZERO_COLOR CRGB(LED_RED, 0, 0)

CRGB leds[NUM_LEDS];

void setup() {
  FastLED.addLeds<WS2811, LED_PIN, RGB>(leds, NUM_LEDS).setCorrection( TypicalLEDStrip );
  FastLED.setBrightness(LED_BRIGHTNESS);
}

void loop()
{
  static uint8_t last = 255;
  uint8_t slot = (millis() / SLOT_MS) % WORD_SLOTS;
  if (slot == last) return;
  last = slot;
  for (int i = 0; i < NUM_LEDS; i++)
    leds[i] = ((CODE_TABLE[i][slot >> 3] >> (slot & 7)) & 1) ? ONE_COLOR : ZERO_COLOR;
  FastLED.show();
}
