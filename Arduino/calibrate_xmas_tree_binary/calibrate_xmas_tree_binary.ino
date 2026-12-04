#include <FastLED.h>
#include "blinkcode.h"  // blink_word(), SLOT_MS, WORD_SLOTS

#ifndef LED_COUNT
#define LED_COUNT 450  // must equal NUM_LEDS in xmas_light_alexa/coordinates.h (xmas-calibrate checks)
#endif
static_assert(LED_COUNT > 0 && LED_COUNT <= MAX_BULBS, "LED_COUNT must be 1..512 (9-bit blink IDs)");

#ifndef LED_PIN
#define LED_PIN 13  // Ribeiros; override with -DLED_PIN=N
#endif
#ifndef LED_BRIGHTNESS
#define LED_BRIGHTNESS 255  // 1-255; override with -DLED_BRIGHTNESS=N if bulbs bloom on camera
#endif
static_assert(LED_BRIGHTNESS >= 1 && LED_BRIGHTNESS <= 255, "LED_BRIGHTNESS must be 1-255");

// Green, not white: the all-ON preamble lights every bulb at once, and one
// channel draws about a third of the current of white. The calibration's bulb
// detector also relies on it: it keeps only peaks with a green glow ring
// (COLOUR_MIN in src/xmas_lights/track_decode.py); change both together.
#define CODE_COLOR CRGB(0, 255, 0)

CRGB leds[LED_COUNT];

void setup() {
  FastLED.addLeds<WS2811, LED_PIN, RGB>(leds, LED_COUNT).setCorrection( TypicalLEDStrip );
  FastLED.setBrightness(LED_BRIGHTNESS);
}

void loop()
{
  static uint8_t last = 255;
  uint8_t slot = (millis() / SLOT_MS) % WORD_SLOTS;
  if (slot == last) return;
  last = slot;
  for (int i = 0; i < LED_COUNT; i++)
    leds[i] = ((blink_word(i) >> slot) & 1) ? CODE_COLOR : CRGB::Black;
  FastLED.show();
}
