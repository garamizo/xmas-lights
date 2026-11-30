#include <FastLED.h>
#include "code_table.h"

#define NUM_LED_PER_STRIP 50

#ifndef DATA_PIN
#define DATA_PIN 13  // Ribeiros; override with -DDATA_PIN=N
#endif
#define BRIGHTNESS  255  // range: 0-255

// Green, not white: the all-ON preamble lights every bulb at once, and one
// channel draws about a third of the current of white.
#define CODE_COLOR CRGB(0, 255, 0)

CRGB leds[NUM_LEDS];

void setup() {
  FastLED.addLeds<WS2811, DATA_PIN, RGB>(leds, NUM_LEDS).setCorrection( TypicalLEDStrip );
  FastLED.setBrightness(BRIGHTNESS);
}

void loop()
{
  static uint8_t last = 255;
  uint8_t slot = (millis() / SLOT_MS) % WORD_SLOTS;
  if (slot == last) return;
  last = slot;
  for (int i = 0; i < NUM_LEDS; i++)
    leds[i] = ((CODE_TABLE[i][slot >> 3] >> (slot & 7)) & 1) ? CODE_COLOR : CRGB::Black;
  FastLED.show();
}
