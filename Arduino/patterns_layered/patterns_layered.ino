// Layered 3D patterns: warm glow background plus rotating patterns, from the calibrated bulb positions.
// Alexa (Sinric Pro) turns it on/off and sets the brightness (alexa.h); it runs without WiFi too.
#include <FastLED.h>
#include "../patterns_3d/coordinates.h"  // NUM_LEDS, cartesian
#include "../common/alexa.h"  // needs ../common/credentials.h

#ifndef LED_PIN
#define LED_PIN     13  // LED strip control pin; override with -DLED_PIN=N
#endif
#define BRIGHTNESS  255  // Alexa's 100 %

CRGB leds[NUM_LEDS];

void setup() {
  FastLED.addLeds<WS2811, LED_PIN, RGB>(leds, NUM_LEDS).setCorrection(TypicalLEDStrip);
  alexa_begin(BRIGHTNESS);
}

void loop() {
  fill_solid(leds, NUM_LEDS, CRGB(40, 18, 3));
  FastLED.show();
  yield();
}
