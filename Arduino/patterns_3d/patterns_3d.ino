// Production firmware: space-dependent patterns from the calibrated bulb positions (coordinates.h).
// Alexa (Sinric Pro) turns it on/off and sets the brightness (alexa.h); it runs without WiFi too.
#include <FastLED.h>
#include "coordinates.h"  // NUM_LEDS, cartesian, pattern classes
#include "../common/alexa.h"  // needs ../common/credentials.h

#ifndef LED_PIN
#define LED_PIN     13  // LED strip control pin; override with -DLED_PIN=N
#endif
#define BRIGHTNESS  255  // Alexa's 100 %

CRGB leds[NUM_LEDS];

void LedHandle()
{
  uint32_t t = millis();
  
// static ExplosionPattern explosion(t, true);
// if (!explosion.update(t))
//   explosion.reset(t);

// static ExplosionPattern explosion2(t, true);
// if (!explosion2.update(t))
//   explosion2.reset(t);

  static LinearPattern pattern(t, 255);
//  static AngularPattern pattern(t, 128);
  if (!pattern.update(t))
  {
    pattern.reset(t, 255);
//    Serial.println(pattern.msg);
  }

  for (int i = 0; i < NUM_LEDS; i++)
  {
    uint8_t hue = 0, sat = 255, val = 0;
    
    pattern.get_hsv(i, hue, sat, val);
//    explosion.get_hsv(i, hue, sat, val);
//    explosion2.get_hsv(i, hue, sat, val);

    leds[i] = CHSV(hue, sat, val);
  }
  FastLED.show();

}


void setup() {
  FastLED.addLeds<WS2811, LED_PIN, RGB>(leds, NUM_LEDS).setCorrection(TypicalLEDStrip);
  alexa_begin(BRIGHTNESS);
}

// Always draws; Alexa's off is brightness 0, so only this core touches the LEDs.
void loop() {
  LedHandle();
  yield();
}
