// Hardware check before calibration: lights one 50-bulb block at a time for 1 s, all others
// off, then the next block; each pass through all blocks uses the next color. Checks the data
// pin (nothing lights if wrong), the bulb count (last block ends at the last physical bulb)
// and fading along a strip (white turns yellow at the far end).
#include <FastLED.h>

#ifndef LED_PIN
#define LED_PIN 13  // override with -DLED_PIN=N
#endif
#ifndef LED_COUNT
#define LED_COUNT 400  // override with -DLED_COUNT=N
#endif
static_assert(LED_COUNT > 0, "LED_COUNT must be positive");

#define BLOCK 50
#define BLOCK_MS 1000
#ifndef LED_BRIGHTNESS
#define LED_BRIGHTNESS 255  // 1-255; build with the calibration level for the colour clip
#endif
static_assert(LED_BRIGHTNESS >= 1 && LED_BRIGHTNESS <= 255, "LED_BRIGHTNESS must be 1-255");
#define NUM_BLOCKS ((LED_COUNT + BLOCK - 1) / BLOCK)

CRGB leds[LED_COUNT];
const CRGB COLORS[] = {CRGB::Red, CRGB::Green, CRGB::Blue, CRGB::White};
const char *NAMES[] = {"red", "green", "blue", "white"};

void setup() {
  Serial.begin(115200);
  FastLED.addLeds<WS2811, LED_PIN, RGB>(leds, LED_COUNT).setCorrection( TypicalLEDStrip );
  FastLED.setBrightness(LED_BRIGHTNESS);
}

void loop() {
  static int block = 0, color = 0;
  int first = block * BLOCK, last = min(LED_COUNT, first + BLOCK) - 1;
  FastLED.clear();
  fill_solid(leds + first, last - first + 1, COLORS[color]);
  FastLED.show();
  Serial.printf("block %d: bulbs %d-%d, %s\n", block, first, last, NAMES[color]);
  delay(BLOCK_MS);
  if (++block == NUM_BLOCKS) {
    block = 0;
    color = (color + 1) % 4;
  }
}
