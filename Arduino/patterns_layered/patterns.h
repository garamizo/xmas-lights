// Pattern list. No Arduino/ESP32 API: compiles on the host too.
#pragma once
#include "show.h"

// Temporary (replaced in Task 3): uniform grey, for the compositing tests.
struct Solid : Pattern {
  Solid() { name = "solid"; }
  void start() override {}
  void draw(uint32_t, CRGB *out) override { fill_solid(out, NUM_LEDS, CRGB(60, 60, 60)); }
};

static Solid solid_pattern;
static Pattern *const PATTERNS[] = {&solid_pattern};
constexpr uint8_t NUM_PATTERNS = sizeof(PATTERNS) / sizeof(PATTERNS[0]);
