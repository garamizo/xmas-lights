// Host only: Arduino helpers that ../patterns_3d/coordinates.h's legacy classes reference. Force-included (-include).
#pragma once
#include <cstdlib>
static inline long random(long max) { return max > 0 ? std::rand() % max : 0; }
static inline long random(long min, long max) { return min + random(max - min); }
static inline long map(long x, long in_min, long in_max, long out_min, long out_max) {
  return (x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min;
}
#ifndef constrain
#define constrain(x, lo, hi) ((x) < (lo) ? (lo) : ((x) > (hi) ? (hi) : (x)))
#endif
