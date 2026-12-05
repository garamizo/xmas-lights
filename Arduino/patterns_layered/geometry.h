// Shared bulb geometry derived from coordinates.h. No Arduino/ESP32 API: compiles on the host too.
#pragma once
#include <math.h>
#include <FastLED.h>
#include "../patterns_3d/coordinates.h"  // NUM_LEDS, cartesian

struct Geometry {
  float x[NUM_LEDS], y[NUM_LEDS], z[NUM_LEDS];
  float h[NUM_LEDS];       // 0..1 from the data's z min/max
  float angle[NUM_LEDS];   // rad, atan2(y, x) around the x/y origin
  float radius[NUM_LEDS];
  float u[NUM_LEDS];       // horizontal coordinate in the plane facing FRONT: -x*sin f + y*cos f
  float zmin, zmax;
};

static Geometry geo;

// Default front: the azimuth of bulb 0 (degrees CCW from +x seen from above), so it follows any recalibration.
static float bulb0_front_deg() {
  return atan2f((float)cartesian[0][1], (float)cartesian[0][0]) * 180.0f / (float)M_PI;
}

static void geometry_init(float front_deg) {
  const float f = front_deg * (float)M_PI / 180.0f;
  const float sf = sinf(f), cf = cosf(f);
  geo.zmin = geo.zmax = (float)cartesian[0][2];
  for (int i = 0; i < NUM_LEDS; i++) {
    const float z = (float)cartesian[i][2];
    if (z < geo.zmin) geo.zmin = z;
    if (z > geo.zmax) geo.zmax = z;
  }
  const float span = geo.zmax - geo.zmin;
  for (int i = 0; i < NUM_LEDS; i++) {
    const float x = (float)cartesian[i][0], y = (float)cartesian[i][1], z = (float)cartesian[i][2];
    geo.x[i] = x; geo.y[i] = y; geo.z[i] = z;
    geo.h[i] = span > 0 ? (z - geo.zmin) / span : 0.0f;
    geo.angle[i] = atan2f(y, x);
    geo.radius[i] = sqrtf(x * x + y * y);
    geo.u[i] = -x * sf + y * cf;
  }
}
