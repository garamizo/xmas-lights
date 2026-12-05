// Pattern list. No Arduino/ESP32 API: compiles on the host too. Randomness: FastLED random8/random16 only.
// Time: patterns get ms since their own start (<= ~31.5 s); never multiply raw millis().
#pragma once
#include "show.h"

// Uniform in [lo, hi] (inclusive), from FastLED's generator.
static inline uint16_t rand_range(uint16_t lo, uint16_t hi) { return lo + random16(hi - lo + 1); }

// Triangle profile: 1 at the centre of a stripe, 0 at its edges (|d| >= half).
static inline float tri(float d, float half) {
  d = fabsf(d);
  return d >= half ? 0.0f : 1.0f - d / half;
}

// Moving stripes along a random direction (port of LinearPattern); the playlist does the fade.
struct Stripes : Pattern {
  static constexpr float LEN = 100.0f;   // tree height, the original's length unit
  static constexpr uint8_t VAL = 255;    // peak brightness (power budget)
  float dist[NUM_LEDS], dmin, span, period_ms, stripe_len;
  uint8_t hue0;
  Stripes() { name = "stripes"; }
  void start() override {
    period_ms = (float)rand_range(1000, 2000);
    stripe_len = LEN / (float)rand_range(3, 4);
    hue0 = random8();
    float nx = (float)rand_range(0, 200) - 100, ny = (float)rand_range(0, 200) - 100, nz = (float)rand_range(0, 200) - 100;
    float n = sqrtf(nx * nx + ny * ny + nz * nz);
    if (n < 1e-3f) { nx = ny = 0; nz = 1; n = 1; }
    dmin = 1e9f; float dmax = -1e9f;
    for (int i = 0; i < NUM_LEDS; i++) {
      dist[i] = (nx * geo.x[i] + ny * geo.y[i] + nz * geo.z[i]) / n;
      if (dist[i] < dmin) dmin = dist[i];
      if (dist[i] > dmax) dmax = dist[i];
    }
    span = dmax > dmin ? dmax - dmin : 1.0f;
  }
  void draw(uint32_t ms, CRGB *out) override {
    const float phase = (float)ms * LEN / period_ms;  // ms <= ~31.5 s: no overflow
    for (int i = 0; i < NUM_LEDS; i++) {
      float a = fmodf(dist[i] + phase, stripe_len);
      if (a < 0) a += stripe_len;
      const float v = tri(a - stripe_len * 0.25f, stripe_len * 0.25f);  // lit half period, dark half (as LinearPattern)
      const uint8_t hue = (uint8_t)(hue0 + (uint8_t)((dist[i] - dmin) / span * 200.0f));
      out[i] = CHSV(hue, 200, (uint8_t)(v * VAL));
    }
  }
};

// Two 120-degree beams sweeping around a point on the vertical plane facing FRONT (port of AngularPattern).
struct Windmill : Pattern {
  static constexpr float PERIOD_MS = 10000, BEAM_DEG = 120;
  static constexpr uint8_t VAL = 225;
  float ang[NUM_LEDS];  // deg
  uint8_t hue;
  Windmill() { name = "windmill"; }
  void start() override {
    const float zc = geo.zmin + 0.64f * (geo.zmax - geo.zmin);
    for (int i = 0; i < NUM_LEDS; i++) ang[i] = atan2f(geo.u[i], geo.z[i] - zc) * 180.0f / (float)M_PI;
    hue = random8();
  }
  void draw(uint32_t ms, CRGB *out) override {
    const float phase = (float)ms * 360.0f / PERIOD_MS;
    for (int i = 0; i < NUM_LEDS; i++) {
      float a = fmodf(ang[i] + phase, 180.0f);
      if (a < 0) a += 180.0f;
      out[i] = CHSV(hue, 50, (uint8_t)(tri(a - 90.0f, BEAM_DEG * 0.5f) * VAL));
    }
  }
};

// Expanding spherical shells. Randomness only at spawn; spawns sit at their scheduled time and a shell's
// look depends only on its age, so any frame rate gives the same picture at the same timestamp.
struct Fireworks : Pattern {
  static constexpr uint8_t MAX_ALIVE = 6, VAL = 255;
  static constexpr uint32_t LIFE_MS = 3000;
  struct Burst { bool alive; uint32_t spawn_ms; uint16_t bulb; uint8_t hue; };
  Burst b[MAX_ALIVE];
  uint32_t next_ms;
  Fireworks() { name = "fireworks"; }
  void start() override {
    for (auto &p : b) p.alive = false;
    next_ms = rand_range(500, 1500);
  }
  void spawn_due_(uint32_t ms) {
    while ((uint32_t)(ms - next_ms) < 0x80000000u) {   // next_ms <= ms
      Burst nb{true, next_ms, (uint16_t)random16(NUM_LEDS), random8()};
      next_ms += rand_range(800, 1600);
      if (ms - nb.spawn_ms >= LIFE_MS) continue;       // already over by this frame: never visible
      uint8_t slot = 0;
      for (uint8_t k = 0; k < MAX_ALIVE; k++) {
        if (!b[k].alive) { slot = k; break; }
        if (ms - b[k].spawn_ms > ms - b[slot].spawn_ms) slot = k;  // else overwrite the oldest
      }
      b[slot] = nb;
    }
  }
  void draw(uint32_t ms, CRGB *out) override {
    spawn_due_(ms);
    const float rmax = 0.5f * (geo.zmax - geo.zmin), width = 14.0f;
    for (auto &p : b) {
      if (!p.alive) continue;
      const uint32_t age = ms - p.spawn_ms;
      if (age >= LIFE_MS) { p.alive = false; continue; }
      const float t = (float)age / (float)LIFE_MS, r = t * rmax, fade = 1.0f - t * t;
      const int c = p.bulb;
      for (int i = 0; i < NUM_LEDS; i++) {
        const float dx = geo.x[i] - geo.x[c], dy = geo.y[i] - geo.y[c], dz = geo.z[i] - geo.z[c];
        const float d = sqrtf(dx * dx + dy * dy + dz * dz);
        const float v = tri(d - r, width) * fade;
        if (v > 0) out[i] += CHSV(p.hue, 255 - (uint8_t)(v * 90), (uint8_t)(v * VAL));
      }
    }
  }
};

// Four 2020-firmware patterns: B = sin(w t + k field), shown as max(B, 0) (the old (1 - clip(B)) * 255 was
// an intentional change). w = pi rad/s as the original; t from ms since the run start (<= ~31.5 s: float is exact enough).
static inline float wave(uint32_t ms, float field) { return sinf((float)ms * (float)M_PI / 1000.0f + field); }
static inline uint8_t pos_val(float b, uint8_t val) { return b > 0 ? (uint8_t)(b * (float)val) : 0; }

// Rainbow spiral: hue follows the azimuth (drifting with time), bright bands wind around the tree.
struct Spiral : Pattern {
  static constexpr uint8_t VAL = 255;
  Spiral() { name = "spiral"; }
  void start() override {}
  void draw(uint32_t ms, CRGB *out) override {
    const uint8_t drift = (uint8_t)(ms / 40);
    for (int i = 0; i < NUM_LEDS; i++) {
      const uint8_t hue = (uint8_t)(geo.angle[i] * (128.0f / (float)M_PI)) + drift;
      out[i] = CHSV(hue, 255, pos_val(wave(ms, 3.0f * geo.angle[i]), VAL));
    }
  }
};

// Gold rings (about 2.5 over the height) sliding down the tree.
struct FallingRings : Pattern {
  static constexpr uint8_t VAL = 255;
  FallingRings() { name = "rings"; }
  void start() override {}
  void draw(uint32_t ms, CRGB *out) override {
    for (int i = 0; i < NUM_LEDS; i++) out[i] = CHSV(50, 255, pos_val(wave(ms, 2.5f * 2.0f * (float)M_PI * geo.h[i]), VAL));
  }
};

// Gold rings expanding outward from a point at 80 % height, in the vertical plane facing FRONT.
struct Splash : Pattern {
  static constexpr uint8_t VAL = 255;
  float r[NUM_LEDS];
  Splash() { name = "splash"; }
  void start() override {
    const float zc = geo.zmin + 0.8f * (geo.zmax - geo.zmin);
    for (int i = 0; i < NUM_LEDS; i++) r[i] = sqrtf(geo.u[i] * geo.u[i] + (geo.z[i] - zc) * (geo.z[i] - zc));
  }
  void draw(uint32_t ms, CRGB *out) override {
    for (int i = 0; i < NUM_LEDS; i++) out[i] = CHSV(50, 255, pos_val(wave(ms, -0.2f * r[i]), VAL));
  }
};

// Four rays turning around a point at 80 % height, in the vertical plane facing FRONT; hue by ray angle.
struct Rays : Pattern {
  static constexpr uint8_t VAL = 255;
  float ang[NUM_LEDS];
  Rays() { name = "rays"; }
  void start() override {
    const float zc = geo.zmin + 0.8f * (geo.zmax - geo.zmin);
    for (int i = 0; i < NUM_LEDS; i++) ang[i] = atan2f(geo.u[i], geo.z[i] - zc);
  }
  void draw(uint32_t ms, CRGB *out) override {
    for (int i = 0; i < NUM_LEDS; i++)
      out[i] = CHSV((uint8_t)(ang[i] * (128.0f / (float)M_PI)), 255, pos_val(wave(ms, 4.0f * ang[i]), VAL));
  }
};

static Stripes stripes_pattern;
static Windmill windmill_pattern;
static Fireworks fireworks_pattern;
static Spiral spiral_pattern;
static FallingRings rings_pattern;
static Splash splash_pattern;
static Rays rays_pattern;
static Pattern *const PATTERNS[] = {&stripes_pattern, &windmill_pattern, &fireworks_pattern, &spiral_pattern,
                                    &rings_pattern, &splash_pattern, &rays_pattern};
constexpr uint8_t NUM_PATTERNS = sizeof(PATTERNS) / sizeof(PATTERNS[0]);
