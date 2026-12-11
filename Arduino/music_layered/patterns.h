// Pattern list. No Arduino/ESP32 API: compiles on the host too. Randomness: FastLED random8/random16 in start()
// only; particle patterns spawn from their own Rng (seeded in start()), so the playlist's other patterns and the
// frame rate cannot change which numbers a spawn gets.
// Time: patterns get animation ms since their own start, scaled by Show::set_speed (music_layered runs at 50 %;
// up to 400 % allowed): <= ~31.5 s x the speed in the playlist, minutes while music_layered holds a pattern for a
// song (its cap: 4 min + the 1.5 s fade out, x the speed). The arithmetic stays fine there: (float)ms is exact,
// phases stay small enough for float, schedules use wrap-safe uint32 differences, colour cycles repeat.
// Never multiply raw millis().
#pragma once
#include "show.h"

// Uniform in [lo, hi] (inclusive), from FastLED's generator.
static inline uint16_t rand_range(uint16_t lo, uint16_t hi) { return lo + random16(hi - lo + 1); }

// Per-pattern xorshift32 generator for particle spawns.
struct Rng {
  uint32_t s = 1;
  void seed(uint16_t v) { s = 0x9E3779B9u ^ ((uint32_t)v << 16) ^ v; if (!s) s = 1; }
  uint32_t next() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
  uint16_t below(uint16_t n) { return (uint16_t)(((next() >> 16) * (uint32_t)n) >> 16); }   // [0, n)
  uint16_t range(uint16_t lo, uint16_t hi) { return lo + below(hi - lo + 1); }               // [lo, hi]
};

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
    const float phase = (float)ms * LEN / period_ms;  // ~2.4e4 at 4 min: float keeps ~0.002 of a 25-unit stripe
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
  Rng rng;
  Fireworks() { name = "fireworks"; }
  void start() override {
    for (auto &p : b) p.alive = false;
    rng.seed(random16());
    next_ms = rng.range(500, 1500);
  }
  void spawn_due_(uint32_t ms) {
    while ((uint32_t)(ms - next_ms) < 0x80000000u) {   // next_ms <= ms
      Burst nb{true, next_ms, rng.below(NUM_LEDS), (uint8_t)rng.below(256)};
      next_ms += rng.range(800, 1600);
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
// an intentional change). w = pi rad/s as the original; t from ms since the run start (minutes at most: ~760 rad
// at 4 min, float is exact enough).
static inline float wave(uint32_t ms, float field) { return sinf((float)ms * (float)M_PI / 1000.0f + field); }
static inline uint8_t pos_val(float b, uint8_t val) { return b > 0 ? (uint8_t)(b * (float)val) : 0; }

// Rainbow spiral: hue follows the azimuth (drifting with time), bright bands wind around the tree.
// Random per run: hue offset and turning direction.
struct Spiral : Pattern {
  static constexpr uint8_t VAL = 255;
  uint8_t hue0;
  float dir;
  Spiral() { name = "spiral"; }
  void start() override {
    hue0 = random8();
    dir = random8(2) ? 1.0f : -1.0f;
  }
  void draw(uint32_t ms, CRGB *out) override {
    const uint8_t drift = (uint8_t)(ms / 40);
    for (int i = 0; i < NUM_LEDS; i++) {
      const uint8_t hue = (uint8_t)(hue0 + (uint8_t)(int)(geo.angle[i] * (128.0f / (float)M_PI)) + drift);
      out[i] = CHSV(hue, 255, pos_val(wave(ms, dir * 3.0f * geo.angle[i]), VAL));
    }
  }
};

// Random per run (gold rings, Splash): a gold hue and the wave's phase.
static inline uint8_t gold_hue() { return (uint8_t)rand_range(42, 56); }
static inline float rand_phase() { return (float)random16() * (2.0f * (float)M_PI / 65536.0f); }

// Gold rings (about 2.5 over the height) sliding down the tree.
struct FallingRings : Pattern {
  static constexpr uint8_t VAL = 255;
  uint8_t hue;
  float phase;
  FallingRings() { name = "rings"; }
  void start() override { hue = gold_hue(); phase = rand_phase(); }
  void draw(uint32_t ms, CRGB *out) override {
    for (int i = 0; i < NUM_LEDS; i++)
      out[i] = CHSV(hue, 255, pos_val(wave(ms, phase + 2.5f * 2.0f * (float)M_PI * geo.h[i]), VAL));
  }
};

// Gold rings expanding outward from a point at 80 % height, in the vertical plane facing FRONT.
struct Splash : Pattern {
  static constexpr uint8_t VAL = 255;
  float r[NUM_LEDS], phase;
  uint8_t hue;
  Splash() { name = "splash"; }
  void start() override {
    const float zc = geo.zmin + 0.8f * (geo.zmax - geo.zmin);
    for (int i = 0; i < NUM_LEDS; i++) r[i] = sqrtf(geo.u[i] * geo.u[i] + (geo.z[i] - zc) * (geo.z[i] - zc));
    hue = gold_hue(); phase = rand_phase();
  }
  void draw(uint32_t ms, CRGB *out) override {
    for (int i = 0; i < NUM_LEDS; i++) out[i] = CHSV(hue, 255, pos_val(wave(ms, phase - 0.2f * r[i]), VAL));
  }
};

// Four rays turning around a point at 80 % height, in the vertical plane facing FRONT; hue by ray angle.
// Random per run: hue offset and turning direction.
struct Rays : Pattern {
  static constexpr uint8_t VAL = 255;
  float ang[NUM_LEDS], dir;
  uint8_t hue0;
  Rays() { name = "rays"; }
  void start() override {
    const float zc = geo.zmin + 0.8f * (geo.zmax - geo.zmin);
    for (int i = 0; i < NUM_LEDS; i++) ang[i] = atan2f(geo.u[i], geo.z[i] - zc);
    hue0 = random8();
    dir = random8(2) ? 1.0f : -1.0f;
  }
  void draw(uint32_t ms, CRGB *out) override {
    for (int i = 0; i < NUM_LEDS; i++)
      out[i] = CHSV((uint8_t)(hue0 + (uint8_t)(int)(ang[i] * (128.0f / (float)M_PI))), 255, pos_val(wave(ms, dir * 4.0f * ang[i]), VAL));
  }
};

// Red and white candy-cane stripes winding up the tree (angle + k * h), turning slowly. White is dimmed for the budget.
// Random per run: starting phase and turning direction.
struct CandyCane : Pattern {
  static constexpr float PAIRS = 4.0f, TWIST = 2.0f, SPEED = 0.3f;   // stripe pairs around, pair shifts over the height, pairs per second
  static constexpr uint8_t RED = 200, WHITE = 55;
  float phase0, dir;
  CandyCane() { name = "candycane"; }
  void start() override {
    phase0 = (float)random16() / 65536.0f;
    dir = random8(2) ? 1.0f : -1.0f;
  }
  void draw(uint32_t ms, CRGB *out) override {
    const float shift = phase0 + dir * (float)ms * 0.001f * SPEED;   // ~72 at 4 min: float is exact enough
    for (int i = 0; i < NUM_LEDS; i++) {
      float p = geo.angle[i] * (PAIRS * 0.5f / (float)M_PI) + TWIST * geo.h[i] - shift;
      p -= floorf(p);
      if (p < 0.4f) out[i] = CRGB(RED, 0, 0);
      else if (p >= 0.5f && p < 0.9f) out[i] = CRGB(WHITE, WHITE, WHITE);   // dark 10 % gaps between stripes
    }
  }
};

// Flames: noise rising through HeatColors_p, strongest at the bottom (scaled by 1 - h). Random per run: noise offset.
struct Fire : Pattern {
  static constexpr uint8_t VAL = 150;
  uint16_t ox, oy, oz;
  Fire() { name = "fire"; }
  void start() override { ox = random16(); oy = random16(); oz = random16(); }
  void draw(uint32_t ms, CRGB *out) override {
    const int32_t rise = (int32_t)(ms * 3u / 2u);   // noise units per ms * 1.5; the 16-bit noise coordinate wraps seamlessly
    for (int i = 0; i < NUM_LEDS; i++) {
      const uint16_t nx = (uint16_t)(ox + (uint16_t)(int)((geo.x[i] + 64.0f) * 40.0f));
      const uint16_t ny = (uint16_t)(oy + (uint16_t)(int)((geo.y[i] + 64.0f) * 40.0f));
      const uint16_t nz = (uint16_t)(oz + (uint16_t)(int32_t)((int32_t)(geo.z[i] * 40.0f) - rise));
      const uint8_t n = inoise8(nx, ny, nz);
      const uint8_t heat = (uint8_t)(int)(fminf(220.0f, (float)qsub8(n, 60) * 4.0f) * (1.0f - geo.h[i]));   // noise sits near 128: stretch it
      out[i] = ColorFromPalette(HeatColors_p, heat, scale8(heat, VAL));
    }
  }
};

// Slow coloured clouds drifting through the tree; one palette and noise offset per run.
struct Clouds : Pattern {
  static constexpr uint8_t VAL = 150;
  CRGBPalette16 pal;
  uint16_t ox, oy, oz;
  Clouds() { name = "clouds"; }
  void start() override {
    switch (random8(3)) {
      case 0: pal = OceanColors_p; break;
      case 1: pal = ForestColors_p; break;
      default: pal = PartyColors_p; break;
    }
    ox = random16(); oy = random16(); oz = random16();
  }
  void draw(uint32_t ms, CRGB *out) override {
    const uint16_t drift = (uint16_t)(ms / 8u);
    for (int i = 0; i < NUM_LEDS; i++) {
      const uint16_t nx = (uint16_t)(ox + (uint16_t)(int)((geo.x[i] + 64.0f) * 12.0f));
      const uint16_t ny = (uint16_t)(oy + (uint16_t)(int)((geo.y[i] + 64.0f) * 12.0f));
      const uint16_t nz = (uint16_t)(oz + (uint16_t)(int)(geo.z[i] * 12.0f));
      const uint8_t n = inoise8((uint16_t)(nx + drift), ny, nz);
      out[i] = ColorFromPalette(pal, n, scale8(n, VAL));
    }
  }
};

// Falling white flakes (30 at a time, one new flake every FALL_MS / 30) over random bulb columns. Randomness
// only at spawn, in schedule order: draws and look do not depend on the frame rate.
struct Snowfall : Pattern {
  static constexpr uint8_t N = 30, VAL = 150;
  static constexpr uint32_t FALL_MS = 6000, GAP_MS = FALL_MS / N;
  static constexpr float RADIUS = 7.0f;
  struct Flake { uint32_t spawn_ms; uint16_t bulb; };
  Flake f[N];
  uint32_t next_ms;
  uint8_t slot;
  Rng rng;
  Snowfall() { name = "snow"; }
  void start() override {
    rng.seed(random16());
    for (uint8_t k = 0; k < N; k++) f[k] = Flake{(uint32_t)(0u - (uint32_t)(N - 1 - k) * GAP_MS), rng.below(NUM_LEDS)};
    next_ms = GAP_MS; slot = 0;
  }
  void draw(uint32_t ms, CRGB *out) override {
    while ((uint32_t)(ms - next_ms) < 0x80000000u) {   // next_ms <= ms
      f[slot] = Flake{next_ms, rng.below(NUM_LEDS)};
      slot = (slot + 1) % N;
      next_ms += GAP_MS;
    }
    const float span = geo.zmax - geo.zmin;
    for (const Flake &fl : f) {
      const uint32_t age = ms - fl.spawn_ms;
      if (age >= FALL_MS) continue;
      const float fz = geo.zmax + 4.0f - (span + 8.0f) * (float)age / (float)FALL_MS;
      const float fx = geo.x[fl.bulb], fy = geo.y[fl.bulb];
      for (int i = 0; i < NUM_LEDS; i++) {
        const float dz = geo.z[i] - fz;
        if (fabsf(dz) >= RADIUS) continue;
        const float dx = geo.x[i] - fx, dy = geo.y[i] - fy;
        const float v = tri(sqrtf(dx * dx + dy * dy + dz * dz), RADIUS);
        if (v > 0) { const uint8_t b = (uint8_t)(v * VAL); out[i] += CRGB(b, b, b); }
      }
    }
  }
};

// The tree fills with one colour from the bottom, then drains; a new hue each cycle. Four random hues per run,
// walked back and forth (0 1 2 3 2 1 0 1 ...): neighbours always differ, however long the run.
struct FillDrain : Pattern {
  static constexpr uint32_t HALF_MS = 5000;   // one rise or one drain
  static constexpr uint8_t CYCLES = 4, VAL = 110;
  uint8_t hue[CYCLES];
  FillDrain() { name = "fill"; }
  void start() override {
    hue[0] = random8();
    for (uint8_t k = 1; k < CYCLES; k++) hue[k] = hue[k - 1] + 40 + random8(176);   // always a visibly new colour
  }
  void draw(uint32_t ms, CRGB *out) override {
    const uint32_t cyc = ms / (2 * HALF_MS), t = ms % (2 * HALF_MS);
    const float up = t < HALF_MS ? (float)t / HALF_MS : (float)(2 * HALF_MS - t) / HALF_MS;
    const float level = up * 1.1f;   // overshoot so the top bulbs fully light
    const uint32_t k = cyc % (2 * CYCLES - 2);
    const uint8_t hu = hue[k < CYCLES ? k : 2 * CYCLES - 2 - k];
    for (int i = 0; i < NUM_LEDS; i++) {
      float v = (level - geo.h[i]) * 8.0f;   // soft edge
      v = v < 0 ? 0 : (v > 1 ? 1 : v);
      out[i] = CHSV(hu, 255, (uint8_t)(v * VAL));
    }
  }
};

static Stripes stripes_pattern;
static Windmill windmill_pattern;
static Fireworks fireworks_pattern;
static Spiral spiral_pattern;
static FallingRings rings_pattern;
static Splash splash_pattern;
static Rays rays_pattern;
static CandyCane candycane_pattern;
static Fire fire_pattern;
static Clouds clouds_pattern;
static Snowfall snow_pattern;
static FillDrain fill_pattern;
static Pattern *const PATTERNS[] = {&stripes_pattern, &windmill_pattern, &fireworks_pattern, &spiral_pattern,
                                    &rings_pattern, &splash_pattern, &rays_pattern, &candycane_pattern, &fire_pattern,
                                    &clouds_pattern, &snow_pattern, &fill_pattern};
constexpr uint8_t NUM_PATTERNS = sizeof(PATTERNS) / sizeof(PATTERNS[0]);
static_assert(NUM_PATTERNS <= 16, "Show's shuffle order holds at most 16 patterns");
