// Playlist engine: shuffled rounds, 30 s runs, 1.5 s crossfades. No Arduino/ESP32 API: compiles on the host too.
// All elapsed times use unsigned 32-bit subtraction (now - t0), so millis() wrap is harmless.
#pragma once
#include <stdint.h>
#include <FastLED.h>
#include "geometry.h"

struct Pattern {
  const char *name;
  virtual void start() = 0;                         // called once per run
  virtual void draw(uint32_t ms, CRGB *out) = 0;    // ms since this run's start; out cleared to black by the caller
};

constexpr uint32_t RUN_MS = 30000, FADE_MS = 1500;

class Show {
 public:
  // At most 16 patterns (order_); patterns.h static_asserts its list, this clamp guards other callers.
  Show(Pattern *const *patterns, uint8_t n) : pats_(patterns), n_(n > 16 ? 16 : n) {}

  // Overlay only: out is cleared inside.
  void frame(uint32_t now, CRGB *out) {
    if (!begun_) {
      begun_ = true;
      shuffle_();
      cur_ = order_[0];
      pos_ = 0;
      pats_[cur_]->start();
      t_cur_ = t_rot_ = now;
    }
    if (inc_ < 0 && !held_ && now - t_rot_ >= RUN_MS) begin_fade_(now);
    static CRGB a[NUM_LEDS], b[NUM_LEDS];
    fill_solid(a, NUM_LEDS, CRGB::Black);
    if (inc_ < 0) {
      pats_[cur_]->draw(now - t_cur_, a);
      for (int i = 0; i < NUM_LEDS; i++) out[i] = a[i];
      return;
    }
    if (now - t_in_ >= FADE_MS) {  // promote: state survives, no restart
      cur_ = inc_; inc_ = -1; t_cur_ = t_in_;
      t_rot_ = release_in_fade_ ? t_rel_ : t_in_;  // a release during the fade is the later of the two
      release_in_fade_ = false;
      pats_[cur_]->draw(now - t_cur_, a);
      for (int i = 0; i < NUM_LEDS; i++) out[i] = a[i];
      return;
    }
    fill_solid(b, NUM_LEDS, CRGB::Black);
    const uint32_t w32 = (now - t_in_) * 255u / FADE_MS;
    const fract8 w = w32 > 255 ? 255 : (fract8)w32;
    pats_[cur_]->draw(now - t_cur_, a);
    pats_[inc_]->draw(now - t_in_, b);
    for (int i = 0; i < NUM_LEDS; i++) out[i] = blend(a[i], b[i], w);
  }

  const Pattern *current() const { return begun_ ? pats_[cur_] : nullptr; }
  const Pattern *incoming() const { return inc_ >= 0 ? pats_[inc_] : nullptr; }
  // When the current pattern came on screen (its start(): the crossfade in began); now - run_start() is its
  // on-screen time. 0 before the first frame().
  uint32_t run_start() const { return t_cur_; }

  // While held, the rotation never starts a crossfade (one already running completes and promotes).
  // Release: the current pattern gets a fresh RUN_MS from now, without restarting (t_cur_ untouched);
  // during a fade the release time is kept for the promotion. Repeating the current state is a no-op.
  void hold(bool on, uint32_t now) {
    if (on == held_) return;
    held_ = on;
    if (on) return;
    if (inc_ >= 0) { release_in_fade_ = true; t_rel_ = now; }
    else t_rot_ = now;
  }
  bool held() const { return held_; }

  // Crossfade to the next pattern in the shuffled order now, exactly as the timer does, held or not.
  // Ignored during a crossfade (the order is not consumed) and before the first frame().
  void next(uint32_t now) {
    if (!begun_ || inc_ >= 0) return;
    begin_fade_(now);
  }

 private:
  // The rotation step (timer and next()): with one pattern restart it, else start the crossfade to the next.
  void begin_fade_(uint32_t now) {
    if (n_ == 1) {
      pats_[cur_]->start();
      t_cur_ = t_rot_ = now;
      return;
    }
    if (++pos_ >= n_) {
      shuffle_();
      pos_ = 0;
      if (order_[0] == cur_) { uint8_t t = order_[0]; order_[0] = order_[1]; order_[1] = t; }
    }
    inc_ = order_[pos_];
    pats_[inc_]->start();
    t_in_ = now;
  }
  void shuffle_() {
    for (uint8_t i = 0; i < n_; i++) order_[i] = i;
    for (uint8_t k = n_; k > 1; k--) {  // Fisher-Yates
      uint8_t j = random8(k);
      uint8_t t = order_[k - 1]; order_[k - 1] = order_[j]; order_[j] = t;
    }
  }
  Pattern *const *pats_;
  uint8_t n_;
  uint8_t order_[16];
  uint8_t pos_ = 0;
  int8_t cur_ = 0, inc_ = -1;
  bool begun_ = false, held_ = false, release_in_fade_ = false;
  // t_cur_: animation clock (current run's start()); t_rot_: rotation clock (RUN_MS counts from it).
  // Without hold()/next(), t_rot_ == t_cur_ always.
  uint32_t t_cur_ = 0, t_rot_ = 0, t_in_ = 0, t_rel_ = 0;
};

// ---- background, topper, compositing ----
constexpr CRGB GLOW = CRGB(40, 18, 3);  // under everything, every frame (tunable; mean output ~0.08)

// Gold twinkle on bulbs with h >= 0.9, added over every pattern. Adds nothing elsewhere.
// Time phase: uint8_t((now >> 4) + offset). Truncating a power-of-two shift of now to 8 bits is
// continuous across the 2^32 wrap (2^32 is a multiple of 2^4 * 2^8); no float division of now.
static void draw_star(uint32_t now, CRGB *out) {
  for (int i = 0; i < NUM_LEDS; i++) {
    if (geo.h[i] < 0.9f) continue;
    const uint8_t phase = (uint8_t)((now >> 4) + (uint8_t)(i * 37));
    const uint8_t v = scale8(cubicwave8(phase), 200);
    out[i] += CRGB(v, scale8(v, 150), scale8(v, 20));  // gold
  }
}

// glow, then an overlay, then the star, with saturating adds. The one compositing path (firmware and host tests).
static void compose_over(uint32_t now, const CRGB *overlay, CRGB *leds) {
  fill_solid(leds, NUM_LEDS, GLOW);
  for (int i = 0; i < NUM_LEDS; i++) leds[i] += overlay[i];
  draw_star(now, leds);
}

static void compose(Show &show, uint32_t now, CRGB *leds) {
  static CRGB overlay[NUM_LEDS];
  show.frame(now, overlay);
  compose_over(now, overlay, leds);
}
