// wave_frozen.h -- the pre-refactor reference for test_render_matches_frozen: a verbatim copy of
// Arduino/music_3d/wave.h at f0836c5 with the namespace renamed music -> frozen. Never edit this file.
// wave.h -- the "wave" light show, the calm show and their mix (header-only, portable: no Arduino/IDF
// includes). Twin of `xmas_lights.music.wave_colors` / `calm_colors` / `ShowMix`; the wave reproduces the
// spike's `beatlab.colors(..., "wave")` (no off-beats) and, with strength 1, matches it exactly.
// Absolute times are int64 microseconds; only differences are converted to float (float32 seconds lose
// 0.3 s steps after ~100 days of uptime).
#pragma once
#include <math.h>
#include <stdint.h>

namespace frozen {

constexpr int64_t kNever = INT64_MIN;  // `last_beat_us` before the first beat; a gate edge not seen yet

// What the audio task publishes every hop (one-slot mailbox). The two edge times are capture times.
struct ShowStatus {
  float level_dbfs;
  bool gate_open, calm, stopped;
  int64_t gate_opened_us, gate_closed_us;
};

// The status when capture is unavailable: silent, gate closed since `stopped_us`, calm, not stopped.
inline ShowStatus safe_status(int64_t stopped_us) {
  ShowStatus s = {-120.f, false, true, false, kNever, stopped_us};
  return s;
}

// The wave/calm blend (m: 1 = calm, 0 = wave) and the loudness breath. Stepped once per render instant.
struct ShowMix {
  float m = 1;  // boot starts calm (steady warm white)
  float breath = 0;
  // Rules for m, the first that matches, then clamped 0..1:
  //   stopped: m += dt / 0.25;  quiet (gate closed >= 3 s, no beat since) or calm: m += dt / 1.5;
  //   a beat at or after the gate last reopened (>=): m -= dt / 0.3.
  // `last_beat_us` is the newest beat's capture time (kNever before the first); the edges come from the
  // status (capture time). The breath follows the loudness with a 1 s time constant and is never reset.
  // dt = time since the previous update; the first update has dt = 0.
  // A closed gate with no close edge and no beat yet (ref = kNever) counts as quiet immediately: boot (and
  // capture unavailable before any hop) is already m = 1 and calm, so nothing waits 3 s there.
  void update(int64_t now_us, const ShowStatus& st, int64_t last_beat_us) {
    const float dt = started_ ? (float)(now_us - prev_us_) * 1e-6f : 0.f;
    started_ = true;
    prev_us_ = now_us;
    const int64_t ref = st.gate_closed_us > last_beat_us ? st.gate_closed_us : last_beat_us;
    const bool quiet = !st.gate_open && (ref == kNever || now_us - ref >= 3000000);
    if (st.stopped) m += dt / 0.25f;
    else if (quiet || st.calm) m += dt / 1.5f;
    else if (last_beat_us != kNever && last_beat_us >= st.gate_opened_us) m -= dt / 0.3f;
    m = m < 0 ? 0 : (m > 1 ? 1 : m);
    const float loud = st.gate_open ? fminf(1.f, fmaxf(0.f, (st.level_dbfs + 50.f) / 30.f)) : 0.f;
    breath += (loud - breath) * fminf(1.f, dt);
  }

 private:
  bool started_ = false;
  int64_t prev_us_ = 0;
};

class WaveShow {
 public:
  // A beat event (capture time t_us; strength 0..1, the event's own, no default: a forgotten argument would
  // draw every beat at full strength). `period_s` is the tracker's last tempo (the event's own
  // period_s, gated beats included); it sets the downbeat band's speed.
  void on_beat(int64_t t_us, bool downbeat, float period_s, float strength) {
    for (int k = 0; k < 2; k++) {
      beat_[k] = beat_[k + 1];
      str_[k] = str_[k + 1];
    }
    beat_[2] = t_us;
    str_[2] = strength;
    if (nbeat_ < 3) nbeat_++;
    if (downbeat) {
      down_us_ = t_us;
      down_s_ = strength;
      bars_++;
    }
    period_ = period_s;
  }

  // Colours (0..1, clipped) of the n bulbs at now_us: (1 - m) wave + m calm. pos: int8 x, y, z (z up).
  void render(int64_t now_us, const int8_t (*pos)[3], int n, const ShowMix& mix, float (*rgb)[3]) const {
    int zmax = 1;
    for (int i = 0; i < n; i++) zmax = pos[i][2] > zmax ? pos[i][2] : zmax;
    float col[3];
    hsv(hues()[bars_ % 4], 0.9f, col);
    const float m = mix.m;

    // downbeat band, scaled by the last downbeat's strength
    float band_gain = 0, h = 0;
    if (bars_ > 0) {
      const float a = (float)(now_us - down_us_) * 1e-6f;
      if (a >= 0 && a < 1.6f * period_) {
        h = 0.7f * fminf(1.f, a / (1.1f * period_));
        band_gain = (0.15f + 0.85f * down_s_) * powf(1.f - a / (1.6f * period_), 1.5f);
      }
    }
    // bursts: the last 3 beats younger than kBurstS; radius and brightness scale with the beat's strength
    struct Burst { int c; float r, life, core; } b[3];
    int nb = 0;
    for (int k = 3 - nbeat_; k < 3; k++) {
      const float a = (float)(now_us - beat_[k]) * 1e-6f;
      if (a < 0 || a >= kBurstS) continue;
      const float l = 1.f - a / kBurstS, sf = 0.12f + 0.88f * str_[k];
      b[nb++] = {burst_centre(beat_[k], n), 32.f * (1.f - expf(-a / 0.18f)) * (0.6f + 0.4f * str_[k]),
                 l * l * sf, expf(-a / 0.08f) * sf};
    }
    // calm show: the band phase is (now mod 8 s) / 8 s from integer microseconds (long uptimes)
    const int64_t period_us = 8000000;
    const float phase = (float)(((now_us % period_us) + period_us) % period_us) / (float)period_us;
    const float k_calm = 1.f + 0.25f * mix.breath;

    const float base[3] = {0.02f + 0.05f * col[0], 0.02f + 0.05f * col[1], 0.02f + 0.05f * col[2]};
    const float warm[3] = {1.0f * 0.6f, 0.62f * 0.6f, 0.25f * 0.6f};
    for (int i = 0; i < n; i++) {
      const float zn = (float)pos[i][2] / (float)zmax;
      float w[3] = {0, 0, 0};
      if (m < 1.f) {
        float o[3] = {base[0], base[1], base[2]};
        if (band_gain > 0) {
          const float u = (zn - h) / 0.09f;
          const float g = band_gain * (expf(-u * u) + (zn < h ? 0.35f : 0.f));
          for (int c = 0; c < 3; c++) o[c] += g * col[c];
        }
        for (int j = 0; j < nb; j++) {
          const int8_t* p = pos[b[j].c];
          const float dx = (float)(pos[i][0] - p[0]), dy = (float)(pos[i][1] - p[1]),
                      dz = (float)(pos[i][2] - p[2]);
          const float d = sqrtf(dx * dx + dy * dy + dz * dz);
          const float s = (d - b[j].r) / 6.f, q = d / 8.f;
          const float g = 1.5f * (expf(-s * s) * b[j].life + expf(-q * q) * b[j].core);
          for (int c = 0; c < 3; c++) o[c] += g * (0.6f * col[c] + 0.4f);
        }
        for (int c = 0; c < 3; c++) w[c] = fminf(1.f, fmaxf(0.f, o[c]));
      }
      float s3 = 0;
      if (m > 0.f) {
        const float sn = sinf(6.28318530717958647692f * (0.8f * zn - phase));
        s3 = sn > 0 ? sn * sn * sn : 0.f;
      }
      for (int c = 0; c < 3; c++) {
        const float calm = m > 0.f ? fminf(1.f, k_calm * warm[c] + 0.35f * s3 * mix.breath * col[c]) : 0.f;
        rgb[i][c] = (1.f - m) * w[c] + m * calm;
      }
    }
  }

  // Bulb index of a beat's burst: hash of the capture time in ms (64-bit: ms * 2654435761 wraps mod
  // 2^64, which keeps the low 32 bits the hash uses).
  static int burst_centre(int64_t t_us, int n) {
    const uint64_t ms = (uint64_t)llround((double)t_us / 1000.0);
    return (int)((((ms * 2654435761ull) & 0xffffffffull) * (uint64_t)n) >> 32);
  }

 private:
  static constexpr float kBurstS = 0.9f;
  // red, green, gold, ice blue: one per bar. Function-local: a static constexpr array member would be
  // ODR-used by indexing, which needs an out-of-class definition before C++17.
  static const float* hues() {
    static const float kHues[4] = {0.0f, 0.33f, 0.12f, 0.58f};
    return kHues;
  }
  static void hsv(float h, float s, float* rgb) {  // spike's _hsv with v = 1
    static const float k0[3] = {5, 3, 1};
    for (int c = 0; c < 3; c++) {
      const float k = fmodf(k0[c] + h * 6.f, 6.f);
      rgb[c] = 1.f - s * fminf(1.f, fmaxf(0.f, fminf(k, 4.f - k)));
    }
  }
  int64_t beat_[3] = {0, 0, 0};  // the last 3 beats, newest last
  float str_[3] = {1, 1, 1};     // their strengths
  int nbeat_ = 0;
  int64_t down_us_ = 0;
  float down_s_ = 1;  // the last downbeat's strength
  uint32_t bars_ = 0;  // downbeats so far
  float period_ = 0.5f;
};

}  // namespace frozen
