// wave.h -- the "wave" light show and the idle ramp (header-only, portable: no Arduino/IDF includes).
// Twin of `xmas_lights.music.wave_colors` / `IdleRamp`, which in turn reproduce the spike's
// `beatlab.colors(..., "wave")` with strength 1 and no off-beats.
// Absolute times are int64 microseconds; only differences are converted to float (float32 seconds lose
// 0.3 s steps after ~100 days of uptime).
#pragma once
#include <math.h>
#include <stdint.h>

namespace music {

class WaveShow {
 public:
  // A beat event (capture time t_us). `period_s` is the tracker's last tempo (the event's own period_s,
  // gated beats included); it sets the downbeat band's speed.
  void on_beat(int64_t t_us, bool downbeat, float period_s) {
    beat_[0] = beat_[1];
    beat_[1] = beat_[2];
    beat_[2] = t_us;
    if (nbeat_ < 3) nbeat_++;
    if (downbeat) {
      down_us_ = t_us;
      bars_++;
    }
    period_ = period_s;
  }

  // Colours (0..1, clipped, idle blend applied) of the n bulbs at now_us. pos: int8 x, y, z (z up).
  void render(int64_t now_us, const int8_t (*pos)[3], int n, float idle, float (*rgb)[3]) const {
    int zmax = 1;
    for (int i = 0; i < n; i++) zmax = pos[i][2] > zmax ? pos[i][2] : zmax;
    float col[3];
    hsv(kHues[bars_ % 4], 0.9f, col);

    // downbeat band
    float band_gain = 0, h = 0;
    if (bars_ > 0) {
      const float a = (float)(now_us - down_us_) * 1e-6f;
      if (a >= 0 && a < 1.6f * period_) {
        h = 0.7f * fminf(1.f, a / (1.1f * period_));
        band_gain = powf(1.f - a / (1.6f * period_), 1.5f);
      }
    }
    // bursts: the last 3 beats younger than kBurstS
    struct Burst { int c; float r, life, core; } b[3];
    int nb = 0;
    for (int k = 3 - nbeat_; k < 3; k++) {
      const float a = (float)(now_us - beat_[k]) * 1e-6f;
      if (a < 0 || a >= kBurstS) continue;
      const float l = 1.f - a / kBurstS;
      b[nb++] = {burst_centre(beat_[k], n), 32.f * (1.f - expf(-a / 0.18f)), l * l, expf(-a / 0.08f)};
    }

    const float base[3] = {0.02f + 0.05f * col[0], 0.02f + 0.05f * col[1], 0.02f + 0.05f * col[2]};
    const float warm[3] = {1.0f * 0.6f, 0.62f * 0.6f, 0.25f * 0.6f};
    for (int i = 0; i < n; i++) {
      float o[3] = {base[0], base[1], base[2]};
      if (band_gain > 0) {
        const float zn = (float)pos[i][2] / (float)zmax;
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
      for (int c = 0; c < 3; c++) {
        const float w = fminf(1.f, fmaxf(0.f, o[c]));
        rgb[i][c] = (1.f - idle) * w + idle * warm[c];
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
  static constexpr float kHues[4] = {0.0f, 0.33f, 0.12f, 0.58f};  // red, green, gold, ice blue: one per bar
  static void hsv(float h, float s, float* rgb) {  // spike's _hsv with v = 1
    static const float k0[3] = {5, 3, 1};
    for (int c = 0; c < 3; c++) {
      const float k = fmodf(k0[c] + h * 6.f, 6.f);
      rgb[c] = 1.f - s * fminf(1.f, fmaxf(0.f, fminf(k, 4.f - k)));
    }
  }
  int64_t beat_[3] = {0, 0, 0};  // the last 3 beats, newest last
  int nbeat_ = 0;
  int64_t down_us_ = 0;
  uint32_t bars_ = 0;  // downbeats so far
  float period_ = 0.5f;
};

// Idle show blend factor: 1 = steady warm white, 0 = the wave. Stepped once per draw frame.
struct IdleRamp {
  float idle = 1;  // boot starts idle
  static constexpr int64_t kNever = INT64_MIN;  // `last_beat_us` before the first beat
  // Idle ramps up over 1.5 s once the gate has been closed for 3 s with no beat; back down over 0.3 s
  // once a beat has arrived since the gate last opened.
  void update(int64_t now_us, bool gate_open, int64_t last_beat_us) {
    float dt = 0;
    if (!started_) {
      started_ = true;
      gate_ = gate_open;
      closed_us_ = now_us;
      opened_us_ = gate_open ? now_us : INT64_MAX;  // no beat can follow a closed gate
    } else {
      dt = (float)(now_us - prev_us_) * 1e-6f;
      if (gate_open && !gate_) opened_us_ = now_us;
      if (!gate_open && gate_) closed_us_ = now_us;
      gate_ = gate_open;
    }
    prev_us_ = now_us;
    const int64_t ref = closed_us_ > last_beat_us ? closed_us_ : last_beat_us;
    const bool quiet = !gate_open && now_us - ref >= 3000000;
    if (quiet) idle += dt / 1.5f;
    else if (last_beat_us != kNever && last_beat_us >= opened_us_) idle -= dt / 0.3f;
    idle = idle < 0 ? 0 : (idle > 1 ? 1 : idle);
  }

 private:
  bool started_ = false, gate_ = false;
  int64_t prev_us_ = 0, closed_us_ = 0, opened_us_ = 0;
};

}  // namespace music
