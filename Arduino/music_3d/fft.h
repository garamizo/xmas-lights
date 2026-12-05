// fft.h -- portable 2048-point real FFT magnitude (host and ESP32). No Arduino/IDF includes.
// Iterative radix-2 on 1024 complex points plus a real-split post-pass; twiddles are built once.
#pragma once
#include <math.h>
#include <stdint.h>

namespace fft {

constexpr int kN = 2048;   // real input length
constexpr int kM = kN / 2; // complex points

struct Tables {
  float cos_m[kM / 2], sin_m[kM / 2];  // exp(-2 pi i k / M), k < M/2 (butterflies)
  float cos_n[kM], sin_n[kM];          // exp(-2 pi i k / N), k < M (real split)
  uint16_t rev[kM];                    // bit reversal
  Tables() {
    const double pi = 3.14159265358979323846;
    for (int k = 0; k < kM / 2; k++) {
      cos_m[k] = (float)cos(2 * pi * k / kM);
      sin_m[k] = (float)-sin(2 * pi * k / kM);
    }
    for (int k = 0; k < kM; k++) {
      cos_n[k] = (float)cos(2 * pi * k / kN);
      sin_n[k] = (float)-sin(2 * pi * k / kN);
    }
    for (int i = 0; i < kM; i++) {
      int r = 0;
      for (int b = 0; b < 10; b++) r |= ((i >> b) & 1) << (9 - b);
      rev[i] = (uint16_t)r;
    }
  }
};

inline const Tables& tables() {
  static const Tables t;
  return t;
}

// x: 2048 real samples; mag: bins 0..1023 (no Nyquist). x is not modified.
inline void rfft_mag(const float* x, float* mag) {
  const Tables& T = tables();
  static float re[kM], im[kM];  // not reentrant (one audio task); keeps the stack small
  for (int i = 0; i < kM; i++) {
    re[T.rev[i]] = x[2 * i];
    im[T.rev[i]] = x[2 * i + 1];
  }
  for (int len = 2; len <= kM; len <<= 1) {
    const int half = len >> 1, step = kM / len;
    for (int s = 0; s < kM; s += len) {
      for (int j = 0; j < half; j++) {
        const float c = T.cos_m[j * step], sn = T.sin_m[j * step];
        float* ar = &re[s + j];
        float* ai = &im[s + j];
        float* br = &re[s + j + half];
        float* bi = &im[s + j + half];
        const float tr = *br * c - *bi * sn, ti = *br * sn + *bi * c;
        *br = *ar - tr;
        *bi = *ai - ti;
        *ar += tr;
        *ai += ti;
      }
    }
  }
  // X[k] = Xe + W^k Xo, Xe = (Z[k] + conj Z[M-k]) / 2, Xo = (Z[k] - conj Z[M-k]) / (2i)
  for (int k = 0; k < kM; k++) {
    const int m = (kM - k) & (kM - 1);
    const float er = 0.5f * (re[k] + re[m]), ei = 0.5f * (im[k] - im[m]);
    const float dr = 0.5f * (re[k] - re[m]), di = 0.5f * (im[k] + im[m]);
    const float orr = di, oi = -dr;  // (dr + i di) / i
    const float xr = er + T.cos_n[k] * orr - T.sin_n[k] * oi;
    const float xi = ei + T.cos_n[k] * oi + T.sin_n[k] * orr;
    mag[k] = sqrtf(xr * xr + xi * xi);
  }
}

}  // namespace fft

inline void rfft_mag(const float* x, float* mag) { fft::rfft_mag(x, mag); }
