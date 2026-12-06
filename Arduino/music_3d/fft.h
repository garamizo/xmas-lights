// fft.h -- kN-point real FFT magnitude. Portable radix-2 on kN / 2 complex points plus a real-split
// post-pass (host and reference); on the ESP32 (ESP_PLATFORM) the complex FFT runs in Espressif's
// assembly-optimised ESP-DSP routine instead (several times faster), with the same real split.
#pragma once
#include <math.h>
#include <stdint.h>

#if defined(ESP_PLATFORM)
#include <dsps_fft2r.h>  // ESP-DSP, prebuilt in the Arduino-ESP32 3.x libraries
#include <sdkconfig.h>
#include <stdio.h>
#endif

namespace fft {

constexpr int kN = 1024;   // real input length (music::kFrame; checked in beat_tracker.cpp)
constexpr int kM = kN / 2; // complex points
static_assert(kM >= 2 && (kM & (kM - 1)) == 0, "radix-2: kM must be a power of two");

constexpr int log2i(int n) { return n > 1 ? 1 + log2i(n / 2) : 0; }
constexpr int kLogM = log2i(kM);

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
      for (int b = 0; b < kLogM; b++) r |= ((i >> b) & 1) << (kLogM - 1 - b);
      rev[i] = (uint16_t)r;
    }
  }
};

inline const Tables& tables() {
  static const Tables t;
  return t;
}

// x: kN real samples; mag: bins 0..kM-1 (no Nyquist). x is not modified.
inline void rfft_mag_portable(const float* x, float* mag) {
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

#if defined(ESP_PLATFORM)
#if defined(CONFIG_DSP_MAX_FFT_SIZE)
static_assert(CONFIG_DSP_MAX_FFT_SIZE >= kM, "ESP-DSP is built for smaller FFTs than the tracker's");
#endif
// Board path: the kM-point complex FFT of z[i] = x[2i] + i x[2i+1] by ESP-DSP (natural order in,
// bit-reversed out, then reordered), then the same real split as above. Measured on the board against
// rfft_mag_portable (TRACKER_PROFILE bench): max difference 2.2e-7 of the peak magnitude (at kN 1024).
// ESP-DSP failing (it cannot once the size check above passes) is logged and gives zero spectra: no
// portable fallback, whose tables would cost ~10 kB of RAM the WiFi stack needs.
inline void rfft_mag(const float* x, float* mag) {
  static float w[kM];         // ESP-DSP twiddle table (static: no heap)
  static float z[2 * kM];     // interleaved re, im
  static float cos_n[kM], sin_n[kM];
  static bool ready = false;
  static bool ok = false;
  if (!ready) {
    ok = dsps_fft2r_init_fc32(w, kM) == ESP_OK;
    if (!ok) printf("fft: ESP-DSP init failed: the tracker gets zero spectra\n");
    const double pi = 3.14159265358979323846;
    for (int k = 0; k < kM; k++) {
      cos_n[k] = (float)cos(2 * pi * k / kN);
      sin_n[k] = (float)-sin(2 * pi * k / kN);
    }
    ready = true;
  }
  if (!ok) {
    for (int k = 0; k < kM; k++) mag[k] = 0.f;
    return;
  }
  for (int i = 0; i < kN; i++) z[i] = x[i];
  if (dsps_fft2r_fc32(z, kM) != ESP_OK) {
    for (int k = 0; k < kM; k++) mag[k] = 0.f;
    return;
  }
  dsps_bit_rev_fc32(z, kM);
  for (int k = 0; k < kM; k++) {
    const int m = (kM - k) & (kM - 1);
    const float rk = z[2 * k], ik = z[2 * k + 1], rm = z[2 * m], im = z[2 * m + 1];
    const float er = 0.5f * (rk + rm), ei = 0.5f * (ik - im);
    const float dr = 0.5f * (rk - rm), di = 0.5f * (ik + im);
    const float orr = di, oi = -dr;
    const float xr = er + cos_n[k] * orr - sin_n[k] * oi;
    const float xi = ei + cos_n[k] * oi + sin_n[k] * orr;
    mag[k] = sqrtf(xr * xr + xi * xi);
  }
}
#else
inline void rfft_mag(const float* x, float* mag) { rfft_mag_portable(x, mag); }
#endif

}  // namespace fft

inline void rfft_mag(const float* x, float* mag) { fft::rfft_mag(x, mag); }
