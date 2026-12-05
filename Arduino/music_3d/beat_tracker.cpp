// beat_tracker.cpp -- madmom lite core. See beat_tracker.h.
#include "beat_tracker.h"

#include <math.h>
#include <string.h>

#include "model_data.h"  // static const tables: include from this one .cpp only

namespace music {

static_assert(kHop == model::kHop && kFrame == model::kFrame && kBins == model::kNumBins &&
                  kBands == model::kNumBands && kFeatures == model::kNumFeatures,
              "front-end constants must match model_data.h");

FrontEnd::FrontEnd() {
  const double pi = 3.14159265358979323846;
  for (int n = 0; n < kFrame; n++) window_[n] = (float)(0.5 - 0.5 * cos(2 * pi * n / (kFrame - 1)));
  reset_ring();
  reset_diff();
  memset(mag_, 0, sizeof mag_);
  memset(feat_, 0, sizeof feat_);
}

void FrontEnd::reset_ring() {
  memset(ring_, 0, sizeof ring_);
  head_ = 0;
}

void FrontEnd::reset_diff() {
  memset(prev_, 0, sizeof prev_);
  have_prev_ = false;
}

bool FrontEnd::push_hop(const float* x441) {
  // The hop overwrites the oldest 441 samples; head_ then points at the new oldest sample.
  for (int i = 0; i < kHop; i++) {
    ring_[head_] = x441[i];
    if (++head_ == kFrame) head_ = 0;
  }
  for (int i = 0, j = head_; i < kFrame; i++) {
    frame_[i] = ring_[j] * window_[i];
    if (++j == kFrame) j = 0;
  }
  fft::rfft_mag(frame_, mag_);

  const float* w = model::fb_w;
  for (int b = 0; b < kBands; b++) {
    const float* m = mag_ + model::fb_start[b];
    const int len = model::fb_len[b];
    float s = 0.f;
    for (int k = 0; k < len; k++) s += m[k] * w[k];
    w += len;
    const float v = log10f(1.0f + s);
    feat_[b] = v;
    const float d = have_prev_ ? v - prev_[b] : 0.f;
    feat_[kBands + b] = d > 0.f ? d : 0.f;
    prev_[b] = v;
  }
  have_prev_ = true;
  return true;
}

}  // namespace music
