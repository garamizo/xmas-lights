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

// --- BeatNet --------------------------------------------------------------------------------------

namespace music {

namespace {

inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

// One madmom LSTMLayer.activate step. w: [4][n_in][25], r: [4][25][25], p: [3][25] (input, forget,
// output peepholes); gates g = (input, forget, cell, output).
void lstm_step(const float* x, int n_in, const int8_t* w, const float* ws, const int8_t* r,
               const float* rs, const int8_t* p, const float* ps, const float (*b)[kUnits], float* h,
               float* c) {
  float pre[4][kUnits];
  for (int g = 0; g < 4; g++) memcpy(pre[g], b[g], sizeof pre[g]);
  for (int g = 0; g < 4; g++) {
    const int8_t* wg = w + (size_t)g * n_in * kUnits;
    for (int i = 0; i < n_in; i++)
      for (int j = 0; j < kUnits; j++) pre[g][j] += x[i] * ((float)wg[i * kUnits + j] * ws[g]);
    const int8_t* rg = r + (size_t)g * kUnits * kUnits;
    for (int k = 0; k < kUnits; k++)
      for (int j = 0; j < kUnits; j++) pre[g][j] += h[k] * ((float)rg[k * kUnits + j] * rs[g]);
  }
  float c_new[kUnits];
  for (int j = 0; j < kUnits; j++) {
    const float ig = sigmoidf(pre[0][j] + c[j] * ((float)p[j] * ps[0]));
    const float fg = sigmoidf(pre[1][j] + c[j] * ((float)p[kUnits + j] * ps[1]));
    const float cand = tanhf(pre[2][j]);
    c_new[j] = cand * ig + c[j] * fg;
    const float og = sigmoidf(pre[3][j] + c_new[j] * ((float)p[2 * kUnits + j] * ps[2]));
    h[j] = tanhf(c_new[j]) * og;  // h_prev is fully consumed above
  }
  memcpy(c, c_new, sizeof c_new);
}

}  // namespace

void BeatNet::reset() {
  memcpy(h_[0], model::lstm0_h0, sizeof h_[0]);
  memcpy(c_[0], model::lstm0_c0, sizeof c_[0]);
  memcpy(h_[1], model::lstm1_h0, sizeof h_[1]);
  memcpy(c_[1], model::lstm1_c0, sizeof c_[1]);
  memcpy(h_[2], model::lstm2_h0, sizeof h_[2]);
  memcpy(c_[2], model::lstm2_c0, sizeof c_[2]);
  initial_ = true;
}

float BeatNet::step(const float* feat) {
  lstm_step(feat, kFeatures, &model::lstm0_w[0][0][0], model::lstm0_w_scale, &model::lstm0_r[0][0][0],
            model::lstm0_r_scale, &model::lstm0_p[0][0], model::lstm0_p_scale, model::lstm0_b, h_[0],
            c_[0]);
  lstm_step(h_[0], kUnits, &model::lstm1_w[0][0][0], model::lstm1_w_scale, &model::lstm1_r[0][0][0],
            model::lstm1_r_scale, &model::lstm1_p[0][0], model::lstm1_p_scale, model::lstm1_b, h_[1],
            c_[1]);
  lstm_step(h_[1], kUnits, &model::lstm2_w[0][0][0], model::lstm2_w_scale, &model::lstm2_r[0][0][0],
            model::lstm2_r_scale, &model::lstm2_p[0][0], model::lstm2_p_scale, model::lstm2_b, h_[2],
            c_[2]);
  float acc = model::ff_b;
  for (int j = 0; j < kUnits; j++) acc += h_[2][j] * ((float)model::ff_w[j] * model::ff_scale);
  initial_ = false;
  return sigmoidf(acc);
}

}  // namespace music
