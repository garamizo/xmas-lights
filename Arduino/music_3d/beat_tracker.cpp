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

namespace music {

static_assert(kDbnStates == model::kDbnStates, "BeatDBN size must match the exported tables");


void BeatDBN::reset() {
  for (int s = 0; s < kDbnStates; s++) fwd_[s] = 1.0f / kDbnStates;
  frame_ = 0;
  last_beat_ = 0;
  uniform_ = true;
}

bool BeatDBN::is_finite() const {
  for (int s = 0; s < kDbnStates; s++)
    if (!isfinite(fwd_[s])) return false;
  return true;
}

bool BeatDBN::step(float act) {
  const float obs_beat = act;
  const float obs_other = (1.0f - act) / (model::dbn_obs_lambda - 1);
  float sum = 0.0f;
  for (int s = 0; s < kDbnStates; s++) {
    float acc = 0.0f;
    for (int k = model::dbn_pointers[s]; k < model::dbn_pointers[s + 1]; k++)
      acc += fwd_[model::dbn_states[k]] * model::dbn_probs[k];
    acc *= model::dbn_beat[s] ? obs_beat : obs_other;
    tmp_[s] = acc;
    sum += acc;
  }
  if (isfinite(sum) && sum > 1e-30f) {
    const float inv = 1.0f / sum;
    for (int s = 0; s < kDbnStates; s++) fwd_[s] = tmp_[s] * inv;
    uniform_ = false;
  } else {  // saturated activations underflow float32; recover instead of freezing on NaN/0
    for (int s = 0; s < kDbnStates; s++) fwd_[s] = 1.0f / kDbnStates;
    uniform_ = true;
  }
  int best = 0;
  for (int s = 1; s < kDbnStates; s++)
    if (fwd_[s] > fwd_[best]) best = s;
  // 60 / max_bpm s in frames, rounded up: frame / 100 >= last / 100 + 60 / 215 <=> frame - last >= 27.9
  const uint32_t min_gap = (uint32_t)ceilf(6000.0f / model::dbn_max_bpm);
  const uint32_t f = frame_++;
  if (!model::dbn_beat[best] || f - last_beat_ < min_gap) return false;
  last_beat_ = f;
  return true;
}

}  // namespace music
