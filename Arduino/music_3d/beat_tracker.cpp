// beat_tracker.cpp -- madmom lite core. See beat_tracker.h.
#include "beat_tracker.h"

#include <math.h>
#include <string.h>

#include <algorithm>

#include "model_data.h"  // static const tables: include from this one .cpp only

#ifdef TRACKER_PROFILE  // board-only timing (-DTRACKER_PROFILE): microseconds spent per push_hop stage
extern "C" int64_t esp_timer_get_time(void);
namespace music {
int64_t g_prof_us[5];  // pre (DC, level, AGC), front end, LSTM, DBN, vote + confidence
}
#define PROF_MARK(i)                          \
  do {                                        \
    const int64_t t_ = esp_timer_get_time();  \
    g_prof_us[i] += t_ - prof_t;              \
    prof_t = t_;                              \
  } while (0)
#define PROF_START int64_t prof_t = esp_timer_get_time()
#else
#define PROF_MARK(i) \
  do {               \
  } while (0)
#define PROF_START \
  do {             \
  } while (0)
#endif

namespace music {

static_assert(kRate == model::kSampleRate && kHop == model::kHop && kFrame == model::kFrame &&
                  kBins == model::kNumBins && kBands == model::kNumBands &&
                  kLiveBands == model::kNumLiveBands && kFeatures == model::kNumFeatures,
              "front-end constants must match model_data.h");
static_assert(fft::kN == kFrame && fft::kM == kBins, "the FFT's size is the frame's");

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

bool FrontEnd::push_hop(const float* hop) {
  // The hop overwrites the oldest kHop samples; head_ then points at the new oldest sample.
  for (int i = 0; i < kHop; i++) {
    ring_[head_] = hop[i];
    if (++head_ == kFrame) head_ = 0;
  }
  for (int i = 0, j = head_; i < kFrame; i++) {
    frame_[i] = ring_[j] * window_[i];
    if (++j == kFrame) j = 0;
  }
  fft::rfft_mag(frame_, mag_);

  const float* w = model::fb_w;
  for (int b = 0; b < kLiveBands; b++) {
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
  for (int b = kLiveBands; b < kBands; b++) feat_[b] = feat_[kBands + b] = 0.f;  // above 11 kHz: no bins
  have_prev_ = true;
  return true;
}

}  // namespace music

// --- BeatNet --------------------------------------------------------------------------------------

namespace music {

namespace {

inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

// pre[g][j] += ws[g] * sum_i v[i] * m[g][i][j] for the 4 gates; m: [4][n][kUnits] int8.
void add_dot(const float* v, int n, const int8_t* m, const float* ws, float (*pre)[kUnits]) {
  static int idx[kFeatures];  // static, not on the audio task's stack: one tracker steps at a time
  static float val[kFeatures];
  int nz = 0;
  for (int i = 0; i < n; i++)
    if (v[i] != 0.0f) {
      idx[nz] = i * kUnits;
      val[nz++] = v[i];
    }
  for (int g = 0; g < 4; g++) {
    const int8_t* mg = m + (size_t)g * n * kUnits;
    for (int j0 = 0; j0 < kUnits; j0 += 5) {
      float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0;
      const int8_t* base = mg + j0;
      for (int t = 0; t < nz; t++) {
        const int8_t* q = base + idx[t];
        const float xv = val[t];
        a0 += xv * (float)q[0];
        a1 += xv * (float)q[1];
        a2 += xv * (float)q[2];
        a3 += xv * (float)q[3];
        a4 += xv * (float)q[4];
      }
      float* o = pre[g] + j0;
      o[0] += a0 * ws[g];
      o[1] += a1 * ws[g];
      o[2] += a2 * ws[g];
      o[3] += a3 * ws[g];
      o[4] += a4 * ws[g];
    }
  }
}

// One madmom LSTMLayer.activate step. w: [4][n_in][25], r: [4][25][25], p: [3][25] (input, forget,
// output peepholes); gates g = (input, forget, cell, output).
void lstm_step(const float* x, int n_in, const int8_t* w, const float* ws, const int8_t* r,
               const float* rs, const int8_t* p, const float* ps, const float (*b)[kUnits], float* h,
               float* c) {
  float pre[4][kUnits];
  for (int g = 0; g < 4; g++) memcpy(pre[g], b[g], sizeof pre[g]);
  // Hot loop (~29k multiply-adds per frame). The non-zero inputs are gathered once (many positive-difference
  // features are 0), then each gate's 25 sums are built 5 at a time in local accumulators that stay in
  // registers (writing pre[][] directly forces a reload per step: an int8_t* may alias the floats). The
  // per-gate scale is applied once to each sum instead of to each product: ULP-level differences from the
  // straightforward loop, within the golden tolerances.
  static_assert(kUnits % 5 == 0, "accumulator blocks of 5");
  add_dot(x, n_in, w, ws, pre);
  add_dot(h, kUnits, r, rs, pre);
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
static_assert(model::kDbnStates - model::kDbnBlocks + model::kDbnEntryTransitions == model::kDbnTransitions,
              "compact DBN: one transition per non-entry state");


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

bool BeatDBN::is_beat_state(int s) {
  int lo = 0, hi = model::kDbnBlocks - 1;  // the block b with dbn_block_first[b] <= s < dbn_block_first[b+1]
  while (lo < hi) {
    const int mid = (lo + hi + 1) / 2;
    if (model::dbn_block_first[mid] <= s) lo = mid;
    else hi = mid - 1;
  }
  return s - model::dbn_block_first[lo] < model::dbn_block_beats[lo];
}

// The forward step over madmom's tempo blocks (model_data.h, compact DBN): the block's first state sums its
// explicit tempo-entry transitions; every other state's only transition is from s - 1 with probability 1,
// so its value is fwd[s - 1] * obs, the same float as the full CSR sum (0 + fwd * 1 is exact). States are
// visited and summed in index order, so the result is bit-identical to the full model's step.
bool BeatDBN::step(float act) {
  const float obs_beat = act;
  const float obs_other = (1.0f - act) / (model::dbn_obs_lambda - 1);
  float sum = 0.0f;
  for (int b = 0; b < model::kDbnBlocks; b++) {
    const int first = model::dbn_block_first[b], end = model::dbn_block_first[b + 1];
    const int beat_end = first + model::dbn_block_beats[b];
    float acc = 0.0f;
    for (int k = model::dbn_entry_pointers[b]; k < model::dbn_entry_pointers[b + 1]; k++)
      acc += fwd_[model::dbn_entry_states[k]] * model::dbn_entry_probs[k];
    acc *= first < beat_end ? obs_beat : obs_other;
    tmp_[first] = acc;
    sum += acc;
    // The rest of the block shifts by one state: beat states [first+1, beat_end), then the others. Two
    // straight runs instead of a per-state test; the same products, summed in the same order.
    int split = beat_end > first + 1 ? beat_end : first + 1;
    if (split > end) split = end;  // the exported blocks have fewer beats than states; never trust it
    for (int s = first + 1; s < split; s++) {
      const float v = fwd_[s - 1] * obs_beat;
      tmp_[s] = v;
      sum += v;
    }
    for (int s = split; s < end; s++) {
      const float v = fwd_[s - 1] * obs_other;
      tmp_[s] = v;
      sum += v;
    }
  }
  int best = 0;
  if (isfinite(sum) && sum > 1e-30f) {
    // Normalise and find the most likely state in one pass (the same values and comparison as two passes).
    const float inv = 1.0f / sum;
    float best_v = fwd_[0] = tmp_[0] * inv;
    for (int s = 1; s < kDbnStates; s++) {
      const float v = fwd_[s] = tmp_[s] * inv;
      if (v > best_v) {
        best_v = v;
        best = s;
      }
    }
    uniform_ = false;
  } else {  // saturated activations underflow float32; recover instead of freezing on NaN/0
    for (int s = 0; s < kDbnStates; s++) fwd_[s] = 1.0f / kDbnStates;
    uniform_ = true;
  }
  // 60 / max_bpm s in frames, rounded up: frame / 100 >= last / 100 + 60 / 215 <=> frame - last >= 27.9
  const uint32_t min_gap = (uint32_t)ceilf(6000.0f / model::dbn_max_bpm);
  const uint32_t f = frame_++;
  if (!is_beat_state(best) || f - last_beat_ < min_gap) return false;
  last_beat_ = f;
  return true;
}

}  // namespace music

// --- DownbeatVote and BeatTracker ---------------------------------------------------------------------

namespace music {

void DownbeatVote::reset() {
  memset(bass_hist_, 0, sizeof bass_hist_);
  bass_cur_ = 0;
  bass_left_ = 0;
  memset(seg_sum_, 0, sizeof seg_sum_);
  seg_n_ = 0;
  memset(prev_seg_, 0, sizeof prev_seg_);
  memset(cur_seg_, 0, sizeof cur_seg_);
  bass_ref_ = 1e-6f;
  memset(acc3_, 0, sizeof acc3_);
  memset(acc4_, 0, sizeof acc4_);
  meter_ = 4;
  beats_ = 0;
}

void DownbeatVote::summarize(const float* feat, const float* mag, FrameSummary* out) {
  float bass = 0.f;
  for (int b = 0; b < model::bass_bands; b++) bass += feat[kBands + b];
  out->bass = bass;
  float e[kPc] = {0};
  float total = 0.f;
  for (int k = 0; k < kBins; k++) {
    const int pc = model::chroma_pc[k];
    if (pc < 0) continue;
    const float p = mag[k] * mag[k];
    e[pc] += p;
    total += p;
  }
  out->has_chroma = total > 0.f;
  for (int c = 0; c < kPc; c++) out->chroma[c] = out->has_chroma ? e[c] / total : 0.f;
}

void DownbeatVote::on_frame(const FrameSummary& f) {
  const float bass = f.bass;
  if (bass_left_ > 0) {
    bass_cur_ += bass;
    bass_left_--;
  }
  bass_hist_[0] = bass_hist_[1];
  bass_hist_[1] = bass_hist_[2];
  bass_hist_[2] = bass;
  if (f.has_chroma)
    for (int c = 0; c < kPc; c++) seg_sum_[c] += f.chroma[c];
  seg_n_++;
}

void DownbeatVote::on_gap() {
  // Frames are missing, so a bass window or chroma segment spanning the gap is wrong: the bass history
  // restarts (a gap reads as no onset), the beat whose bass window was open scores bass 0 (its chroma term
  // stays), and the chroma segment restarts from the frames after the gap.
  memset(bass_hist_, 0, sizeof bass_hist_);
  bass_cur_ = 0;
  bass_left_ = 0;
  memset(seg_sum_, 0, sizeof seg_sum_);
  seg_n_ = 0;
}

bool DownbeatVote::on_beat(uint32_t) {
  const int j = beats_;
  if (j >= 1 && seg_n_ > 0) {  // close [f_{j-1}, f_j); no frames since a gap: keep the old segments
    memcpy(prev_seg_, cur_seg_, sizeof prev_seg_);
    const float inv = 1.0f / (float)(seg_n_ > 0 ? seg_n_ : 1);
    for (int c = 0; c < kPc; c++) cur_seg_[c] = seg_sum_[c] * inv;
  }
  memset(seg_sum_, 0, sizeof seg_sum_);
  seg_n_ = 0;

  if (j >= 2) {  // score beat j-1
    float ab = 0.f, aa = 0.f, bb = 0.f;
    for (int c = 0; c < kPc; c++) {
      ab += prev_seg_[c] * cur_seg_[c];
      aa += prev_seg_[c] * prev_seg_[c];
      bb += cur_seg_[c] * cur_seg_[c];
    }
    const float chg = 1.0f - ab / (sqrtf(aa) * sqrtf(bb) + 1e-9f);
    const float bass = bass_cur_;
    float ref = bass_ref_ * 0.995f;
    if (bass > ref) ref = bass;
    if (ref < 1e-6f) ref = 1e-6f;
    bass_ref_ = ref;
    const float v = 0.5f * bass / ref + 4.0f * chg;
    const float d3 = powf(0.85f, 1.0f / 3), d4 = powf(0.85f, 1.0f / 4);
    for (int i = 0; i < 3; i++) acc3_[i] *= d3;
    for (int i = 0; i < 4; i++) acc4_[i] *= d4;
    acc3_[(j - 1) % 3] += v;
    acc4_[(j - 1) % 4] += v;
  }
  // beat j's bass window: frames f-3..f-1 are in the history, f..f+2 arrive through on_frame
  bass_cur_ = bass_hist_[0] + bass_hist_[1] + bass_hist_[2];
  bass_left_ = 3;

  if (j >= 8) {
    float m3 = 0, m4 = 0, x3 = acc3_[0], x4 = acc4_[0];
    for (int i = 0; i < 3; i++) { m3 += acc3_[i]; if (acc3_[i] > x3) x3 = acc3_[i]; }
    for (int i = 0; i < 4; i++) { m4 += acc4_[i]; if (acc4_[i] > x4) x4 = acc4_[i]; }
    m3 /= 3; m4 /= 4;
    const float c3 = (x3 - m3) / (m3 + 1e-9f), c4 = (x4 - m4) / (m4 + 1e-9f);
    meter_ = c3 > 1.25f * c4 ? 3 : 4;
  }
  beats_++;
  if (j < 4) return false;
  const float* acc = meter_ == 3 ? acc3_ : acc4_;
  int best = 0;
  for (int i = 1; i < meter_; i++)
    if (acc[i] > acc[best]) best = i;  // ties keep the lowest position
  return j % meter_ == best;
}

namespace {
// exp(-x) for small x (x < 0.01: the 5-term series is exact in float); constexpr, unlike expf.
constexpr double exp_neg_small(double x) { return 1 - x + x * x / 2 - x * x * x / 6 + x * x * x * x / 24; }
constexpr double kDcX = 2 * 3.14159265358979323846 * 10 / kRate;
static_assert(kDcX < 0.01, "the DC filter's series needs a small 2 pi fc / rate");
constexpr float kDcAlpha = (float)exp_neg_small(kDcX);  // exp(-2 pi 10 / kRate): one-pole high-pass at 10 Hz
static_assert(kRate != 22000 || (kDcAlpha > 0.99714f && kDcAlpha < 0.99716f), "kDcAlpha at 22 kHz");
constexpr int kShortGapMax = kRate;  // samples (1 s)
constexpr int64_t kStormWindowUs = 10000000;
}  // namespace

GapAction TrackerFront::discontinuity(uint32_t lost, int64_t t_us) {
  stats_.count++;
  gap_t_us_[gap_pos_] = t_us;
  gap_pos_ = (gap_pos_ + 1) % 10;
  if (gap_n_ < 10) gap_n_++;
  const bool storm = gap_n_ == 10 && t_us - gap_t_us_[gap_pos_] <= kStormWindowUs;  // oldest of the ten
  fe_.reset_ring();
  fe_.reset_diff();
  GapAction g;
  if (lost > (uint32_t)kShortGapMax || storm) {
    gap_n_ = 0;
    gap_pos_ = 0;
    stats_.full_resets++;
    g.kind = GapAction::kFull;
  } else {
    g.kind = GapAction::kShort;
    g.frames = (lost + kHop / 2) / kHop;
  }
  return g;
}

void TrackerBack::apply_gap(const GapAction& g) {
  if (g.kind == GapAction::kFull) {
    net_.reset();
    dbn_.reset();
    vote_.reset();
    have_beat_ = false;
    last_beat_frame_ = 0;
    act_ = 0;
    conf_.full_reset();
  } else if (g.kind == GapAction::kShort) {
    dbn_.skip_frames(g.frames);
    vote_.on_gap();
    // No score may span the missing frames; the stop gate's 100 ms window restarts. C, R, s, calm, the
    // counts, ref, stopped and the stop's start frame stay (the frame counter advanced).
    conf_.on_short_gap();
  }
}

void BeatConfidence::full_reset() {
  // Spec "Gaps and resets": history and the waiting beat go, the last beat is forgotten, the stop gate
  // restarts, calm with both counts 0; C, R and s are kept.
  clear_history();
  have_beat_ = false;
  stopped_ = ended_ = false;
  below_ = 0;
  ref_ = -120.0;
  calm_ = true;
  sure_ = unsure_ = 0;
}

void BeatConfidence::on_short_gap() {
  // No score may span the missing frames; the stop gate's 100 ms window restarts. C, R, s, calm, the
  // counts, ref, stopped and the stop's start frame stay (the frame counter advanced).
  clear_history();
  fast_n_ = 0;
  below_ = 0;
}

void BeatConfidence::update(uint32_t f, float act, bool reported) {
  hist_[hist_head_] = act;
  hist_head_ = (hist_head_ + 1) % kHist;
  if (hist_n_ < kHist) hist_n_++;
  if (reported) {
    if (have_beat_) {  // scored 3 frames from now, against the previous reported beat
      pending_ = true;
      score_f_ = f;
      score_f0_ = last_beat_;
    }
    last_beat_ = f;
    have_beat_ = true;
  }
  if (pending_ && f >= score_f_ + 3) {
    if (!stopped_ || ended_) score_beat(f, score_f_, score_f0_);  // a break must not lower the confidence
    pending_ = false;
  }
  if (have_beat_ && f - last_beat_ > 400) {  // no beat for more than 4 s
    calm_ = true;
    sure_ = 0;
  }
}

void BeatConfidence::stop_step(uint32_t f, float hop_ms) {
  fast_ms_[fast_pos_] = hop_ms;
  fast_pos_ = (fast_pos_ + 1) % kFastHops;
  if (fast_n_ < kFastHops) fast_n_++;
  if (!stop_gate_) return;
  // 100 ms energy: the mean of the last fast_n_ (at most 10) hop mean squares
  const int n = fast_n_;
  double sum = 0;
  for (int i = 0; i < n; i++) sum += fast_ms_[(fast_pos_ - 1 - i + 2 * kFastHops) % kFastHops];
  const double mean = sum / n;
  const double fast = 10.0 * log10(mean > 1e-12 ? mean : 1e-12);
  const bool ended_pre = stopped_ && f - stop_frame_ > 200;
  if (!stopped_ || ended_pre) {  // frozen during a stop until it has lasted 2 s
    const double decayed = ref_ - 3.0 * kHop / kRate;
    ref_ = fast > decayed ? fast : decayed;
  }
  below_ = fast < ref_ - 18.0 ? below_ + 1 : 0;
  if (!stopped_ && below_ > 100 && ref_ > -60.0) {
    stopped_ = true;
    stop_frame_ = f;
  } else if (stopped_ && fast > ref_ - 6.0) {
    stopped_ = false;  // the music is back: the show returns without waiting for confidence
  }
  ended_ = stopped_ && f - stop_frame_ > 200;
  if (ended_) {
    calm_ = true;
    sure_ = 0;
  }
}

// Beat confidence of the beat at frame f (previous reported beat f0), scored when frame c = f + 3 is the
// newest. All sums in double; the history is bounded by kHist frames.
void BeatConfidence::score_beat(uint32_t c, uint32_t f, uint32_t f0) {
  if (hist_n_ < 20) return;
  const int64_t oldest = (int64_t)c - hist_n_ + 1;
  auto A = [&](int64_t g) { return hist_at((int32_t)((int64_t)c - g)); };
  int64_t lo = std::max<int64_t>((int64_t)f - 3, oldest), hi = std::min<int64_t>((int64_t)f + 3, c);
  double pk = A(lo);
  for (int64_t g = lo + 1; g <= hi; g++) pk = std::max<double>(pk, A(g));
  int n = 0;
  for (int64_t g = std::max<int64_t>((int64_t)f0 + 4, oldest); g <= (int64_t)f - 4; g++) scratch_[n++] = A(g);
  double mid = pk;
  if (n > 0) {
    float* mid_it = scratch_ + n / 2;
    std::nth_element(scratch_, mid_it, scratch_ + n);
    mid = *mid_it;
    if (n % 2 == 0) mid = (mid + *std::max_element(scratch_, mid_it)) / 2.0;
  }
  const int lag = (int)(f - f0);
  const int w = hist_n_ < 500 ? hist_n_ : 500;
  double r = 0;
  if (lag > 10 && w > lag + 50) {
    auto X = [&](int i) { return (double)A((int64_t)c - w + 1 + i); };
    double m = 0;
    for (int i = 0; i < w; i++) m += X(i);
    m /= w;
    double num = 0, s1 = 0, s2 = 0;
    for (int i = lag; i < w; i++) {
      const double a = X(i) - m, b = X(i - lag) - m;
      num += a * b;
      s1 += a * a;
      s2 += b * b;
    }
    r = num / (sqrt(s1 * s2) + 1e-9);
  }
  contrast_ = (float)(0.75 * contrast_ + 0.25 * (pk - mid));
  periodicity_ = (float)(0.75 * periodicity_ + 0.25 * r);
  const double sc = (contrast_ - 0.15) / 0.40, sr = (periodicity_ - 0.10) / 0.50;
  strength_ = (float)std::min(1.0, std::max(0.0, std::max(sc, sr)));
  // contrast 0.45 for network 7 (model_data.h; network 0 had 0.30): its contrast on speech reaches ~0.36
  const bool low = contrast_ < 0.45f && periodicity_ < 0.35f;
  sure_ = low ? 0 : sure_ + 1;
  unsure_ = low ? unsure_ + 1 : 0;
  if (unsure_ >= 8) calm_ = true;       // slow to lose confidence
  else if (sure_ >= 2) calm_ = false;   // quick to regain it
}

void TrackerFront::step(const float* hop, int64_t t_end_us, FrontFrame* out) {
  PROF_START;
  float hp[kHop], buf[kHop];
  double ss = 0;
  for (int i = 0; i < kHop; i++) {
    float v = hop[i];
    if (cfg_.dc_filter) {
      const float y = kDcAlpha * (dc_y_ + v - dc_x_);
      dc_x_ = v;
      dc_y_ = y;
      v = y;
    }
    hp[i] = v;
    ss += (double)v * v;
  }
  hop_ms_last_ = hop_ms_[level_pos_] = (float)(ss / kHop);
  level_pos_ = (level_pos_ + 1) % kLevelHops;
  if (level_n_ < kLevelHops) level_n_++;
  double ms = 0;
  for (int i = 0; i < level_n_; i++) ms += hop_ms_[i];
  ms /= level_n_;
  level_db_ = ms > 1e-12 ? (float)fmax(-120.0, 10.0 * log10(ms)) : -120.0f;
  const bool gate = level_db_ >= cfg_.silence_dbfs;
  if (gate && !gate_open_) gate_opened_us_ = t_end_us;
  else if (!gate && gate_open_) gate_closed_us_ = t_end_us;
  gate_open_ = gate;

  if (cfg_.agc && gate_open_) {  // frozen while the gate is closed
    float want = -20.0f - level_db_;
    want = want < -20.0f ? -20.0f : (want > 40.0f ? 40.0f : want);
    const float tau = level_db_ + gain_db_ > -14.0f ? 0.3f : 3.0f;
    gain_db_ += (want - gain_db_) * (1.0f - expf(-0.01f / tau));
  }
  const float g = powf(10.0f, gain_db() / 20.0f);
  for (int i = 0; i < kHop; i++) buf[i] = hp[i] * g;
  PROF_MARK(0);
  fe_.push_hop(buf);
  memcpy(out->feat, fe_.features(), sizeof out->feat);
  DownbeatVote::summarize(fe_.features(), fe_.mag(), &out->vote);
  out->hop_ms = hop_ms_last_;
  out->gate_open = gate_open_;
  out->t_end_us = t_end_us;
  PROF_MARK(1);
}

bool TrackerBack::step(const FrontFrame& in, BeatEvent* out) {
  PROF_START;
  reported_ = false;
  conf_.stop_step(dbn_.frame(), in.hop_ms);
  act_ = net_.step(in.feat);
  PROF_MARK(2);
  const uint32_t f = dbn_.frame();
  const bool beat = dbn_.step(act_);
  PROF_MARK(3);
  bool emit = false;
  if (beat) {
    const bool down = vote_.on_beat(f);
    const float period = have_beat_ ? (float)(f - last_beat_frame_) / 100.0f : 0.5f;
    last_beat_frame_ = f;
    have_beat_ = true;
    reported_ = true;
    emit = in.gate_open && !conf_.stopped();  // the vote above already counted this beat
    if (emit) {
      out->t_us = in.t_end_us;
      out->frame = f;
      out->downbeat = down;
      out->strength = conf_.strength();
      out->period_s = period;
    }
  }
  vote_.on_frame(in.vote);
  conf_.update(f, act_, beat);
  PROF_MARK(4);
  return emit;
}

}  // namespace music
