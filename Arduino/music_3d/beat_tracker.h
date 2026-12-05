// beat_tracker.h -- madmom lite: online beat tracker core (host-compilable; no Arduino/FreeRTOS).
// Model and algorithms: madmom, CPJKU, CC BY-NC-SA 4.0 (non-commercial use only).
#pragma once
#include <stdint.h>

#include "fft.h"

namespace music {

constexpr int kHop = 441;
constexpr int kFrame = 2048;
constexpr int kBins = 1024;
constexpr int kBands = 81;
constexpr int kFeatures = 162;

// Audio hops -> features [log10(1 + filterbank spectrum)(81), positive difference(81)] (=madmom).
// The frame ends at the newest sample of the last pushed hop, so feeding zeros(440) ++ x gives
// madmom's online frames of x, frame for frame.
class FrontEnd {
 public:
  FrontEnd();
  void reset_ring();  // zero the 2048-sample frame buffer
  void reset_diff();  // forget the previous spectrum: the next frame's difference is 0
  // Push 441 new samples; computes mag() and features(). Returns true (a frame is always produced).
  bool push_hop(const float* x441);
  const float* features() const { return feat_; }  // 162
  const float* mag() const { return mag_; }        // 1024

 private:
  float ring_[kFrame];      // circular, oldest sample at head_
  int head_ = 0;
  float window_[kFrame];    // np.hanning(2048)
  float frame_[kFrame];     // windowed, linear
  float mag_[kBins];
  float feat_[kFeatures];
  float prev_[kBands];
  bool have_prev_ = false;
};

constexpr int kUnits = 25;
constexpr int kLayers = 3;

// madmom's beat network (3 x LSTM 25 + sigmoid output), exact in float32. Weights stay int8 in flash and
// are dequantised per use (int8 * scale, bit-identical to a stored float table), so the object holds
// only the 150 cell/output values (~1.2 kB) and step() allocates nothing.
class BeatNet {
 public:
  BeatNet() { reset(); }
  void reset();                          // h, c := the trained initial state; is_initial() = true
  float step(const float* feat162);      // one frame -> beat activation in (0, 1)
  bool is_initial() const { return initial_; }

 private:
  float h_[kLayers][kUnits];
  float c_[kLayers][kUnits];
  bool initial_ = true;
};

constexpr int kDbnStates = 5617;

// madmom's online DBN beat tracker: forward algorithm over the sparse transition tables, argmax state,
// reported beats at least 60 / 215 s apart (=DBNBeatTrackingProcessor.process_online). float32 only; the
// two forward vectors (2 x 5617 x 4 = ~45 kB) live inside the object, so place it in static storage.
// The frame counter is uint32_t at 100 frames/s: it wraps after ~497 days of uptime.
class BeatDBN {
 public:
  BeatDBN() { reset(); }
  void reset();                       // uniform forward vector, frame 0, last_beat 0
  bool step(float act);               // one frame (act in [0,1]); true = a beat is reported for it
  uint32_t frame() const { return frame_; }  // frames stepped or skipped since reset
  bool is_uniform() const { return uniform_; }  // forward vector is exactly uniform (reset or guard)
  bool is_finite() const;             // every forward value is finite (always true after step())
  void skip_frames(uint32_t n) { frame_ += n; }  // a gap in time: no forward steps

 private:
  float fwd_[kDbnStates];
  float tmp_[kDbnStates];
  uint32_t frame_ = 0;
  uint32_t last_beat_ = 0;  // frame of the last reported beat (madmom: seconds, starting at 0)
  bool uniform_ = true;
};

// Causal downbeat vote (spec "Downbeat"): runs on every beat the DBN reports. Per frame it keeps the
// bass onset (sum of the difference half of the features over the bass bands) and a 12-bin chroma
// (|X|^2 of the FFT bins, grouped by pitch class, normalised to sum 1). On beat j it closes the chroma
// segment [f_{j-1}, f_j), scores beat j-1 (bass over frames f_{j-1}-3 .. f_{j-1}+2 against a decaying
// running max, plus the chroma change between the two last segments) and adds the score to the bar
// position of meters 3 and 4. Meter auto-selects from the 8th beat; a downbeat needs the 5th beat.
// Call order per frame: on_beat(frame) first when the DBN reports a beat, then on_frame(...) of the same
// frame (the beat's own frame belongs to the next segment). Memory is constant (no history).
class DownbeatVote {
 public:
  DownbeatVote() { reset(); }
  void reset();
  void on_frame(const float* feat162, const float* mag1024);
  bool on_beat(uint32_t frame);  // true = this beat is a downbeat
  // A short gap in the audio: beats and votes stay, but the partial per-frame accumulators the gap
  // corrupts are cleared (bass history and the bass window in progress, the chroma segment in progress).
  void on_gap();
  int beats() const { return beats_; }

 private:
  static constexpr int kPc = 12;
  float bass_hist_[3];      // bass onset of the last 3 frames (oldest first)
  float bass_cur_ = 0;      // bass strength of the latest beat, still collecting frames f..f+2
  int bass_left_ = 0;       // frames still to add to bass_cur_
  float seg_sum_[kPc];      // chroma sum since the latest beat
  int seg_n_ = 0;
  float prev_seg_[kPc];     // mean over [f_{j-2}, f_{j-1})
  float cur_seg_[kPc];      // mean over [f_{j-1}, f_j)
  float bass_ref_ = 1e-6f;
  float acc3_[3];
  float acc4_[4];
  int meter_ = 4;
  int beats_ = 0;
};

// Per-run configuration. Signal chain per hop: DC high-pass (dc_filter) -> level meter (pre-gain) -> silence
// gate (level >= silence_dbfs) -> AGC (agc; otherwise the fixed gain) -> front end. A beat is emitted only
// while the gate is open; the downbeat vote runs regardless.
struct TrackerConfig {
  bool agc = true;
  float fixed_gain_db = 0;  // the gain when agc is off
  bool dc_filter = true;
  float silence_dbfs = -60;
};

struct DiscontinuityStats {
  uint32_t count = 0;        // discontinuity() calls
  uint32_t full_resets = 0;  // those that reset the whole tracker
};

struct BeatEvent {
  int64_t t_us;      // end time of the hop that carried the beat
  uint32_t frame;    // DBN frame index
  bool downbeat;
  float strength;    // 1 for now
  float period_s;    // this reported beat minus the previous one (0.5 before the second beat)
};

// Audio hops -> beat events: FrontEnd -> BeatNet -> BeatDBN -> DownbeatVote.
// The object is ~75 kB (FrontEnd ~29 kB, BeatDBN ~45 kB): it must live in static storage on the board
// (never on a task stack).
class BeatTracker {
 public:
  explicit BeatTracker(const TrackerConfig& cfg) : cfg_(cfg) {}
  // One 441-sample hop ending at t_end_us. Returns true when *out holds an event.
  bool push_hop(const float* x441, int64_t t_end_us, BeatEvent* out);
  // Audio was lost before the next hop (t_us = capture time of the loss). lost <= 44100 samples: short
  // reset (frame ring and difference state cleared, the frame counter advances by round(lost / 441),
  // LSTM, DBN and vote kept apart from the vote's partial accumulators). More than that, or the 10th
  // discontinuity within 10 s of capture time: full reset (LSTM, DBN, min-interval rule, vote, beat
  // period; the 10 s window restarts). Level meter, AGC gain and DC filter state are signal state and
  // survive. Board-side queue flushing is the caller's job.
  void discontinuity(uint32_t lost_samples, int64_t t_us);
  const DiscontinuityStats& stats() const { return stats_; }
  float activation() const { return act_; }
  float level_dbfs() const { return level_db_; }  // RMS of the last 25 hops (250 ms), -120 floor
  float gain_db() const { return cfg_.agc ? gain_db_ : cfg_.fixed_gain_db; }
  bool gate_open() const { return gate_open_; }   // false until the first hop
  const FrontEnd& front() const { return fe_; }
  const BeatNet& net() const { return net_; }
  const BeatDBN& dbn() const { return dbn_; }
  const DownbeatVote& vote() const { return vote_; }

 private:
  TrackerConfig cfg_;
  FrontEnd fe_;
  BeatNet net_;
  BeatDBN dbn_;
  DownbeatVote vote_;
  void full_reset();
  float act_ = 0;
  static constexpr int kLevelHops = 25;
  float hop_ms_[kLevelHops] = {0};  // mean square of each of the last hops (high-passed, pre-gain)
  int level_pos_ = 0;
  int level_n_ = 0;
  float level_db_ = -120.0f;
  float gain_db_ = 0;
  bool gate_open_ = false;
  float dc_x_ = 0, dc_y_ = 0;
  int64_t gap_t_us_[10] = {0};  // capture times of the last discontinuities (ring)
  int gap_pos_ = 0, gap_n_ = 0;
  DiscontinuityStats stats_;
  uint32_t last_beat_frame_ = 0;
  bool have_beat_ = false;
};

}  // namespace music
