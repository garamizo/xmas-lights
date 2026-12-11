// beat_tracker.h -- madmom lite: online beat tracker core (host-compilable; no Arduino/FreeRTOS).
// Model and algorithms: madmom, CPJKU, CC BY-NC-SA 4.0 (non-commercial use only).
#pragma once
#include <stdint.h>

#include <limits>

#include "audio_rate.h"
#include "fft.h"

namespace music {

constexpr int kFrame = 1024;    // samples per frame (46.5 ms; the network was trained on 2048 at 44.1 kHz)
constexpr int kBins = 512;      // FFT magnitude bins (no Nyquist)
constexpr int kBands = 81;      // the network's spectrum inputs
constexpr int kLiveBands = 74;  // the bands the 22 kHz filterbank fills; inputs kLiveBands..kBands-1 stay 0
constexpr int kFeatures = 162;

// Beat confidence -> calm show (BeatTracker; twins: music.Confidence and the live portal's Session, checked by
// test_calm_thresholds_agree; the board page reads them from the stats' "th"): calm after kCalmAfter beats in a
// row with contrast < kCalmContrastMin and periodicity < kCalmPeriodicityMin, out after kCalmLeave sure beats.
constexpr float kCalmContrastMin = 0.45f;  // for network 7 (model_data.h): its contrast on speech reaches ~0.36
constexpr float kCalmPeriodicityMin = 0.35f;
constexpr int kCalmAfter = 8;
constexpr int kCalmLeave = 2;

// Audio hops -> features [log10(1 + filterbank spectrum)(81), positive difference(81)] (=madmom at 22 kHz;
// the window gain 2 is in the filterbank weights). The frame ends at the newest sample of the last pushed
// hop, so feeding zeros(kHop - 1) ++ x gives madmom's online frames of x, frame for frame.
class FrontEnd {
 public:
  FrontEnd();
  void reset_ring();  // zero the kFrame-sample frame buffer
  void reset_diff();  // forget the previous spectrum: the next frame's difference is 0
  // Push kHop new samples; computes mag() and features(). Returns true (a frame is always produced).
  bool push_hop(const float* hop);
  const float* features() const { return feat_; }  // 162
  const float* mag() const { return mag_; }        // kBins

 private:
  float ring_[kFrame];      // circular, oldest sample at head_
  int head_ = 0;
  float window_[kFrame];    // np.hanning(kFrame)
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

// madmom's online DBN beat tracker: forward algorithm over the transition model (stored compactly as tempo
// blocks, model_data.h), argmax state, reported beats at least 60 / 215 s apart
// (=DBNBeatTrackingProcessor.process_online). float32 only; the two forward vectors (2 x 5617 x 4 = ~45 kB)
// live inside the object (inside BeatTracker, heap-allocated once on the board).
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
  static bool is_beat_state(int s);   // s is a beat state (madmom's observation pointer 1)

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
  static constexpr int kPc = 12;
  // The per-frame input, reduced from the frame alone (the tracker's front half computes it, so the
  // kBins-bin spectrum never has to cross to the back half): bass onset and the normalised chroma.
  struct FrameSummary {
    float bass;
    float chroma[kPc];  // energy share per pitch class; valid when has_chroma
    bool has_chroma;    // the chroma bins held any energy
  };
  static void summarize(const float* feat162, const float* mag, FrameSummary* out);
  void on_frame(const FrameSummary& f);
  void on_frame(const float* feat162, const float* mag) {
    FrameSummary f;
    summarize(feat162, mag, &f);
    on_frame(f);
  }
  bool on_beat(uint32_t frame);  // true = this beat is a downbeat
  // A short gap in the audio: beats and votes stay, but the partial per-frame accumulators the gap
  // corrupts are cleared (bass history and the bass window in progress, the chroma segment in progress).
  void on_gap();
  int beats() const { return beats_; }
  int meter() const { return meter_; }

 private:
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
  bool stop_gate = true;    // the sudden-stop gate (spec "Stop gate"); off in conformance tests 1-5
};

struct DiscontinuityStats {
  uint32_t count = 0;        // discontinuity() calls
  uint32_t full_resets = 0;  // those that reset the whole tracker
};

struct BeatEvent {
  int64_t t_us;      // end time of the hop that carried the beat
  uint32_t frame;    // DBN frame index
  bool downbeat;
  float strength;    // the beat strength s (0..1) current when the event is emitted
  float period_s;    // this reported beat minus the previous one (0.5 before the second beat)
};

// Beat confidence and the sudden-stop gate (spec "Beat confidence, stop gate and calm show"), the C++ twin
// of music.Confidence. Per hop, in the spec's order: stop_step() (hop energy -> stop gate), then after the
// DBN step update() (history, scoring, the 4 s rule). Fed activations and beats, it needs no audio, so
// host tests can drive it directly. Frames are the DBN's frame counter.
class BeatConfidence {
 public:
  explicit BeatConfidence(bool stop_gate = true) : stop_gate_(stop_gate) {}
  void stop_step(uint32_t f, float hop_ms);          // steps 1-5 of the stop gate for frame f
  void update(uint32_t f, float act, bool reported); // activation history, scoring, 4 s rule
  void on_short_gap();   // history, waiting beat and the 100 ms window cleared; the rest kept
  void full_reset();     // the spec's full reset
  bool calm() const { return calm_; }
  bool stopped() const { return stopped_; }
  bool ended() const { return ended_; }
  float contrast() const { return contrast_; }
  float periodicity() const { return periodicity_; }
  float strength() const { return strength_; }
  float stop_ref_db() const { return (float)ref_; }
  int history_len() const { return hist_n_; }
  bool score_pending() const { return pending_; }
  int sure_beats() const { return sure_; }
  int unsure_beats() const { return unsure_; }
  bool has_beat() const { return have_beat_; }

 private:
  static constexpr int kFastHops = 10;
  static constexpr int kHist = 600;  // 6 s of activations (2.4 kB)
  bool stop_gate_;
  // Stop gate. ref_ and the 100 ms energy are double: the thresholds are compared with the Python twin.
  float fast_ms_[kFastHops] = {0};
  int fast_pos_ = 0, fast_n_ = 0;
  double ref_ = -120.0;
  int below_ = 0;
  bool stopped_ = false, ended_ = false;
  uint32_t stop_frame_ = 0;
  // Confidence. hist_: the last 600 activations (newest at hist_head_ - 1); scratch_: the median's copy
  // (2.4 kB). Reported beats can be further apart than the DBN's tempo limit, so the median range is
  // bounded by the history alone.
  float hist_[kHist] = {0};
  float scratch_[kHist];
  int hist_head_ = 0, hist_n_ = 0;
  bool pending_ = false;  // a reported beat waits to be scored 3 frames later
  uint32_t score_f_ = 0, score_f0_ = 0;
  bool have_beat_ = false;
  uint32_t last_beat_ = 0;
  float contrast_ = 0, periodicity_ = 0, strength_ = 0;
  int sure_ = 0, unsure_ = 0;
  bool calm_ = true;
  void clear_history() { hist_head_ = 0; hist_n_ = 0; pending_ = false; }
  float hist_at(int32_t from_newest) const { return hist_[(hist_head_ - 1 - from_newest + 2 * kHist) % kHist]; }
  void score_beat(uint32_t c, uint32_t f, uint32_t f0);
};

constexpr int64_t kNoEdgeUs = std::numeric_limits<int64_t>::min();

// The back half's share of a discontinuity (decided by the front half, which keeps the gap history).
struct GapAction {
  enum Kind : uint8_t { kNone, kShort, kFull } kind = kNone;
  uint32_t frames = 0;  // kShort: DBN frames to skip
};

// One hop through the front half: everything the back half needs. The tracker is split in two halves that
// share no state, so the board runs them on two cores with this message between them.
struct FrontFrame {
  float feat[kFeatures];
  DownbeatVote::FrameSummary vote;
  float hop_ms;     // mean square of the hop (high-passed, pre-gain): the stop gate's input
  bool gate_open;   // the silence gate after this hop
  int64_t t_end_us;
  GapAction gap;    // applied by the back half before this frame (the two-core pipeline; see BeatTracker)
};

// Front half: DC high-pass, level meter, silence gate, AGC, front end, the vote's frame summary; the
// discontinuity history and its counters. ~30 kB.
class TrackerFront {
 public:
  explicit TrackerFront(const TrackerConfig& cfg) : cfg_(cfg) {}
  void step(const float* hop, int64_t t_end_us, FrontFrame* out);  // out->gap is left untouched
  // The front half of BeatTracker::discontinuity (frame ring, difference state, gap history, counters);
  // returns what the back half must do.
  GapAction discontinuity(uint32_t lost_samples, int64_t t_us);
  const DiscontinuityStats& stats() const { return stats_; }
  float level_dbfs() const { return level_db_; }
  float gain_db() const { return cfg_.agc ? gain_db_ : cfg_.fixed_gain_db; }
  bool gate_open() const { return gate_open_; }
  int64_t gate_opened_us() const { return gate_opened_us_; }
  int64_t gate_closed_us() const { return gate_closed_us_; }
  float hop_ms() const { return hop_ms_last_; }
  const FrontEnd& front() const { return fe_; }

 private:
  TrackerConfig cfg_;
  FrontEnd fe_;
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
  int64_t gate_opened_us_ = kNoEdgeUs, gate_closed_us_ = kNoEdgeUs;
  float hop_ms_last_ = 0;
};

// Back half: stop gate, LSTM, DBN, downbeat vote, beat confidence. ~51 kB.
class TrackerBack {
 public:
  explicit TrackerBack(const TrackerConfig& cfg) : conf_(cfg.stop_gate) {}
  bool step(const FrontFrame& in, BeatEvent* out);  // in.gap is not applied here: see apply_gap
  void apply_gap(const GapAction& g);
  float activation() const { return act_; }
  const BeatNet& net() const { return net_; }
  const BeatDBN& dbn() const { return dbn_; }
  const DownbeatVote& vote() const { return vote_; }
  const BeatConfidence& confidence() const { return conf_; }
  bool reported() const { return reported_; }

 private:
  BeatNet net_;
  BeatDBN dbn_;
  DownbeatVote vote_;
  float act_ = 0;
  uint32_t last_beat_frame_ = 0;
  bool have_beat_ = false;
  bool reported_ = false;
  BeatConfidence conf_;
};

// Audio hops -> beat events: the front half, then the back half, in sequence (host tests and the live portal). The
// board runs the two halves on two cores instead (audio_core.h, mic_audio.h). ~81 kB (FrontEnd ~29 kB, BeatDBN ~45 kB,
// BeatConfidence ~5 kB): on the board it is heap-allocated once (never a static: it overflows .bss; never
// on a task stack).
class BeatTracker {
 public:
  explicit BeatTracker(const TrackerConfig& cfg) : front_(cfg), back_(cfg) {}
  // One kHop-sample hop ending at t_end_us. Returns true when *out holds an event.
  bool push_hop(const float* hop, int64_t t_end_us, BeatEvent* out) {
    front_.step(hop, t_end_us, &frame_);
    return back_.step(frame_, out);
  }
  // Audio was lost before the next hop (t_us = capture time of the loss). lost <= kRate samples (1 s): short
  // reset (frame ring and difference state cleared, the frame counter advances by round(lost / kHop),
  // LSTM, DBN and vote kept apart from the vote's partial accumulators). More than that, or the 10th
  // discontinuity within 10 s of capture time: full reset (LSTM, DBN, min-interval rule, vote, beat
  // period; the 10 s window restarts). Level meter, AGC gain and DC filter state are signal state and
  // survive. Board-side queue flushing is the caller's job. Both halves act at once.
  void discontinuity(uint32_t lost_samples, int64_t t_us) { back_.apply_gap(front_.discontinuity(lost_samples, t_us)); }
  const DiscontinuityStats& stats() const { return front_.stats(); }
  float activation() const { return back_.activation(); }
  float level_dbfs() const { return front_.level_dbfs(); }  // RMS of the last 25 hops (250 ms), -120 floor
  float gain_db() const { return front_.gain_db(); }
  bool gate_open() const { return front_.gate_open(); }     // false until the first hop
  const FrontEnd& front() const { return front_.front(); }
  const BeatNet& net() const { return back_.net(); }
  const BeatDBN& dbn() const { return back_.dbn(); }
  const DownbeatVote& vote() const { return back_.vote(); }

  // Beat confidence, stop gate and gate edges (spec "Beat confidence, stop gate and calm show").
  bool calm() const { return back_.confidence().calm(); }        // low beat confidence: the calm show (starts true)
  bool stopped() const { return back_.confidence().stopped(); }  // the music suddenly stopped (no events while true)
  bool ended() const { return back_.confidence().ended(); }      // stopped for more than 2 s
  float contrast() const { return back_.confidence().contrast(); }
  float periodicity() const { return back_.confidence().periodicity(); }
  float strength() const { return back_.confidence().strength(); }
  const BeatConfidence& confidence() const { return back_.confidence(); }
  // Capture times (t_end_us of the hop) of the silence gate's last reopen and close; kNoEdge before the first.
  static constexpr int64_t kNoEdge = kNoEdgeUs;
  int64_t gate_opened_us() const { return front_.gate_opened_us(); }
  int64_t gate_closed_us() const { return front_.gate_closed_us(); }
  // Observation (host tests, status): the last hop's state.
  bool reported() const { return back_.reported(); }  // the DBN reported a beat for the last hop (emitted or not)
  float hop_ms() const { return front_.hop_ms(); }    // mean square of the last hop (high-passed, pre-gain)

 private:
  TrackerFront front_;
  TrackerBack back_;
  FrontFrame frame_;
};

}  // namespace music
