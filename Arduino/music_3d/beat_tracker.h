// beat_tracker.h -- madmom lite: online beat tracker core (host-compilable; no Arduino/FreeRTOS).
// Model and algorithms: madmom, CPJKU, CC BY-NC-SA 4.0 (non-commercial use only).
// Later tasks add BeatNet, BeatDBN, DownbeatVote and BeatTracker below FrontEnd.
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

}  // namespace music
