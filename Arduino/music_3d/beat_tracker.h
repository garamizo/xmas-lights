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

}  // namespace music
