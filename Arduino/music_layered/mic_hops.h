// mic_hops.h -- turns the microphone's capture hops (music::MicHop, mic_capture_core.h) into portal::Hop, so
// music_portal's tested FrontConsumer/BackConsumer run unchanged on the tree's mic. Host-compilable: no
// Arduino, FreeRTOS or ESP-IDF includes (tests/mic_layered_host.cpp compiles it).
#pragma once

#include <stdint.h>

#include "beat_tracker.h"
#include "mic_capture_core.h"
#include "sample_clock.h"
#include "stream_hops.h"

#ifndef SILENCE_DBFS
#define SILENCE_DBFS -60  // silence gate: no beats below this level (dBFS, pre-gain)
#endif

namespace layered {

// The INMP441's 24-bit sample sits in the top of the 32-bit slot: the top 16 bits are the int16 sample.
inline int16_t mic_sample(int32_t raw) { return (int16_t)(raw >> 16); }

class MicHopper {
 public:
  explicit MicHopper(uint32_t start_pos = 0) : end_pos_(start_pos) {}  // start_pos: tests only

  // Fills h (generation 1). arrival_us = t_end_us: the capture time, so an event's age is the mic-to-light
  // latency. lost: 0, or on a gap what the capture times and the counted drops say (gap_lost_samples).
  void convert(const music::MicHop& in, portal::Hop* h) {
    uint32_t lost = 0;
    if (in.gap && have_prev_) lost = music::gap_lost_samples(prev_end_us_, in.t_end_us, in.counted_lost);
    end_pos_ += lost + (uint32_t)portal::kHop;  // wraps like the stream positions
    for (int i = 0; i < portal::kHop; i++) h->x[i] = mic_sample(in.raw[i]);
    h->gen = 1;
    h->end_pos = end_pos_;
    h->lost = lost;
    h->t_end_us = in.t_end_us;
    h->arrival_us = in.t_end_us;
    prev_end_us_ = in.t_end_us;
    have_prev_ = true;
  }

  uint32_t end_pos() const { return end_pos_; }

 private:
  uint32_t end_pos_;
  int64_t prev_end_us_ = 0;
  bool have_prev_ = false;
};

// music_3d's make_config: silence_dbfs = SILENCE_DBFS; with MIC_GAIN_DB defined, agc = false and
// fixed_gain_db = MIC_GAIN_DB (net_audio's copy ignores MIC_GAIN_DB). Used for both halves and both consumers.
inline music::TrackerConfig tracker_config() {
  music::TrackerConfig c;
#ifdef MIC_GAIN_DB
  c.agc = false;
  c.fixed_gain_db = (float)(MIC_GAIN_DB);
#endif
  c.silence_dbfs = (float)(SILENCE_DBFS);
  return c;
}

}  // namespace layered
