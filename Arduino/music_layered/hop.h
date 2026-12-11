// hop.h -- one hop (music::kHop int16 samples) of the tree microphone's audio, with its stream position and
// times, as the tracker stages (audio_core.h) take it. mic_hops.h fills it from the I2S capture.
// Host-compilable: no Arduino, FreeRTOS or ESP-IDF includes.
//
// Positions are uint32_t samples since boot (hop boundaries at multiples of kHop, loss counted from positions
// only: Hop::lost); they wrap after ~54 h at 22 kHz (the monitor page restarts its trace on the wrap).
#pragma once

#include <stdint.h>

#include "audio_rate.h"

namespace audio {

constexpr int kHop = music::kHop, kRate = music::kRate;

struct Hop {
  int16_t x[kHop];
  uint32_t gen;
  uint32_t end_pos;     // stream position after the hop's last sample (a multiple of kHop, plus losses)
  uint32_t lost;        // this hop's start minus the end of the previous hop
  int64_t t_end_us;     // capture time (board clock) of end_pos
  int64_t arrival_us;   // board clock when the hop was handed over (the mic: = t_end_us)
};

}  // namespace audio
