// audio_rate.h -- the tracker's audio rate and hop: the one place they are written. Everything that feeds or
// dates audio (the front end, the I2S task, the sample clock, the portal's hop assembler) derives from these;
// model_data.h (generated) is checked against them. Host-compilable, no includes.
#pragma once

namespace music {

constexpr int kRate = 22000;  // samples per second (the network was trained at 44.1 kHz; see model_data.h)
constexpr int kHop = 220;     // samples per hop: exactly 10 ms, the network's and the DBN's 100 frames/s

}  // namespace music
