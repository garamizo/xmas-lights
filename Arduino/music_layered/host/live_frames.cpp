// live_frames -- music_layered's draw loop on the PC, for the live portal (spikes/music_beat/live_server.py):
// the same headers and calls as the sketch's loop() (handle_beat, ShowMix::update, song_frame, music_frame) on
// the real PATTERNS, fed by the live portal's Python tracker instead of the board's. Built by
// xmas_lights.firmware_host.build_layered_live.
//   live_frames [seed=N] [front=DEG]
// stdin, one command per line (times: int64 microseconds on the session clock, never decreasing):
//   b <t_us> <downbeat 0/1> <period_s> <strength>   a beat, queued for the next frame
//   f <t_us> <flags> <level_dbfs> <speed_pct>        a frame at t_us; flags: 1 gate open, 2 calm, 4 stopped,
//                                                    8 audio live (chunks arriving)
// stdout per frame: NUM_LEDS x 3 bytes (R, G, B before the brightness), then the line
// "<pattern> <incoming pattern or -> <held 0/1> <music 0/1>\n". stderr: the sketch's song lines.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "layered_music.h"
#include "patterns.h"
#include "song.h"
#include "wave.h"

// The sketch's defaults (music_layered.ino).
#ifndef BURST_GAIN
#define BURST_GAIN 1.0f
#endif
#ifndef MIN_BURST_STRENGTH
#define MIN_BURST_STRENGTH 0.0f
#endif

struct QueuedBeat { int64_t t; bool down; float period, strength; };

int main(int argc, char** argv) {
  int seed = 1;
  float front = 0;
  for (int i = 1; i < argc; i++) {
    if (!strncmp(argv[i], "seed=", 5)) seed = atoi(argv[i] + 5);
    else if (!strncmp(argv[i], "front=", 6)) front = (float)atof(argv[i] + 6);
    else { fprintf(stderr, "usage: live_frames [seed=N] [front=DEG]\n"); return 2; }
  }
  random16_set_seed((uint16_t)seed);
  geometry_init(front);
  static CRGB leds[NUM_LEDS];
  static Show show(PATTERNS, NUM_PATTERNS);
  music::WaveShow bursts_show;
  music::ShowMix mix;
  song::SongDetector detector;
  music::ShowStatus st = music::safe_status(0);
  int64_t last_beat_us = music::kNever;
  std::vector<QueuedBeat> queued;
  std::vector<song::Beat> beats;
  char line[256];
  while (fgets(line, sizeof line, stdin)) {
    long long t = 0;
    if (line[0] == 'b') {
      int down = 0;
      float period = 0, strength = 0;
      if (sscanf(line + 1, "%lld %d %f %f", &t, &down, &period, &strength) != 4) goto bad;
      queued.push_back({t, down != 0, period, strength});
    } else if (line[0] == 'f') {
      int flags = 0, speed = 100;
      float level = -120;
      if (sscanf(line + 1, "%lld %d %f %d", &t, &flags, &level, &speed) != 4) goto bad;
      const bool gate = (flags & 1) != 0;
      if (gate != st.gate_open) (gate ? st.gate_opened_us : st.gate_closed_us) = t;
      st.gate_open = gate;
      st.calm = (flags & 2) != 0;
      st.stopped = (flags & 4) != 0;
      st.level_dbfs = level;
      // as the sketch's loop(): the status first, then the beats against it
      beats.clear();
      for (const QueuedBeat& b : queued)
        beats.push_back({b.t, b.period,
                         handle_beat(st, MIN_BURST_STRENGTH, bursts_show, last_beat_us, b.t, b.down, b.period, b.strength)});
      queued.clear();
      const uint32_t now_ms = (uint32_t)(t / 1000);
      if (speed != show.speed()) show.set_speed((uint16_t)speed, now_ms);
      mix.update(t, st, last_beat_us);
      const SongStep step =
          song_frame(detector, show, t, now_ms, st, (flags & 8) != 0, beats.data(), (int)beats.size());
      if (step.why != song::Reason::kNone) {
        char msg[96];
        song_line(msg, sizeof msg, step);
        fprintf(stderr, "%s\n", msg);
      }
      music_frame(show, now_ms, bursts_show, mix, BURST_GAIN, t, leds);
      fwrite(leds, 3, NUM_LEDS, stdout);
      printf("%s %s %d %d\n", show.current()->name, show.incoming() ? show.incoming()->name : "-", show.held() ? 1 : 0,
             detector.music() ? 1 : 0);
      fflush(stdout);
    } else {
      goto bad;
    }
    continue;
  bad:
    fprintf(stderr, "live_frames: bad command: %s", line);
    return 2;
  }
  return 0;
}
