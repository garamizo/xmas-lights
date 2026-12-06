// layered_host -- host test driver for Arduino/music_layered (built by firmware_host.build_layered_host).
//   layered_host <mode> <in.f32> <out.f32>
// Files are raw little-endian float32, no header; the caller knows the column count. Times are int64
// microseconds split as t = t_hi * 2^24 + t_lo (both exact in float32).
// Modes:
//   song   in: records of 6 floats (kind, t_hi, t_lo, a, b, c).
//          kind 1 = beat (a = period_s, b = accepted 0/1), queued for the next step;
//          kind 2 = step at t: SongDetector::step(t, status, audio_live, queued beats), status from the flags a
//          (1 gate_open, 2 calm, 4 stopped, 8 audio_live).
//          out per step: reason (0 none, 1 gap, 2 tempo, 3 cap), music (0/1), song_tempo_s, stable_tempo_s.
//   glue   in: as `song`; the sketch's per-frame song handling (song_frame: detector, Show::hold/next, the
//          per-pattern cap) on the real PATTERNS (random16 seeded, geometry_init(0)), then Show::frame.
//          out per step: reason, music, held, current pattern index (-1 none), incoming index (-1 none),
//          after_s, old_tempo_s, new_tempo_s. stdout: "<t_s> <song line>" per change.
//   accept in: records of 5 floats (gate, calm, stopped, strength, min_strength); out: accept_beat 0/1.
//   live   in: records of 5 floats (live_gen, snap_gen, processed, t_hi, t_lo); out: audio_live_step 0/1
//          (one LiveState across the records).
//   bursts in: fill_r, fill_g, fill_b, gain, now_hi, now_lo, nbeats, then nbeats x (t_hi, t_lo, strength, downbeat,
//          period_s); out: NUM_LEDS x 3 (add_bursts_crgb over the uniform fill), then the first live burst's centre
//          bulb (-1 if none).
//   frame  in (args bursts=0|1 seed=N): records of 7 floats (kind, t_hi, t_lo, a, b, c, d).
//          kind 1 = beat (a strength, b period_s, c downbeat), queued for the next frame;
//          kind 2 = frame at t: the sketch's per-frame step (status from flags a: 1 gate, 2 calm, 4 stopped; each
//          queued beat: accept_beat(st, strength, min_strength = b) -> WaveShow::on_beat, every beat sets
//          last_beat_us; ShowMix::update; then music_frame (bursts=1) or plain compose (bursts=0)); c >= 0
//          overrides mix.m after the update. The Show is the real PATTERNS, random16 seeded, geometry_init(0).
//          out per frame: NUM_LEDS x 3 bytes as floats.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "layered_music.h"
#include "patterns.h"
#include "song.h"
#include "wave.h"

static std::vector<float> read_f32(const char* path) {
  FILE* f = fopen(path, "rb");
  if (!f) { perror(path); exit(1); }
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  std::vector<float> v(n / sizeof(float));
  if (fread(v.data(), sizeof(float), v.size(), f) != v.size()) { perror("read"); exit(1); }
  fclose(f);
  return v;
}

static int64_t t64(float hi, float lo) { return (int64_t)hi * 16777216 + (int64_t)lo; }

static int mode_song(const std::vector<float>& in, std::vector<float>& out) {
  constexpr size_t kW = 6;
  if (in.size() % kW) { fprintf(stderr, "song: input is not records of %zu floats\n", kW); return 2; }
  song::SongDetector det;
  std::vector<song::Beat> beats;
  for (size_t i = 0; i < in.size(); i += kW) {
    const float* r = &in[i];
    const int64_t t = t64(r[1], r[2]);
    if (r[0] == 1) {
      beats.push_back({t, r[3], r[4] != 0});
    } else if (r[0] == 2) {
      const int f = (int)r[3];
      music::ShowStatus st = {-20.f, (f & 1) != 0, (f & 2) != 0, (f & 4) != 0, music::kNever, music::kNever};
      const song::Reason why = det.step(t, st, (f & 8) != 0, beats.data(), (int)beats.size());
      beats.clear();
      out.push_back((float)why);
      out.push_back(det.music() ? 1.f : 0.f);
      out.push_back(det.song_tempo_s());
      out.push_back(det.stable_tempo_s());
    } else {
      fprintf(stderr, "song: unknown record kind %g\n", r[0]);
      return 2;
    }
  }
  return 0;
}

static float pattern_index(const Pattern* p) {
  for (int i = 0; i < NUM_PATTERNS; i++)
    if (PATTERNS[i] == p) return (float)i;
  return -1.f;
}

static int mode_glue(const std::vector<float>& in, std::vector<float>& out, int seed) {
  constexpr size_t kW = 6;
  if (in.size() % kW) { fprintf(stderr, "glue: input is not records of %zu floats\n", kW); return 2; }
  random16_set_seed((uint16_t)seed);
  geometry_init(0);
  static CRGB overlay[NUM_LEDS];
  Show show(PATTERNS, NUM_PATTERNS);
  song::SongDetector det;
  std::vector<song::Beat> beats;
  for (size_t i = 0; i < in.size(); i += kW) {
    const float* r = &in[i];
    const int64_t t = t64(r[1], r[2]);
    if (r[0] == 1) {
      beats.push_back({t, r[3], r[4] != 0});
    } else if (r[0] == 2) {
      const int f = (int)r[3];
      music::ShowStatus st = {-20.f, (f & 1) != 0, (f & 2) != 0, (f & 4) != 0, music::kNever, music::kNever};
      const uint32_t now_ms = (uint32_t)(t / 1000);
      const SongStep s = song_frame(det, show, t, now_ms, st, (f & 8) != 0, beats.data(), (int)beats.size());
      beats.clear();
      show.frame(now_ms, overlay);
      if (s.why != song::Reason::kNone) {
        char line[96];
        song_line(line, sizeof line, s);
        printf("%.3f %s\n", t * 1e-6, line);
      }
      out.push_back((float)s.why);
      out.push_back(det.music() ? 1.f : 0.f);
      out.push_back(show.held() ? 1.f : 0.f);
      out.push_back(pattern_index(show.current()));
      out.push_back(pattern_index(show.incoming()));
      out.push_back(s.after_s);
      out.push_back(s.old_tempo_s);
      out.push_back(s.new_tempo_s);
    } else {
      fprintf(stderr, "glue: unknown record kind %g\n", r[0]);
      return 2;
    }
  }
  return 0;
}

static int mode_accept(const std::vector<float>& in, std::vector<float>& out) {
  if (in.size() % 5) { fprintf(stderr, "accept: input is not records of 5 floats\n"); return 2; }
  for (size_t i = 0; i < in.size(); i += 5) {
    music::ShowStatus st = {-20.f, in[i] != 0, in[i + 1] != 0, in[i + 2] != 0, music::kNever, music::kNever};
    out.push_back(accept_beat(st, in[i + 3], in[i + 4]) ? 1.f : 0.f);
  }
  return 0;
}

static int mode_live(const std::vector<float>& in, std::vector<float>& out) {
  if (in.size() % 5) { fprintf(stderr, "live: input is not records of 5 floats\n"); return 2; }
  LiveState s;
  for (size_t i = 0; i < in.size(); i += 5)
    out.push_back(audio_live_step(s, (uint32_t)in[i], (uint32_t)in[i + 1], (uint32_t)in[i + 2],
                                  t64(in[i + 3], in[i + 4])) ? 1.f : 0.f);
  return 0;
}

static void push_leds(const CRGB* leds, std::vector<float>& out) {
  for (int i = 0; i < NUM_LEDS; i++) { out.push_back(leds[i].r); out.push_back(leds[i].g); out.push_back(leds[i].b); }
}

static int mode_bursts(const std::vector<float>& in, std::vector<float>& out) {
  if (in.size() < 7 || in.size() != 7 + 5 * (size_t)in[6]) { fprintf(stderr, "bursts: bad input\n"); return 2; }
  static CRGB leds[NUM_LEDS];
  fill_solid(leds, NUM_LEDS, CRGB((uint8_t)in[0], (uint8_t)in[1], (uint8_t)in[2]));
  music::WaveShow w;
  for (int k = 0; k < (int)in[6]; k++) {
    const float* r = &in[7 + 5 * k];
    w.on_beat(t64(r[0], r[1]), r[3] != 0, r[4], r[2]);
  }
  const int64_t now = t64(in[4], in[5]);
  add_bursts_crgb(w, now, in[3], leds);
  push_leds(leds, out);
  music::WaveShow::Burst b[3];
  out.push_back(w.bursts(now, NUM_LEDS, b) ? (float)b[0].c : -1.f);
  return 0;
}

struct QueuedBeat { int64_t t; float strength, period_s; bool downbeat; };

static int mode_frame(const std::vector<float>& in, std::vector<float>& out, int with_bursts, int seed) {
  constexpr size_t kW = 7;
  if (in.size() % kW) { fprintf(stderr, "frame: input is not records of %zu floats\n", kW); return 2; }
  random16_set_seed((uint16_t)seed);
  geometry_init(0);
  static CRGB leds[NUM_LEDS];
  Show show(PATTERNS, NUM_PATTERNS);
  music::WaveShow w;
  music::ShowMix mix;
  int64_t last_beat_us = music::kNever;
  std::vector<QueuedBeat> beats;
  for (size_t i = 0; i < in.size(); i += kW) {
    const float* r = &in[i];
    const int64_t t = t64(r[1], r[2]);
    if (r[0] == 1) {
      beats.push_back({t, r[3], r[4], r[5] != 0});
    } else if (r[0] == 2) {
      const int f = (int)r[3];
      music::ShowStatus st = {-20.f, (f & 1) != 0, (f & 2) != 0, (f & 4) != 0, (f & 1) ? 0 : music::kNever,
                              music::kNever};
      for (const QueuedBeat& b : beats) {
        handle_beat(st, r[4], w, last_beat_us, b.t, b.downbeat, b.period_s, b.strength);
      }
      beats.clear();
      mix.update(t, st, last_beat_us);
      if (r[5] >= 0) mix.m = r[5];
      const uint32_t now_ms = (uint32_t)(t / 1000);
      if (with_bursts) music_frame(show, now_ms, w, mix, 1.f, t, leds);
      else compose(show, now_ms, leds);
      push_leds(leds, out);
    } else {
      fprintf(stderr, "frame: unknown record kind %g\n", r[0]);
      return 2;
    }
  }
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: layered_host <mode> <in.f32> <out.f32> [key=value...]\n");
    return 2;
  }
  int with_bursts = 1, seed = 1;
  for (int i = 4; i < argc; i++) {
    if (!strncmp(argv[i], "bursts=", 7)) with_bursts = atoi(argv[i] + 7);
    else if (!strncmp(argv[i], "seed=", 5)) seed = atoi(argv[i] + 5);
    else { fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
  }
  const char* mode = argv[1];
  std::vector<float> in = read_f32(argv[2]);
  std::vector<float> out;
  int rc;
  if (!strcmp(mode, "song")) rc = mode_song(in, out);
  else if (!strcmp(mode, "glue")) rc = mode_glue(in, out, seed);
  else if (!strcmp(mode, "accept")) rc = mode_accept(in, out);
  else if (!strcmp(mode, "live")) rc = mode_live(in, out);
  else if (!strcmp(mode, "bursts")) rc = mode_bursts(in, out);
  else if (!strcmp(mode, "frame")) rc = mode_frame(in, out, with_bursts, seed);
  else { fprintf(stderr, "unknown mode %s\n", mode); return 2; }
  if (rc) return rc;
  FILE* f = fopen(argv[3], "wb");
  if (!f) { perror(argv[3]); return 1; }
  fwrite(out.data(), sizeof(float), out.size(), f);
  fclose(f);
  return 0;
}
