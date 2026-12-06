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
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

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

int main(int argc, char** argv) {
  if (argc != 4) {
    fprintf(stderr, "usage: layered_host <mode> <in.f32> <out.f32>\n");
    return 2;
  }
  const char* mode = argv[1];
  std::vector<float> in = read_f32(argv[2]);
  std::vector<float> out;
  int rc;
  if (!strcmp(mode, "song")) rc = mode_song(in, out);
  else { fprintf(stderr, "unknown mode %s\n", mode); return 2; }
  if (rc) return rc;
  FILE* f = fopen(argv[3], "wb");
  if (!f) { perror(argv[3]); return 1; }
  fwrite(out.data(), sizeof(float), out.size(), f);
  fclose(f);
  return 0;
}
