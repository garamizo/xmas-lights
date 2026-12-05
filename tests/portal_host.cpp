// portal_host -- host test driver for Arduino/music_portal/stream_hops.h (compiled by tests/test_music_portal.py).
//   portal_host <mode> <in.f32> <out.f32> [key=value ...]
// Files are raw little-endian float32, no header. Times are int64 microseconds split as t = hi * 2^24 + lo.
// Modes:
//   framelen  in: byte counts           out: 1 / 0 per count (frame_len_ok)
//   frames    in: records of 5 floats (first, n, arrival_hi, arrival_lo, accept); the samples are
//             int16(position & 0x7fff); accept = 0 makes the sink refuse every hop completed in that frame.
//             out: per accepted hop a row of 9 floats (1, end_pos, lost, t_hi, t_lo, arr_hi, arr_lo, x[0],
//             x[440]); after a frame whose push returned non-OK a row (2, code, frame_index, 0 x 6) with
//             code 1 = backwards, 2 = stale.
//   track     in: float32 audio, whole hops only. Quantised to int16, fed through StreamAssembler in frames of
//             random length 1..max (std::mt19937(seed)), arrival = the frame end's real time; each accepted
//             hop -> BeatTracker::push_hop. out: rows (frame, downbeat, period_s) per event.
//             options: seed=<int> max=<int>. Unknown keys and modes exit with code 2.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <random>
#include <vector>

#include "beat_tracker.h"
#include "stream_hops.h"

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

static void put_t(std::vector<float>& out, int64_t t) {  // t = hi * 2^24 + lo, hi arithmetic shift
  out.push_back((float)(t >> 24));
  out.push_back((float)(t & 0xFFFFFF));
}

static void write_f32(const char* path, const std::vector<float>& v) {
  FILE* f = fopen(path, "wb");
  if (!f) { perror(path); exit(1); }
  fwrite(v.data(), sizeof(float), v.size(), f);
  fclose(f);
}

int main(int argc, char** argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: portal_host <mode> <in.f32> <out.f32> [key=value ...]\n");
    return 2;
  }
  const char* mode = argv[1];
  long seed = 1, max_len = 2048;
  for (int i = 4; i < argc; i++) {
    const char* eq = strchr(argv[i], '=');
    const size_t n = eq ? (size_t)(eq - argv[i]) : 0;
    const char* v = eq ? eq + 1 : "";
    if (n == 4 && !strncmp(argv[i], "seed", n)) seed = atol(v);
    else if (n == 3 && !strncmp(argv[i], "max", n)) max_len = atol(v);
    else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
  }
  if (max_len < 1 || max_len > portal::kMaxFrameSamples) { fprintf(stderr, "max out of range\n"); return 2; }
  std::vector<float> in = read_f32(argv[2]);
  std::vector<float> out;

  if (!strcmp(mode, "framelen")) {
    for (float b : in) out.push_back(portal::frame_len_ok((size_t)b) ? 1.f : 0.f);
  } else if (!strcmp(mode, "frames")) {
    static portal::StreamAssembler as;
    as.start(1);
    int16_t buf[portal::kMaxFrameSamples];
    size_t frame = 0;
    for (size_t i = 0; i + 5 <= in.size(); i += 5, frame++) {
      const uint32_t first = (uint32_t)in[i];
      const int n = (int)in[i + 1];
      const bool accept = in[i + 4] != 0;
      if (n > portal::kMaxFrameSamples) { fprintf(stderr, "frame too long\n"); return 2; }
      for (int k = 0; k < n; k++) buf[k] = (int16_t)((first + (uint32_t)k) & 0x7fff);
      auto sink = [&](portal::Hop& h) {
        if (!accept) return false;
        out.push_back(1.f);
        out.push_back((float)h.end_pos);
        out.push_back((float)h.lost);
        put_t(out, h.t_end_us);
        put_t(out, h.arrival_us);
        out.push_back((float)h.x[0]);
        out.push_back((float)h.x[portal::kHop - 1]);
        return true;
      };
      const portal::Push p = as.push(first, buf, n, t64(in[i + 2], in[i + 3]), sink);
      if (p != portal::Push::kOk) {
        const float row[9] = {2.f, p == portal::Push::kBackwards ? 1.f : 2.f, (float)frame, 0, 0, 0, 0, 0, 0};
        out.insert(out.end(), row, row + 9);
      }
    }
  } else if (!strcmp(mode, "track")) {
    static music::BeatTracker trk{music::TrackerConfig()};
    static portal::StreamAssembler as;
    as.start(1);
    std::mt19937 rng((unsigned)seed);
    std::uniform_int_distribution<int> len(1, (int)max_len);
    std::vector<int16_t> q(in.size());
    for (size_t i = 0; i < in.size(); i++) {
      float v = nearbyintf(in[i] * 32768.f);
      q[i] = (int16_t)(v < -32768.f ? -32768.f : v > 32767.f ? 32767.f : v);
    }
    size_t at = 0;
    while (at < q.size()) {
      int n = len(rng);
      if ((size_t)n > q.size() - at) n = (int)(q.size() - at);
      const int64_t arrival = (int64_t)(at + n) * 1000000 / portal::kRate;
      auto sink = [&](portal::Hop& h) {
        float x[portal::kHop];
        for (int k = 0; k < portal::kHop; k++) x[k] = h.x[k] / 32768.0f;
        music::BeatEvent ev;
        if (trk.push_hop(x, h.t_end_us, &ev)) {
          out.push_back((float)ev.frame);
          out.push_back(ev.downbeat ? 1.f : 0.f);
          out.push_back(ev.period_s);
        }
        return true;
      };
      if (as.push((uint32_t)at, q.data() + at, n, arrival, sink) != portal::Push::kOk) return 1;
      at += (size_t)n;
    }
  } else {
    fprintf(stderr, "unknown mode %s\n", mode);
    return 2;
  }
  write_f32(argv[3], out);
  return 0;
}
