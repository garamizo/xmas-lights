// music_host -- host test driver for Arduino/music_3d (compiled by tests/test_music_3d.py).
//   music_host <mode> <in.f32> <out.f32> [key=value ...]
// Files are raw little-endian float32, no header; the caller knows the column count.
// Modes:
//   fft       in: n x 2048 samples        out: n x 1024 magnitudes
//   features  in: audio, whole hops only  out: T x 162 features (one row per 441-sample hop)
//   net       in: T x 162 features         out: T activations (BeatNet from its initial state)
//   dbn       in: T activations            out: reported beat frame indices (float32); exits 1 on a
//                                          non-finite forward vector
//   track     in: audio, whole hops only  out: one row (frame, downbeat, period_s) per emitted beat event
//             options: agc=0|1 gain=<dB> dc=0|1 silence=<dBFS> (TrackerConfig; conformance: agc=0 gain=0
//             dc=0 silence=-999). Unknown keys exit with code 2 in every mode.
//   level     in: audio, whole hops only  out: one row (level_dbfs, gain_db, gate_open, emitted, downbeat,
//             period_s) per hop (downbeat and period_s are 0 unless emitted; event time = (hop + 1) * 10 ms)
//   wave      in: n, n x (x, y, z) int8 positions, then records of 6 floats (kind, t_hi, t_lo, a, b, 0):
//             kind 1 = beat (a = downbeat, b = period_s) -> WaveShow::on_beat; kind 2 = render (a = idle).
//             Times are int64 microseconds split as t = t_hi * 2^24 + t_lo (both exact in float32).
//             out: n x 3 RGB floats per render record.
//   idle      in: rows of 5 floats (t_hi, t_lo, gate_open, beat_hi, beat_lo; beat_hi < 0 = no beat yet)
//             -> IdleRamp::update; out: the idle value after each row.
//   gap       in: audio, whole hops only  out: rows (frame, dbn_uniform, net_initial, vote_beats, diff_sum,
//             discontinuities, full_resets). Options gap_at=<hop> lost=<samples> [gap_every=<hops>
//             gap_count=<n>]: before pushing hop gap_at (and every gap_every hops, gap_count times in all)
//             discontinuity(lost, hop * 10 ms) is called and one extra row is written (state right after it,
//             diff_sum 0); then every hop writes its row after the push (frame = DBN frames done).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "beat_tracker.h"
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

static void write_f32(const char* path, const std::vector<float>& v) {
  FILE* f = fopen(path, "wb");
  if (!f) { perror(path); exit(1); }
  fwrite(v.data(), sizeof(float), v.size(), f);
  fclose(f);
}

int main(int argc, char** argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: music_host <mode> <in.f32> <out.f32> [key=value ...]\n");
    return 2;
  }
  const char* mode = argv[1];
  music::TrackerConfig cfg;
  long gap_at = -1, lost = 0, gap_every = 1, gap_count = 1;
  for (int i = 4; i < argc; i++) {
    const char* eq = strchr(argv[i], '=');
    const size_t n = eq ? (size_t)(eq - argv[i]) : 0;
    const char* v = eq ? eq + 1 : "";
    if (n == 3 && !strncmp(argv[i], "agc", n)) cfg.agc = atof(v) != 0;
    else if (n == 4 && !strncmp(argv[i], "gain", n)) cfg.fixed_gain_db = (float)atof(v);
    else if (n == 2 && !strncmp(argv[i], "dc", n)) cfg.dc_filter = atof(v) != 0;
    else if (n == 7 && !strncmp(argv[i], "silence", n)) cfg.silence_dbfs = (float)atof(v);
    else if (n == 6 && !strncmp(argv[i], "gap_at", n)) gap_at = atol(v);
    else if (n == 4 && !strncmp(argv[i], "lost", n)) lost = atol(v);
    else if (n == 9 && !strncmp(argv[i], "gap_every", n)) gap_every = atol(v);
    else if (n == 9 && !strncmp(argv[i], "gap_count", n)) gap_count = atol(v);
    else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
  }
  std::vector<float> in = read_f32(argv[2]);
  std::vector<float> out;

  if (!strcmp(mode, "fft")) {
    const size_t n = in.size() / music::kFrame;
    out.resize(n * music::kBins);
    for (size_t i = 0; i < n; i++)
      rfft_mag(&in[i * music::kFrame], &out[i * music::kBins]);
  } else if (!strcmp(mode, "features")) {
    static music::FrontEnd fe;
    const size_t t = in.size() / music::kHop;
    out.resize(t * music::kFeatures);
    for (size_t i = 0; i < t; i++) {
      fe.push_hop(&in[i * music::kHop]);
      memcpy(&out[i * music::kFeatures], fe.features(), music::kFeatures * sizeof(float));
    }
  } else if (!strcmp(mode, "net")) {
    static music::BeatNet net;
    const size_t t = in.size() / music::kFeatures;
    out.resize(t);
    for (size_t i = 0; i < t; i++) out[i] = net.step(&in[i * music::kFeatures]);
  } else if (!strcmp(mode, "dbn")) {
    static music::BeatDBN dbn;
    for (size_t i = 0; i < in.size(); i++) {
      const uint32_t f = dbn.frame();
      if (dbn.step(in[i])) out.push_back((float)f);
      if (!dbn.is_finite()) { fprintf(stderr, "non-finite forward vector at frame %zu\n", i); return 1; }
    }
  } else if (!strcmp(mode, "track")) {
    static music::BeatTracker trk(cfg);
    const size_t t = in.size() / music::kHop;
    for (size_t i = 0; i < t; i++) {
      music::BeatEvent ev;
      if (trk.push_hop(&in[i * music::kHop], (int64_t)(i + 1) * 10000, &ev)) {
        out.push_back((float)ev.frame);
        out.push_back(ev.downbeat ? 1.f : 0.f);
        out.push_back(ev.period_s);
      }
    }
  } else if (!strcmp(mode, "level")) {
    static music::BeatTracker trk(cfg);
    const size_t t = in.size() / music::kHop;
    for (size_t i = 0; i < t; i++) {
      music::BeatEvent ev;
      const bool e = trk.push_hop(&in[i * music::kHop], (int64_t)(i + 1) * 10000, &ev);
      out.push_back(trk.level_dbfs());
      out.push_back(trk.gain_db());
      out.push_back(trk.gate_open() ? 1.f : 0.f);
      out.push_back(e ? 1.f : 0.f);
      out.push_back(e && ev.downbeat ? 1.f : 0.f);
      out.push_back(e ? ev.period_s : 0.f);
    }
  } else if (!strcmp(mode, "wave")) {
    static music::WaveShow show;
    const int n = (int)in[0];
    std::vector<int8_t> pos(3 * (size_t)n);
    for (size_t i = 0; i < pos.size(); i++) pos[i] = (int8_t)in[1 + i];
    std::vector<float> rgb(3 * (size_t)n);
    for (size_t i = 1 + pos.size(); i + 6 <= in.size(); i += 6) {
      const int64_t t = t64(in[i + 1], in[i + 2]);
      if (in[i] == 1) {
        show.on_beat(t, in[i + 3] != 0, in[i + 4]);
      } else {
        show.render(t, (const int8_t(*)[3])pos.data(), n, in[i + 3], (float(*)[3])rgb.data());
        out.insert(out.end(), rgb.begin(), rgb.end());
      }
    }
  } else if (!strcmp(mode, "idle")) {
    static music::IdleRamp ramp;
    for (size_t i = 0; i + 5 <= in.size(); i += 5) {
      const int64_t last = in[i + 3] < 0 ? music::IdleRamp::kNever : t64(in[i + 3], in[i + 4]);
      ramp.update(t64(in[i], in[i + 1]), in[i + 2] != 0, last);
      out.push_back(ramp.idle);
    }
  } else if (!strcmp(mode, "gap")) {
    static music::BeatTracker trk(cfg);
    const size_t t = in.size() / music::kHop;
    auto row = [&](float diff_sum) {
      out.push_back((float)trk.dbn().frame());
      out.push_back(trk.dbn().is_uniform() ? 1.f : 0.f);
      out.push_back(trk.net().is_initial() ? 1.f : 0.f);
      out.push_back((float)trk.vote().beats());
      out.push_back(diff_sum);
      out.push_back((float)trk.stats().count);
      out.push_back((float)trk.stats().full_resets);
    };
    for (size_t i = 0; i < t; i++) {
      if (gap_at >= 0 && (long)i >= gap_at && ((long)i - gap_at) % gap_every == 0 &&
          ((long)i - gap_at) / gap_every < gap_count) {
        trk.discontinuity((uint32_t)lost, (int64_t)i * 10000);
        row(0.f);
      }
      music::BeatEvent ev;
      trk.push_hop(&in[i * music::kHop], (int64_t)(i + 1) * 10000, &ev);
      float d = 0.f;
      for (int k = 0; k < music::kBands; k++) d += trk.front().features()[music::kBands + k];
      row(d);
    }
  } else {
    fprintf(stderr, "unknown mode %s\n", mode);
    return 2;
  }
  write_f32(argv[3], out);
  return 0;
}
