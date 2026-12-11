// music_host -- host test driver for Arduino/music_layered (compiled by tests/test_beat_tracker.py).
//   music_host <mode> <in.f32> <out.f32> [key=value ...]
// Files are raw little-endian float32, no header; the caller knows the column count.
// Modes:
//   fft       in: n x kFrame samples      out: n x kBins magnitudes
//   features  in: audio, whole hops only  out: T x 162 features (one row per kHop-sample hop)
//   net       in: T x 162 features         out: T activations (BeatNet from its initial state)
//   dbn       in: T activations            out: reported beat frame indices (float32); exits 1 on a
//                                          non-finite forward vector
//   dbnbeat   in: ignored                  out: 5617 values, BeatDBN::is_beat_state(s) (1/0) for every state
//   track     in: audio, whole hops only  out: one row (frame, downbeat, period_s) per emitted beat event
//             options: agc=0|1 gain=<dB> dc=0|1 silence=<dBFS> (TrackerConfig; conformance: agc=0 gain=0
//             dc=0 silence=-999). Unknown keys exit with code 2 in every mode.
//   level     in: audio, whole hops only  out: one row (level_dbfs, gain_db, gate_open, emitted, downbeat,
//             period_s) per hop (downbeat and period_s are 0 unless emitted; event time = (hop + 1) * 10 ms)
//   wave      in: n, n x (x, y, z) int8 positions, then records of 12 floats (kind, t_hi, t_lo, a, b, c,
//             opened_hi, opened_lo, closed_hi, closed_lo, 0, 0). Times are int64 microseconds split as
//             t = t_hi * 2^24 + t_lo (both exact in float32; INT64_MIN = hi -2^39, lo 0).
//             kind 1 = beat (a = downbeat, b = period_s, c = strength) -> WaveShow::on_beat;
//             kind 2 = render: ShowStatus{level_dbfs = a, flags b (1 gate_open, 2 calm, 4 stopped),
//             gate_opened = opened, gate_closed = closed} -> ShowMix::update(t, status, the last delivered
//             beat's time or kNever), then WaveShow::render;
//             kind 5 = force the mix (a = m, b = breath).
//             out per render record: n x 3 RGB floats, then m, breath.
//   wavecmp   `wave` records through frozen::ShowMix/WaveShow (wave_frozen.h, the pre-refactor wave.h) and
//             music::ShowMix/WaveShow side by side; out per render record: music n x 3, frozen n x 3,
//             music m, frozen m.
//   bursts    `wave` records; out per render record: n x 3 floats of add_bursts(t, pos, n, 1, zeros) (the mix
//             is not updated).
//   gap       in: audio, whole hops only  out: rows (frame, dbn_uniform, net_initial, vote_beats, diff_sum,
//             discontinuities, full_resets). Options gap_at=<hop> lost=<samples> [gap_every=<hops>
//             gap_count=<n>]: before pushing hop gap_at (and every gap_every hops, gap_count times in all)
//             discontinuity(lost, hop * 10 ms) is called and one extra row is written (state right after it,
//             diff_sum 0); then every hop writes its row after the push (frame = DBN frames done).
//             Columns 8..18 (confidence state): calm, stopped, ended, contrast, periodicity, stop_ref_db,
//             history_len, score_pending, sure, unsure, has_beat (so 18 columns in all).
//   conf      in: audio, whole hops only  out: one row of 20 per hop: t_end_hi, t_end_lo (int64 us as
//             hi * 2^24 + lo, exact in float32), act, reported (the DBN reported a beat), hop_ms (mean square
//             of the hop, high-passed, pre-gain), level_dbfs, gate_open, gate_opened_hi, gate_opened_lo,
//             gate_closed_hi, gate_closed_lo (hi = -2^39, lo = 0 = INT64_MIN: no edge yet), emitted,
//             downbeat, period_s (0 unless emitted), strength (the emitted event's s on an emitted hop, else the
//             tracker's s after the hop), calm,
//             stopped, ended, contrast, periodicity. Time of hop i ends at (i + 1) * 10 ms.
//   confact   in: rows of 4 floats (act, reported, hop_ms, gap) -> BeatConfidence alone, no audio (gap: 0 none,
//             > 0 a short gap of that many frames before the hop, < 0 a full reset); out: one row of 12 per
//             hop: calm, stopped, ended, contrast, periodicity, strength, stop_ref_db, history_len,
//             score_pending, sure, unsure, has_beat.
//   clock     in: records of 4 floats (kind, n, t_hi, t_lo), t = int64 us as above. kind 1 = a DMA completion
//             of n samples handled at t (SampleClock::on_dma), 2 = n samples dropped (on_drop), 3 = the audio
//             task reads n samples (HopAssembler, split at hop ends). out: one row of 4 per completed hop:
//             t_end_hi, t_end_lo, samples lost since the previous hop (0 = none), the clock's dropped() total.
//   gapspan   in: records of 5 floats (prev_hi, prev_lo, end_hi, end_lo, counted) -> gap_lost_samples(prev,
//             end, counted); out: hi, lo per record (value = hi * 2^24 + lo).
//   All modes also accept stop=0|1 (TrackerConfig::stop_gate, default 1).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <vector>

#include "beat_tracker.h"
#include "sample_clock.h"
#include "wave.h"
#include "wave_frozen.h"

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
    fprintf(stderr, "usage: music_host <mode> <in.f32> <out.f32> [key=value ...]\n");
    return 2;
  }
  const char* mode = argv[1];
  music::TrackerConfig cfg;
  long gap_at = -1, lost = 0, gap_every = 1, gap_count = 1, lag = -1;
  for (int i = 4; i < argc; i++) {
    const char* eq = strchr(argv[i], '=');
    const size_t n = eq ? (size_t)(eq - argv[i]) : 0;
    const char* v = eq ? eq + 1 : "";
    if (n == 3 && !strncmp(argv[i], "agc", n)) cfg.agc = atof(v) != 0;
    else if (n == 4 && !strncmp(argv[i], "gain", n)) cfg.fixed_gain_db = (float)atof(v);
    else if (n == 2 && !strncmp(argv[i], "dc", n)) cfg.dc_filter = atof(v) != 0;
    else if (n == 7 && !strncmp(argv[i], "silence", n)) cfg.silence_dbfs = (float)atof(v);
    else if (n == 4 && !strncmp(argv[i], "stop", n)) cfg.stop_gate = atof(v) != 0;
    else if (n == 6 && !strncmp(argv[i], "gap_at", n)) gap_at = atol(v);
    else if (n == 4 && !strncmp(argv[i], "lost", n)) lost = atol(v);
    else if (n == 9 && !strncmp(argv[i], "gap_every", n)) gap_every = atol(v);
    else if (n == 9 && !strncmp(argv[i], "gap_count", n)) gap_count = atol(v);
    else if (n == 3 && !strncmp(argv[i], "lag", n)) lag = atol(v);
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
  } else if (!strcmp(mode, "dbnbeat")) {
    for (int s = 0; s < music::kDbnStates; s++) out.push_back(music::BeatDBN::is_beat_state(s) ? 1.f : 0.f);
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
    static music::ShowMix mix;
    const int n = (int)in[0];
    std::vector<int8_t> pos(3 * (size_t)n);
    for (size_t i = 0; i < pos.size(); i++) pos[i] = (int8_t)in[1 + i];
    std::vector<float> rgb(3 * (size_t)n);
    int64_t last_beat = music::kNever;
    for (size_t i = 1 + pos.size(); i + 12 <= in.size(); i += 12) {
      const int64_t t = t64(in[i + 1], in[i + 2]);
      if (in[i] == 1) {
        show.on_beat(t, in[i + 3] != 0, in[i + 4], in[i + 5]);
        last_beat = t;
      } else if (in[i] == 5) {
        mix.m = in[i + 3];
        mix.breath = in[i + 4];
      } else {
        const int fl = (int)in[i + 4];
        const music::ShowStatus st = {in[i + 3], (fl & 1) != 0, (fl & 2) != 0, (fl & 4) != 0,
                                      t64(in[i + 6], in[i + 7]), t64(in[i + 8], in[i + 9])};
        mix.update(t, st, last_beat);
        show.render(t, (const int8_t(*)[3])pos.data(), n, mix, (float(*)[3])rgb.data());
        out.insert(out.end(), rgb.begin(), rgb.end());
        out.push_back(mix.m);
        out.push_back(mix.breath);
      }
    }
  } else if (!strcmp(mode, "wavecmp") || !strcmp(mode, "bursts")) {
    const bool cmp = !strcmp(mode, "wavecmp");
    static music::WaveShow show;
    static music::ShowMix mix;
    static frozen::WaveShow fshow;
    static frozen::ShowMix fmix;
    const int n = (int)in[0];
    std::vector<int8_t> pos(3 * (size_t)n);
    for (size_t i = 0; i < pos.size(); i++) pos[i] = (int8_t)in[1 + i];
    std::vector<float> rgb(3 * (size_t)n), frgb(3 * (size_t)n);
    int64_t last_beat = music::kNever;
    for (size_t i = 1 + pos.size(); i + 12 <= in.size(); i += 12) {
      const int64_t t = t64(in[i + 1], in[i + 2]);
      if (in[i] == 1) {
        show.on_beat(t, in[i + 3] != 0, in[i + 4], in[i + 5]);
        fshow.on_beat(t, in[i + 3] != 0, in[i + 4], in[i + 5]);
        last_beat = t;
      } else if (in[i] == 5) {
        mix.m = fmix.m = in[i + 3];
        mix.breath = fmix.breath = in[i + 4];
      } else if (cmp) {
        const int fl = (int)in[i + 4];
        const int64_t op = t64(in[i + 6], in[i + 7]), cl = t64(in[i + 8], in[i + 9]);
        const music::ShowStatus st = {in[i + 3], (fl & 1) != 0, (fl & 2) != 0, (fl & 4) != 0, op, cl};
        const frozen::ShowStatus fst = {in[i + 3], (fl & 1) != 0, (fl & 2) != 0, (fl & 4) != 0, op, cl};
        mix.update(t, st, last_beat);
        fmix.update(t, fst, last_beat);
        show.render(t, (const int8_t(*)[3])pos.data(), n, mix, (float(*)[3])rgb.data());
        fshow.render(t, (const int8_t(*)[3])pos.data(), n, fmix, (float(*)[3])frgb.data());
        out.insert(out.end(), rgb.begin(), rgb.end());
        out.insert(out.end(), frgb.begin(), frgb.end());
        out.push_back(mix.m);
        out.push_back(fmix.m);
      } else {
        std::fill(rgb.begin(), rgb.end(), 0.f);
        show.add_bursts(t, (const int8_t(*)[3])pos.data(), n, 1.0f, (float(*)[3])rgb.data());
        out.insert(out.end(), rgb.begin(), rgb.end());
      }
    }
  } else if (!strcmp(mode, "conf")) {
    static music::BeatTracker trk(cfg);
    const size_t t = in.size() / music::kHop;
    for (size_t i = 0; i < t; i++) {
      music::BeatEvent ev;
      const int64_t te = (int64_t)(i + 1) * 10000;
      const bool e = trk.push_hop(&in[i * music::kHop], te, &ev);
      put_t(out, te);
      out.push_back(trk.activation());
      out.push_back(trk.reported() ? 1.f : 0.f);
      out.push_back(trk.hop_ms());
      out.push_back(trk.level_dbfs());
      out.push_back(trk.gate_open() ? 1.f : 0.f);
      put_t(out, trk.gate_opened_us());
      put_t(out, trk.gate_closed_us());
      out.push_back(e ? 1.f : 0.f);
      out.push_back(e && ev.downbeat ? 1.f : 0.f);
      out.push_back(e ? ev.period_s : 0.f);
      out.push_back(e ? ev.strength : trk.strength());
      out.push_back(trk.calm() ? 1.f : 0.f);
      out.push_back(trk.stopped() ? 1.f : 0.f);
      out.push_back(trk.ended() ? 1.f : 0.f);
      out.push_back(trk.contrast());
      out.push_back(trk.periodicity());
    }
  } else if (!strcmp(mode, "confact")) {
    static music::BeatConfidence bc(cfg.stop_gate);
    uint32_t f = 0;
    for (size_t i = 0; i + 4 <= in.size(); i += 4) {
      if (in[i + 3] > 0) { f += (uint32_t)in[i + 3]; bc.on_short_gap(); }
      else if (in[i + 3] < 0) { f = 0; bc.full_reset(); }
      bc.stop_step(f, in[i + 2]);
      bc.update(f, in[i], in[i + 1] != 0);
      f++;
      const float row[12] = {bc.calm() ? 1.f : 0.f, bc.stopped() ? 1.f : 0.f, bc.ended() ? 1.f : 0.f,
                             bc.contrast(), bc.periodicity(), bc.strength(), bc.stop_ref_db(),
                             (float)bc.history_len(), bc.score_pending() ? 1.f : 0.f, (float)bc.sure_beats(),
                             (float)bc.unsure_beats(), bc.has_beat() ? 1.f : 0.f};
      out.insert(out.end(), row, row + 12);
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
      out.push_back(trk.calm() ? 1.f : 0.f);
      out.push_back(trk.stopped() ? 1.f : 0.f);
      out.push_back(trk.ended() ? 1.f : 0.f);
      out.push_back(trk.contrast());
      out.push_back(trk.periodicity());
      out.push_back(trk.confidence().stop_ref_db());
      out.push_back((float)trk.confidence().history_len());
      out.push_back(trk.confidence().score_pending() ? 1.f : 0.f);
      out.push_back((float)trk.confidence().sure_beats());
      out.push_back((float)trk.confidence().unsure_beats());
      out.push_back(trk.confidence().has_beat() ? 1.f : 0.f);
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
  } else if (!strcmp(mode, "pipe")) {
    // Gaps as in "gap" mode. lag < 0: the whole BeatTracker in sequence. lag >= 0: TrackerFront and
    // TrackerBack as two stages with up to `lag` frames in flight between them (the board's two cores),
    // the back half's share of a gap carried in the next frame. Row per hop, in the back half's order:
    // activation, emitted, event frame, downbeat, DBN frame, calm, stopped, beats voted.
    static music::BeatTracker trk(cfg);
    static music::TrackerFront front(cfg);
    static music::TrackerBack back(cfg);
    static std::vector<music::FrontFrame> fifo;
    music::GapAction pending;
    const size_t t = in.size() / music::kHop;
    auto row = [&](float act, bool emitted, const music::BeatEvent& ev, const music::BeatDBN& dbn, bool calm,
                   bool stopped, int beats) {
      out.push_back(act);
      out.push_back(emitted ? 1.f : 0.f);
      out.push_back(emitted ? (float)ev.frame : -1.f);
      out.push_back(emitted && ev.downbeat ? 1.f : 0.f);
      out.push_back((float)dbn.frame());
      out.push_back(calm ? 1.f : 0.f);
      out.push_back(stopped ? 1.f : 0.f);
      out.push_back((float)beats);
    };
    auto drain = [&](size_t keep) {
      while (fifo.size() > keep) {
        const music::FrontFrame f = fifo.front();
        fifo.erase(fifo.begin());
        back.apply_gap(f.gap);
        music::BeatEvent ev{};
        const bool e = back.step(f, &ev);
        row(back.activation(), e, ev, back.dbn(), back.confidence().calm(), back.confidence().stopped(),
            back.vote().beats());
      }
    };
    for (size_t i = 0; i < t; i++) {
      const bool gap = gap_at >= 0 && (long)i >= gap_at && ((long)i - gap_at) % gap_every == 0 &&
                       ((long)i - gap_at) / gap_every < gap_count;
      music::BeatEvent ev{};
      if (lag < 0) {
        if (gap) trk.discontinuity((uint32_t)lost, (int64_t)i * 10000);
        const bool e = trk.push_hop(&in[i * music::kHop], (int64_t)(i + 1) * 10000, &ev);
        row(trk.activation(), e, ev, trk.dbn(), trk.calm(), trk.stopped(), trk.vote().beats());
      } else {
        if (gap) pending = front.discontinuity((uint32_t)lost, (int64_t)i * 10000);
        music::FrontFrame f;
        front.step(&in[i * music::kHop], (int64_t)(i + 1) * 10000, &f);
        f.gap = pending;
        pending = music::GapAction{};
        fifo.push_back(f);
        drain((size_t)lag);
      }
    }
    drain(0);
  } else if (!strcmp(mode, "clock")) {
    static music::SampleClock clk;
    music::HopAssembler hop;
    uint32_t lost = 0;
    for (size_t i = 0; i + 4 <= in.size(); i += 4) {
      const int kind = (int)in[i];
      long n = (long)in[i + 1];
      if (kind == 1) {
        clk.on_dma((uint32_t)n, t64(in[i + 2], in[i + 3]));
      } else if (kind == 2) {
        clk.on_drop((uint32_t)n);
      } else {
        while (n > 0) {
          const long k = n < music::HopAssembler::kHopSamples - hop.fill()
                             ? n : music::HopAssembler::kHopSamples - hop.fill();
          n -= k;
          lost += hop.on_read(clk, (int)k);
          if (hop.full()) {
            put_t(out, hop.hop_end_us(clk));
            out.push_back((float)lost);
            out.push_back((float)clk.dropped());
            lost = 0;
            hop.next_hop();
          }
        }
      }
    }
  } else if (!strcmp(mode, "gapspan")) {
    for (size_t i = 0; i + 5 <= in.size(); i += 5) {
      const uint32_t v = music::gap_lost_samples(t64(in[i], in[i + 1]), t64(in[i + 2], in[i + 3]),
                                                 (uint32_t)in[i + 4]);
      put_t(out, (int64_t)v);
    }
  } else {
    fprintf(stderr, "unknown mode %s\n", mode);
    return 2;
  }
  write_f32(argv[3], out);
  return 0;
}
