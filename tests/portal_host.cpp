// portal_host -- host test driver for Arduino/music_layered/stream_hops.h (compiled by tests/test_music_portal.py).
//   portal_host <mode> <in.f32> <out.f32> [key=value ...]
// Files are raw little-endian float32, no header. Times are int64 microseconds split as t = hi * 2^24 + lo.
// Modes:
//   framelen  in: byte counts           out: 1 / 0 per count (frame_len_ok)
//   rateq     in: text, one WebSocket query per line   out: 1 / 0 per line (ws_rate_ok)
//   bootlog   in: text ops (start R | stage S | up N | scribble SLOT)   out: boot_log_format text
//   ramp      in: rows (now_us, start_us, lo, hi, ramp_us)   out: boot_brightness per row
//   frames    in: records of 5 floats (first, n, arrival_hi, arrival_lo, accept); the samples are
//             int16(position & 0x7fff); accept = 0 makes the sink refuse every hop completed in that frame.
//             out: per accepted hop a row of 9 floats (1, end_pos, lost, t_hi, t_lo, arr_hi, arr_lo, x[0],
//             x[440]); after a frame whose push returned non-OK a row (2, code, frame_index, 0 x 6) with
//             code 1 = backwards, 2 = stale.
//   track     in: float32 audio, whole hops only. Quantised to int16, fed through StreamAssembler in frames of
//             random length 1..max (std::mt19937(seed)), arrival = the frame end's real time; each accepted
//             hop -> BeatTracker::push_hop. out: rows (frame, downbeat, period_s) per event.
//   consume   in: [n, audio[0..n) (float32, quantised to int16 here), records of 3 floats (kind, a, b)...].
//             A cursor into the audio (in samples, starts at 0) feeds a HopConsumer (one BeatTracker, TrackerConfig()).
//             kind 1: live_gen = a.  kind 2: the next hop of generation a: the cursor first skips b samples
//             (the hop's `lost`), then the hop takes the next kHop samples; end_pos = cursor, t_end_us =
//             end_pos * 1e6 / kRate, consume(hop, live_gen) (a record past the audio ends the run).
//             kind 3: cursor = a * kHop.
//             out: per kind-2 record a row of 10 floats (processed, new_session, emitted, snapshot.discontinuities,
//             snapshot.full_resets, frame, downbeat, period_s, snapshot.meter, snapshot.processed); frame/downbeat/period are 0
//             unless emitted.
//   json      in: ignored. out: text, not floats: the decimal length returned by stats_json, a newline, then the
//             JSON of a fixed example (3 records, see test_stats_json_roundtrip). option cap=<int> (default 4096)
//             is the buffer size.
//             option lag=<int>: the two stages with frames in flight (see the mode's code).
//   options: seed=<int> max=<int> cap=<int> lag=<int>. Unknown keys and modes exit with code 2.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <chrono>
#include <random>
#include <vector>

#include "beat_tracker.h"
#include "boot_log.h"
#include "portal_core.h"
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

static int64_t host_now_us() {
  return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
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
  long seed = 1, max_len = portal::kMaxFrameSamples, cap = 4096, lag = -1;
  for (int i = 4; i < argc; i++) {
    const char* eq = strchr(argv[i], '=');
    const size_t n = eq ? (size_t)(eq - argv[i]) : 0;
    const char* v = eq ? eq + 1 : "";
    if (n == 4 && !strncmp(argv[i], "seed", n)) seed = atol(v);
    else if (n == 3 && !strncmp(argv[i], "max", n)) max_len = atol(v);
    else if (n == 3 && !strncmp(argv[i], "cap", n)) cap = atol(v);
    else if (n == 3 && !strncmp(argv[i], "lag", n)) lag = atol(v);
    else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
  }
  if (max_len < 1 || max_len > portal::kMaxFrameSamples) { fprintf(stderr, "max out of range\n"); return 2; }
  if (!strcmp(mode, "bootlog")) {  // text ops in, the formatted log out
    FILE* f = fopen(argv[2], "r");
    if (!f) return 1;
    static portal::BootLog log = {};
    portal::BootRecord* cur = nullptr;
    char op[32];
    long v;
    while (fscanf(f, "%31s %ld", op, &v) == 2) {
      if (!strcmp(op, "start")) cur = &portal::boot_log_start(log, (uint8_t)v);
      else if (!strcmp(op, "stage") && cur) cur->stage = (uint8_t)v;
      else if (!strcmp(op, "up") && cur) cur->up_s = (uint16_t)v;
      else if (!strcmp(op, "scribble")) log.rec[v % portal::kBootLogDepth].seq = 12345;
    }
    fclose(f);
    char buf[4096];
    const size_t n = portal::boot_log_format(log, buf, sizeof buf);
    FILE* o = fopen(argv[3], "wb");
    if (!o) return 1;
    fwrite(buf, 1, n, o);
    fclose(o);
    return 0;
  }
  if (!strcmp(mode, "rateq")) {  // text lines in, not floats
    FILE* f = fopen(argv[2], "r");
    if (!f) return 1;
    std::vector<float> res;
    char line[256];
    while (fgets(line, sizeof line, f)) {
      line[strcspn(line, "\n")] = 0;
      res.push_back(portal::ws_rate_ok(line) ? 1.f : 0.f);
    }
    fclose(f);
    write_f32(argv[3], res);
    return 0;
  }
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
  } else if (!strcmp(mode, "consume")) {
    if (in.empty() || (size_t)in[0] + 1 > in.size()) { fprintf(stderr, "bad consume input\n"); return 2; }
    const size_t n = (size_t)in[0];
    std::vector<int16_t> q(n);
    for (size_t i = 0; i < n; i++) {
      float v = nearbyintf(in[1 + i] * 32768.f);
      q[i] = (int16_t)(v < -32768.f ? -32768.f : v > 32767.f ? 32767.f : v);
    }
    music::TrackerFront* front = new music::TrackerFront(music::TrackerConfig());
    music::TrackerBack* back = new music::TrackerBack(music::TrackerConfig());
    portal::HopConsumer hc(front, back, music::TrackerConfig(), host_now_us);
    // lag >= 0: the board's two stages instead, up to `lag` frames in flight between them; the back stage
    // sees the live generation at the time it runs, and a row is written when it consumes the frame
    // (a hop the front stage refuses gets its row at once).
    portal::FrontConsumer fc(front, music::TrackerConfig(), host_now_us);
    portal::BackConsumer bc(back, music::TrackerConfig(), host_now_us);
    std::vector<portal::Frame> fifo;
    uint32_t live = 0;
    size_t cur = 0;
    auto put_row = [&](const portal::Consumed& c, const portal::Snapshot& s) {
      const float row[10] = {c.processed ? 1.f : 0.f, c.new_session ? 1.f : 0.f, c.emitted ? 1.f : 0.f,
                             (float)s.discontinuities, (float)s.full_resets,
                             c.emitted ? (float)c.ev.frame : 0.f, c.emitted && c.ev.downbeat ? 1.f : 0.f,
                             c.emitted ? c.ev.period_s : 0.f, (float)s.meter, (float)s.processed};
      out.insert(out.end(), row, row + 10);
    };
    auto drain = [&](size_t keep) {
      while (fifo.size() > keep) {
        const portal::Frame f = fifo.front();
        fifo.erase(fifo.begin());
        const portal::Consumed c = bc.consume(f, live);
        put_row(c, bc.snapshot());
      }
    };
    for (size_t i = 1 + n; i + 3 <= in.size(); i += 3) {
      const int kind = (int)in[i];
      const uint32_t a = (uint32_t)in[i + 1], b = (uint32_t)in[i + 2];
      if (kind == 1) live = a;
      else if (kind == 3) cur = (size_t)a * portal::kHop;
      else if (kind == 2) {
        cur += b;
        if (cur + portal::kHop > n) break;
        static portal::Hop h;
        memcpy(h.x, q.data() + cur, sizeof(h.x));
        cur += portal::kHop;
        h.gen = a;
        h.lost = b;
        h.end_pos = (uint32_t)cur;
        h.t_end_us = (int64_t)cur * 1000000 / portal::kRate;
        h.arrival_us = h.t_end_us;
        if (lag < 0) {
          const portal::Consumed c = hc.consume(h, live);
          put_row(c, hc.snapshot());
        } else {
          static portal::Frame f;
          if (fc.consume(h, live, &f)) {
            fifo.push_back(f);
            drain((size_t)lag);
          } else {
            put_row(portal::Consumed{}, bc.snapshot());
          }
        }
      } else { fprintf(stderr, "bad record kind\n"); return 2; }
    }
    drain(0);
    delete front;
    delete back;
  } else if (!strcmp(mode, "ramp")) {
    for (size_t i = 0; i + 5 <= in.size(); i += 5)
      out.push_back((float)portal::boot_brightness((int64_t)in[i], (int64_t)in[i + 1], (uint8_t)in[i + 2],
                                                   (uint8_t)in[i + 3], (int64_t)in[i + 4]));
  } else if (!strcmp(mode, "json")) {
    portal::Snapshot s = {};
    s.gen = 3; s.processed = 1234; s.level_dbfs = -23.5f; s.gain_db = 6.f;
    s.gate = true; s.calm = false; s.stopped = true; s.ended = false;
    s.contrast = 0.4f; s.periodicity = 0.5f; s.strength = 0.75f; s.meter = 3;
    s.discontinuities = 7; s.full_resets = 2;
    const portal::Record r[3] = {{3, 220, 0.125f, false, false, 0.f, 0.f},
                                 {3, 440, 0.5f, true, true, 0.46875f, 0.8f},
                                 {3, 660, 0.999f, true, false, 0.46875f, 0.5f}};
    portal::BoardStats b = {};
    b.hop_mean_ms = 1.5f; b.hop_max_ms = 4.25f; b.heap_free = 100000; b.heap_min = 90000;
    b.heap_largest = 60000; b.stack_free = 2000; b.fps = 59.5f; b.draw_p99_ms = 3.5f; b.draw_max_ms = 6.f;
    b.age_p95_ms = 12.5f; b.overruns = 1; b.queue_peak = 9; b.stale_hops = 2; b.sends_skipped = 3;
    b.ring_overflow = 4; b.rssi = -61; b.lateness_max_ms = 7.5f; b.uptime_s = 99;
    std::vector<char> buf((size_t)cap);
    const size_t len = portal::stats_json(buf.data(), buf.size(), s, r, 3, b);
    FILE* f = fopen(argv[3], "wb");
    if (!f) { perror(argv[3]); return 1; }
    fprintf(f, "%zu\n%s", len, buf.data());
    fclose(f);
    return 0;
  } else {
    fprintf(stderr, "unknown mode %s\n", mode);
    return 2;
  }
  write_f32(argv[3], out);
  return 0;
}
