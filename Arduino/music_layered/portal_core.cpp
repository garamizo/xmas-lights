// portal_core.cpp -- see portal_core.h.
#include "portal_core.h"

#include <math.h>
#include <new>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

namespace portal {

bool FrontConsumer::consume(const Hop& h, uint32_t live_gen, Frame* out) {
  if (h.gen != live_gen) return false;  // a stale generation: never reaches the tracker
  out->new_session = false;
  out->f.gap = music::GapAction{};
  if (!have_gen_ || h.gen != gen_) {
    // A new phone: fresh level/AGC/DC state. Counters carry over (cumulative across sessions).
    disc_total_ += front_->stats().count;
    resets_total_ += front_->stats().full_resets;
    front_->~TrackerFront();
    new (front_) music::TrackerFront(cfg_);
    gen_ = h.gen;
    have_gen_ = true;
    out->new_session = true;
  } else if (h.lost > 0) {
    out->f.gap = front_->discontinuity(h.lost, prev_t_end_);
  }
  prev_t_end_ = h.t_end_us;

  for (int i = 0; i < kHop; i++) x_[i] = h.x[i] / 32768.0f;
  const int64_t t0 = now_us_();
  front_->step(x_, h.t_end_us, &out->f);  // leaves out->f.gap as set above
  out->front_us = (uint32_t)(now_us_() - t0);
  out->gen = h.gen;
  out->end_pos = h.end_pos;
  out->arrival_us = h.arrival_us;
  out->level_dbfs = front_->level_dbfs();
  out->gain_db = front_->gain_db();
  out->gate = front_->gate_open();
  out->gate_opened_us = front_->gate_opened_us();
  out->gate_closed_us = front_->gate_closed_us();
  out->discontinuities = disc_total_ + front_->stats().count;
  out->full_resets = resets_total_ + front_->stats().full_resets;
  return true;
}

BackConsumer::BackConsumer(music::TrackerBack* back, const music::TrackerConfig& cfg, int64_t (*now_us)())
    : back_(back), cfg_(cfg), now_us_(now_us), gain_db_(cfg.agc ? 0.f : cfg.fixed_gain_db) {}

Consumed BackConsumer::consume(const Frame& fr, uint32_t live_gen) {
  Consumed c = {};
  if (fr.gen != live_gen) return c;  // in flight at a takeover
  if (fr.new_session) {
    back_->~TrackerBack();
    new (back_) music::TrackerBack(cfg_);
    gen_ = fr.gen;
    last_end_pos_ = 0;
    sessions_reset_++;
    c.new_session = true;
  }
  back_->apply_gap(fr.f.gap);
  const int64_t t0 = now_us_();
  c.emitted = back_->step(fr.f, &c.ev);
  c.back_us = (uint32_t)(now_us_() - t0);
  c.front_us = fr.front_us;
  c.push_us = c.front_us > c.back_us ? c.front_us : c.back_us;  // the halves run in parallel on two cores
  c.processed = true;
  last_end_pos_ = fr.end_pos;
  level_dbfs_ = fr.level_dbfs;
  gain_db_ = fr.gain_db;
  gate_ = fr.gate;
  discontinuities_ = fr.discontinuities;
  full_resets_ = fr.full_resets;

  c.rec.gen = fr.gen;
  c.rec.end_pos = fr.end_pos;
  c.rec.act = back_->activation();
  c.rec.beat = c.emitted;
  c.rec.down = c.emitted && c.ev.downbeat;
  c.rec.period_s = c.emitted ? c.ev.period_s : 0.f;
  c.rec.strength = c.emitted ? c.ev.strength : 0.f;
  return c;
}

Snapshot BackConsumer::snapshot() const {
  Snapshot s = {};
  s.gen = gen_;
  s.processed = last_end_pos_;
  s.level_dbfs = level_dbfs_;
  s.gain_db = gain_db_;
  s.contrast = back_->confidence().contrast();
  s.periodicity = back_->confidence().periodicity();
  s.strength = back_->confidence().strength();
  s.gate = gate_;
  s.calm = back_->confidence().calm();
  s.stopped = back_->confidence().stopped();
  s.ended = back_->confidence().ended();
  s.meter = back_->vote().meter();
  s.discontinuities = discontinuities_;
  s.full_resets = full_resets_;
  return s;
}

namespace {

// snprintf with a running length; any overflow makes the whole write fail.
struct Out {
  char* b;
  size_t cap, n = 0;
  bool ok = true;
  void f(const char* fmt, ...) __attribute__((format(printf, 2, 3))) {
    if (!ok) return;
    va_list ap;
    va_start(ap, fmt);
    const int w = vsnprintf(b + n, cap - n, fmt, ap);
    va_end(ap);
    if (w < 0 || (size_t)w >= cap - n) ok = false;
    else n += (size_t)w;
  }
};

float fin(float v) { return std::isfinite(v) ? v : 0.f; }  // JSON has no NaN/inf

}  // namespace

size_t stats_json(char* buf, size_t cap, const Snapshot& s, const Record* r, int n, const BoardStats& b) {
  if (cap == 0) return 0;
  Out o = {buf, cap};
  const char* tf[2] = {"false", "true"};
  o.f("{\"gen\":%u,\"processed\":%u,\"level\":%.1f,\"gain\":%.1f,\"gate\":%s,\"calm\":%s,\"stopped\":%s,"
      "\"ended\":%s,\"contrast\":%.3f,\"periodicity\":%.3f,\"strength\":%.3f,\"meter\":%d,"
      "\"discontinuities\":%u,\"full_resets\":%u,\"th\":[%.2f,%.2f,%d,%d],\"acts\":[",
      (unsigned)s.gen, (unsigned)s.processed, fin(s.level_dbfs), fin(s.gain_db), tf[s.gate], tf[s.calm],
      tf[s.stopped], tf[s.ended], fin(s.contrast), fin(s.periodicity), fin(s.strength), s.meter,
      (unsigned)s.discontinuities, (unsigned)s.full_resets, (double)music::kCalmContrastMin,
      (double)music::kCalmPeriodicityMin, music::kCalmAfter, music::kCalmLeave);
  for (int i = 0; i < n; i++) o.f("%s[%u,%.3f]", i ? "," : "", (unsigned)r[i].end_pos, fin(r[i].act));
  o.f("],\"events\":[");
  bool first = true;
  for (int i = 0; i < n; i++) {
    if (!r[i].beat) continue;
    o.f("%s{\"pos\":%u,\"down\":%s,\"period\":%.4f,\"s\":%.2f}", first ? "" : ",", (unsigned)r[i].end_pos,
        tf[r[i].down], fin(r[i].period_s), fin(r[i].strength));
    first = false;
  }
  o.f("],\"board\":{\"hop_mean_ms\":%.3f,\"hop_max_ms\":%.3f,\"heap_free\":%u,\"heap_min\":%u,"
      "\"heap_largest\":%u,\"stack_free\":%u,\"fps\":%.1f,\"draw_p99_ms\":%.3f,\"draw_max_ms\":%.3f,"
      "\"age_p95_ms\":%.3f,\"overruns\":%u,\"queue_peak\":%u,\"stale_hops\":%u,\"sends_skipped\":%u,"
      "\"ring_overflow\":%u,\"rssi\":%d,\"lateness_max_ms\":%.3f,\"uptime_s\":%u}}",
      fin(b.hop_mean_ms), fin(b.hop_max_ms), (unsigned)b.heap_free, (unsigned)b.heap_min,
      (unsigned)b.heap_largest, (unsigned)b.stack_free, fin(b.fps), fin(b.draw_p99_ms), fin(b.draw_max_ms),
      fin(b.age_p95_ms), (unsigned)b.overruns, (unsigned)b.queue_peak, (unsigned)b.stale_hops,
      (unsigned)b.sends_skipped, (unsigned)b.ring_overflow, b.rssi, fin(b.lateness_max_ms),
      (unsigned)b.uptime_s);
  if (!o.ok) {
    buf[0] = 0;
    return 0;
  }
  return o.n;
}

uint8_t boot_brightness(int64_t now_us, int64_t start_us, uint8_t lo, uint8_t hi, int64_t ramp_us) {
  if (lo > hi) lo = hi;
  if (start_us < 0 || now_us <= start_us) return lo;
  if (ramp_us <= 0 || now_us - start_us >= ramp_us) return hi;
  return (uint8_t)(lo + ((int64_t)(hi - lo) * (now_us - start_us) + ramp_us / 2) / ramp_us);
}

bool ws_rate_ok(const char* query) {
  char want[24];
  const int wn = snprintf(want, sizeof want, "rate=%d", music::kRate);
  for (const char* p = query; p && *p;) {
    const char* amp = strchr(p, '&');
    const size_t n = amp ? (size_t)(amp - p) : strlen(p);
    if (n == (size_t)wn && !strncmp(p, want, n)) return true;
    p = amp ? amp + 1 : nullptr;
  }
  return false;
}

}  // namespace portal
