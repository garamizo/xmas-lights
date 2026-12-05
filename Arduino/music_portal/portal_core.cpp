// portal_core.cpp -- see portal_core.h.
#include "portal_core.h"

#include <math.h>
#include <new>
#include <stdarg.h>
#include <stdio.h>

namespace portal {

Consumed HopConsumer::consume(const Hop& h, uint32_t live_gen) {
  Consumed c = {};
  if (h.gen != live_gen) return c;  // a stale generation: never reaches the tracker

  if (!have_gen_ || h.gen != gen_) {
    // A new phone: fresh level/AGC/DC state. Counters carry over (cumulative across sessions).
    disc_total_ += trk_->stats().count;
    resets_total_ += trk_->stats().full_resets;
    trk_->~BeatTracker();
    new (trk_) music::BeatTracker(cfg_);
    gen_ = h.gen;
    have_gen_ = true;
    last_end_pos_ = 0;
    sessions_reset_++;
    c.new_session = true;
  } else if (h.lost > 0) {
    trk_->discontinuity(h.lost, prev_t_end_);
  }
  prev_t_end_ = h.t_end_us;

  float x[kHop];
  for (int i = 0; i < kHop; i++) x[i] = h.x[i] / 32768.0f;
  const int64_t t0 = now_us_();
  c.emitted = trk_->push_hop(x, h.t_end_us, &c.ev);
  c.push_us = (uint32_t)(now_us_() - t0);
  c.processed = true;
  last_end_pos_ = h.end_pos;

  c.rec.gen = h.gen;
  c.rec.end_pos = h.end_pos;
  c.rec.act = trk_->activation();
  c.rec.beat = c.emitted;
  c.rec.down = c.emitted && c.ev.downbeat;
  c.rec.period_s = c.emitted ? c.ev.period_s : 0.f;
  c.rec.strength = c.emitted ? c.ev.strength : 0.f;
  return c;
}

Snapshot HopConsumer::snapshot() const {
  Snapshot s = {};
  s.gen = gen_;
  s.processed = last_end_pos_;
  s.level_dbfs = trk_->level_dbfs();
  s.gain_db = trk_->gain_db();
  s.contrast = trk_->contrast();
  s.periodicity = trk_->periodicity();
  s.strength = trk_->strength();
  s.gate = trk_->gate_open();
  s.calm = trk_->calm();
  s.stopped = trk_->stopped();
  s.ended = trk_->ended();
  s.meter = trk_->vote().meter();
  s.discontinuities = disc_total_ + trk_->stats().count;
  s.full_resets = resets_total_ + trk_->stats().full_resets;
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
      "\"discontinuities\":%u,\"full_resets\":%u,\"th\":[0.30,0.35,8,2],\"acts\":[",
      (unsigned)s.gen, (unsigned)s.processed, fin(s.level_dbfs), fin(s.gain_db), tf[s.gate], tf[s.calm],
      tf[s.stopped], tf[s.ended], fin(s.contrast), fin(s.periodicity), fin(s.strength), s.meter,
      (unsigned)s.discontinuities, (unsigned)s.full_resets);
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

}  // namespace portal
