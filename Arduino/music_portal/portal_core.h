// portal_core.h -- the session fence around the shared beat tracker, per-hop telemetry records and the
// stats JSON. Host-compilable: no Arduino, FreeRTOS or ESP-IDF includes (tests/portal_host.cpp compiles it).
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "beat_tracker.h"
#include "stream_hops.h"

namespace portal {

// One processed hop, for the page's activation plot and beat markers.
struct Record {
  uint32_t gen;
  uint32_t end_pos;
  float act;
  bool beat, down;
  float period_s, strength;
};

struct Snapshot {
  uint32_t gen, processed;  // processed: end_pos of the live session's last processed hop (0 after a rebuild)
 
  float level_dbfs, gain_db, contrast, periodicity, strength;
  bool gate, calm, stopped, ended;
  int meter;
  uint32_t discontinuities, full_resets;  // cumulative across sessions
};

struct Consumed {
  bool processed;    // false: the hop's generation is not the live one, the tracker was not touched
  bool new_session;  // the tracker was rebuilt for this hop's generation
  bool emitted;      // ev holds a beat event
  music::BeatEvent ev;
  Record rec;
  uint32_t push_us;            // hop time: the slower half (each has its own core and 10 ms per hop)
  uint32_t front_us, back_us;  // the two halves (they run on two cores on the board)
};

// One hop through the front stage: the back stage's whole input. The tracker's two halves run on two cores
// (front: core 0 with WiFi; back: core 1 with the LEDs); this is the message between them.
struct Frame {
  music::FrontFrame f;
  uint32_t gen, end_pos;
  bool new_session;  // the back stage rebuilds its half before this frame
  int64_t arrival_us;
  uint32_t front_us;
  // Front-half observations after this hop, for the snapshot and the show status.
  float level_dbfs, gain_db;
  bool gate;
  int64_t gate_opened_us, gate_closed_us;
  uint32_t discontinuities, full_resets;  // cumulative across sessions
};

// Front stage: the session fence (a new generation rebuilds the front half), gaps (the front half's share
// at once, the back half's share in the frame), the front half itself.
class FrontConsumer {
 public:
  // front points at storage the consumer may rebuild in place (destroy + placement new): no allocation.
  FrontConsumer(music::TrackerFront* front, const music::TrackerConfig& cfg, int64_t (*now_us)())
      : front_(front), cfg_(cfg), now_us_(now_us) {}
  // false: the hop's generation is not the live one (the tracker is not touched, *out is not written).
  bool consume(const Hop& h, uint32_t live_gen, Frame* out);

 private:
  music::TrackerFront* front_;
  music::TrackerConfig cfg_;
  int64_t (*now_us_)();
  uint32_t gen_ = 0;
  bool have_gen_ = false;
  int64_t prev_t_end_ = 0;
  uint32_t disc_total_ = 0, resets_total_ = 0;  // of the sessions already rebuilt away
  float x_[kHop];  // the hop as float: a member, not 880 B on the task's stack
};

// Back stage: rebuilds the back half on a new session, applies the frame's gap, runs the back half,
// builds the record and keeps the snapshot. A frame whose generation is no longer live when it arrives
// (in flight at a takeover) is dropped: the old phone's audio never reaches the new session.
class BackConsumer {
 public:
  BackConsumer(music::TrackerBack* back, const music::TrackerConfig& cfg, int64_t (*now_us)());
  Consumed consume(const Frame& fr, uint32_t live_gen);
  Snapshot snapshot() const;
  uint32_t sessions_reset() const { return sessions_reset_; }

 private:
  music::TrackerBack* back_;
  music::TrackerConfig cfg_;
  int64_t (*now_us_)();
  uint32_t gen_ = 0;
  uint32_t last_end_pos_ = 0, sessions_reset_ = 0;
  // The last frame's front-half observations (a fresh front half's values before the first).
  float level_dbfs_ = -120.f, gain_db_ = 0.f;
  bool gate_ = false;
  uint32_t discontinuities_ = 0, full_resets_ = 0;
};

// Both stages in sequence (host tests; the board runs them on two tasks).
class HopConsumer {
 public:
  HopConsumer(music::TrackerFront* front, music::TrackerBack* back, const music::TrackerConfig& cfg,
              int64_t (*now_us)())
      : front_(front, cfg, now_us), back_(back, cfg, now_us) {}
  Consumed consume(const Hop& h, uint32_t live_gen) {
    if (!front_.consume(h, live_gen, &fr_)) return Consumed{};
    return back_.consume(fr_, live_gen);
  }
  Snapshot snapshot() const { return back_.snapshot(); }
  uint32_t sessions_reset() const { return back_.sessions_reset(); }

 private:
  FrontConsumer front_;
  BackConsumer back_;
  Frame fr_;
};

// Board-side health numbers, reported under "board" in the stats JSON.
struct BoardStats {
  float hop_mean_ms, hop_max_ms;
  uint32_t heap_free, heap_min, heap_largest, stack_free;
  float fps, draw_p99_ms, draw_max_ms, age_p95_ms;
  uint32_t overruns, queue_peak, stale_hops, sends_skipped, ring_overflow;
  int rssi;
  float lateness_max_ms;
  uint32_t uptime_s;
};

// Writes the JSON for GET /stats and the WebSocket telemetry. Returns the length (NUL-terminated), or 0 when
// it does not fit (buf then holds ""). No heap.
size_t stats_json(char* buf, size_t cap, const Snapshot& s, const Record* r, int n, const BoardStats& b);

// The WebSocket URL's query (without '?') names the page's sample rate: true only when one of its
// '&'-separated parameters is exactly rate=<music::kRate>. A page from before a reflash to another rate (or
// one that sends none) is refused before its session starts: its audio would be tracked at the wrong speed.
bool ws_rate_ok(const char* query);

// LED brightness while the board boots: min(lo, hi) until `start_us` (when the web server is up; -1: not yet),
// then a linear ramp to `hi` over `ramp_us`. The tree's supply browns out when WiFi powers up (RF calibration,
// association) under a bright strip, so the strip stays dim until the network is up.
uint8_t boot_brightness(int64_t now_us, int64_t start_us, uint8_t lo, uint8_t hi, int64_t ramp_us);

}  // namespace portal
