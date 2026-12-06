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
  uint32_t push_us;  // duration of push_hop only (the hop-time definition used in production)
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

class HopConsumer {
 public:
  // trk points at storage the consumer may rebuild in place (destroy + placement new): no allocation.
  HopConsumer(music::BeatTracker* trk, const music::TrackerConfig& cfg, int64_t (*now_us)())
      : trk_(trk), cfg_(cfg), now_us_(now_us) {}

  Consumed consume(const Hop& h, uint32_t live_gen);
  Snapshot snapshot() const;
  uint32_t sessions_reset() const { return sessions_reset_; }

 private:
  music::BeatTracker* trk_;
  music::TrackerConfig cfg_;
  int64_t (*now_us_)();
  uint32_t gen_ = 0;
  bool have_gen_ = false;
  int64_t prev_t_end_ = 0;
  uint32_t last_end_pos_ = 0, sessions_reset_ = 0;
  uint32_t disc_total_ = 0, resets_total_ = 0;  // of the sessions already rebuilt away
  float x_[kHop];  // the hop as float: a member, not 1.7 kB on the audio task's stack
};

// Writes the JSON for GET /stats and the WebSocket telemetry. Returns the length (NUL-terminated), or 0 when
// it does not fit (buf then holds ""). No heap.
size_t stats_json(char* buf, size_t cap, const Snapshot& s, const Record* r, int n, const BoardStats& b);

}  // namespace portal
