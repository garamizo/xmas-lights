// stream_hops.h -- turns the phone's audio frames into hops (music::kHop samples) on the board clock.
// Host-compilable: no Arduino, FreeRTOS or ESP-IDF includes (tests/portal_host.cpp compiles it as is).
//
// Three things are kept apart (spec "Stream positions, loss and the board clock"):
//  - stream position (samples since Start): hop boundaries are at multiples of kHop from position 0 and
//    loss is counted from positions only (Hop::lost);
//  - show time t_end_us = origin + end_pos * 1e6 / kRate (int64, floor), the board clock;
//  - arrival time of the frame that held the hop's last sample (diagnostics, stale rule).
// Positions are uint32_t: they wrap after ~54 h of streaming (at 22 kHz), a session that long is out of scope.
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "audio_rate.h"

namespace portal {

constexpr int kHop = music::kHop, kRate = music::kRate, kMaxFrameSamples = 1024;  // the page sends ~440 (20 ms)
constexpr size_t kFrameHeaderBytes = 4;
constexpr int64_t kStaleUs = 1000000, kStaleCloseUs = 2000000, kDriftWindowUs = 2000000, kDriftStepUs = 2000;

// A frame is a uint32 LE first sample plus 1..1024 int16 samples: 6..2052 bytes, even payload.
inline bool frame_len_ok(size_t bytes) {
  return bytes >= kFrameHeaderBytes + 2 && bytes <= kFrameHeaderBytes + 2 * (size_t)kMaxFrameSamples &&
         ((bytes - kFrameHeaderBytes) & 1) == 0;
}

struct Hop {
  int16_t x[kHop];
  uint32_t gen;
  uint32_t end_pos;     // stream position after the hop's last sample (a multiple of kHop)
  uint32_t lost;        // this hop's start minus the end of the last hop the sink accepted
  int64_t t_end_us;     // show time (board clock) of end_pos
  int64_t arrival_us;   // board clock when the frame holding the hop's last sample arrived
};

enum class Push { kOk, kBackwards, kStale };

class StreamAssembler {
 public:
  void start(uint32_t gen) {
    *this = StreamAssembler();
    hop_.gen = gen;
  }

  // One frame: samples s[0..n) at stream position first_sample, arrived at arrival_us (board clock).
  // Completed hops go to sink(Hop&) -> bool (true = queued; false = refused, counted as loss in the next
  // hop). kBackwards: the frame starts before the end of what was already received (nothing changed).
  // kStale: the stream has been more than 1 s late for 2 s (the caller closes the session).
  template <class Sink>
  Push push(uint32_t first_sample, const int16_t* s, int n, int64_t arrival_us, Sink&& sink) {
    if (n <= 0) return Push::kOk;
    if ((int32_t)(first_sample - expect_) < 0) return Push::kBackwards;
    const uint32_t frame_end = first_sample + (uint32_t)n;

    // 1. origin: never dated after the arrival
    const int64_t anchor = arrival_us - pos_us(frame_end);
    if (!started_ || anchor < origin_) origin_ = anchor;
    started_ = true;

    // 2. drift window (lateness computed before any correction)
    const int64_t late = arrival_us - show_time(frame_end);
    if (!win_open_) {
      win_open_ = true;
      win_first_us_ = arrival_us;
      win_min_late_ = late;
    } else {
      if (late < win_min_late_) win_min_late_ = late;
      if (arrival_us - win_first_us_ >= kDriftWindowUs) {
        if (win_min_late_ > 0) origin_ += win_min_late_ < kDriftStepUs ? win_min_late_ : kDriftStepUs;
        win_open_ = false;  // the next frame opens a new window
      }
    }

    // 3. a forward jump discards the partial hop and skips to the next boundary
    if (first_sample != expect_) {
      fill_ = 0;
      hop_start_ = (uint32_t)(((uint64_t)first_sample + kHop - 1) / kHop * kHop);
    }
    expect_ = frame_end;

    // 4. cut hops
    int i = 0;
    const int32_t skip = (int32_t)(hop_start_ - first_sample);
    if (skip > 0) i = skip < n ? skip : n;
    while (i < n) {
      const int take = (kHop - fill_) < (n - i) ? (kHop - fill_) : (n - i);
      memcpy(hop_.x + fill_, s + i, (size_t)take * sizeof(int16_t));
      fill_ += take;
      i += take;
      if (fill_ == kHop && cut(arrival_us, sink) == Push::kStale) return Push::kStale;
    }
    return Push::kOk;
  }

  int64_t show_time(uint32_t pos) const { return origin_ + pos_us(pos); }
  uint32_t stale_hops() const { return stale_hops_; }
  int64_t max_lateness_us() const { return max_late_us_; }

 private:
  static int64_t pos_us(uint32_t pos) { return (int64_t)pos * 1000000 / kRate; }

  template <class Sink>
  Push cut(int64_t arrival_us, Sink& sink) {
    const uint32_t start = hop_start_, end = start + kHop;
    hop_start_ = end;
    fill_ = 0;
    hop_.end_pos = end;
    hop_.t_end_us = show_time(end);
    hop_.arrival_us = arrival_us;
    hop_.lost = start - last_end_;
    const int64_t lateness = arrival_us - hop_.t_end_us;
    if (lateness > max_late_us_) max_late_us_ = lateness;
    if (lateness > kStaleUs) {  // dropped, counted as loss by the next accepted hop
      stale_hops_++;
      if (!in_stale_run_) {
        in_stale_run_ = true;
        run_start_us_ = arrival_us;
      } else if (arrival_us - run_start_us_ >= kStaleCloseUs) {
        return Push::kStale;
      }
      return Push::kOk;
    }
    in_stale_run_ = false;
    if (sink(hop_)) last_end_ = end;
    return Push::kOk;
  }

  Hop hop_ = {};
  int fill_ = 0;
  uint32_t hop_start_ = 0;   // start position of the hop being filled
  uint32_t expect_ = 0;      // end of the samples received so far
  uint32_t last_end_ = 0;    // end of the last hop the sink accepted
  bool started_ = false;
  int64_t origin_ = 0;
  bool win_open_ = false;
  int64_t win_first_us_ = 0, win_min_late_ = 0;
  bool in_stale_run_ = false;
  int64_t run_start_us_ = 0;
  uint32_t stale_hops_ = 0;
  int64_t max_late_us_ = 0;
};

}  // namespace portal
