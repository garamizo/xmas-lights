// mic_capture_core.h -- the I2S capture loop as a state machine over a driver interface (host-compilable: no
// Arduino, FreeRTOS or ESP-IDF includes; tests/mic_capture_host.cpp replays scripts through it). The board's
// driver (mic_capture.cpp) does the IDF calls and the ISR; music_3d's audio task and music_layered's front task
// both run this machine, so their capture behaves the same and is pinned by host tests.
//
// One step() is one pass of the capture loop and blocks at most ~50 ms (a read, or the idle sleep):
// - No channel: before the retry time it sleeps 50 ms (kIdle); at the retry time it starts the channel
//   (kInitOk / kInitFailed). Attempts are kMicRetryUs apart, counted from the attempt, so a re-creation after a
//   long run starts at once and a failing init retries every 5 s. The first `fake_failures` attempts fail without
//   touching the driver (-DMUSIC_FAKE_I2S_FAIL bring-up).
// - kMicUnavailableUs without a hop: kUnavailable once (until the next hop; none before the first hop: the
//   caller published the safe status at boot). kMicRecreateUs without a hop: the channel is stopped, the partial
//   hop counts as lost and the re-init waits for the retry time (kRestart).
// - A read fills the hop in progress. A drop counted by the clock, an error or a timeout discards the partial
//   hop (its samples may lie on either side of the gap) and marks a gap; the gap and the counted loss ride on
//   the next hop (kHop), whose end is dated from the clock (sample_clock.h), so a backlog makes hops older,
//   never newer. Gaps before the first hop are not reported: there is no earlier hop to measure them from.
// - Overload: after a counted drop, or kMicNoWaitHops hops in a row whose reads never blocked kMicWaitedUs (the
//   reader is behind and never sleeps), it sleeps one tick so core 0's IDLE task feeds the task watchdog:
//   overload costs beats, not a watchdog reboot. The hops' yield runs at the start of the next step, after the
//   caller consumed the hop, as the loop did; so does the hop's wall time, the 500 ms / 2 s timers' reference
//   (a caller that blocks with a hop, e.g. on a full queue, does not count against the mic). An immediate read
//   error (not a timeout, which already blocked 50 ms) also sleeps a tick so a failing driver cannot starve the
//   core.
#pragma once
#include <stdint.h>

#include "audio_rate.h"
#include "sample_clock.h"

namespace music {

// One init attempt. step: the failing IDF call's name (serial); id: a short step id for telemetry, at most 12
// chars (new_channel, init_std, pulldown, callbacks, enable, fake); err: the esp_err_t.
struct MicInit {
  bool ok;
  const char* step;
  const char* id;
  int err;
};

enum class MicRead : uint8_t { kOk, kTimeout, kError };

class MicDriver {  // the board's IDF driver, or a test script
 public:
  virtual MicInit start() = 0;  // create + configure + enable; resets the clock before enabling
  virtual void stop() = 0;
  virtual MicRead read(int32_t* dst, int samples, int* got, int* err) = 0;  // blocks <= 50 ms
  virtual int64_t now_us() = 0;
  virtual void sleep_ms(int ms) = 0;  // vTaskDelay(pdMS_TO_TICKS(ms)) on the board
  virtual void sleep_tick() = 0;      // vTaskDelay(1)
  virtual ~MicDriver() = default;
};

enum class MicStep : uint8_t { kHop, kIdle, kInitOk, kInitFailed, kUnavailable, kRestart };

// raw: the hop's kHop 32-bit slots (valid until the next step); t_end_us: capture time of the hop's end; gap:
// samples were lost since the previous hop (drop, error, timeout or a re-created channel); counted_lost: the
// samples counted lost (0 without a gap; gap_lost_samples() turns it and the capture times into the loss).
struct MicHop {
  const int32_t* raw;
  int64_t t_end_us;
  bool gap;
  uint32_t counted_lost;
};

struct MicCounters {
  uint32_t init_failures, restarts, read_errors, yields;  // read_errors: failed reads, timeouts included
};

constexpr int64_t kMicUnavailableUs = 500000, kMicRecreateUs = 2000000, kMicRetryUs = 5000000;
constexpr int kMicNoWaitHops = 4;
constexpr int64_t kMicWaitedUs = 500;  // a read this long blocked for DMA (a ready copy takes ~10s of us)

class MicCapture {
 public:
  MicCapture(MicDriver& d, const SampleClock& clock, int fake_failures = 0)
      : d_(d), clock_(clock), fake_left_(fake_failures) {}

  // One pass of the loop; *out is valid only for kHop.
  MicStep step(MicHop* out) {
    if (hop_wall_due_) {  // the previous pass returned a hop, now used by the caller (the loop's t1 after push_hop)
      hop_wall_due_ = false;
      last_hop_wall_us_ = d_.now_us();
    }
    if (yield_due_) {  // the previous pass returned a hop after kMicNoWaitHops unblocked ones
      yield_due_ = false;
      yield();
    }
    const int64_t now = d_.now_us();
    if (!started_) {  // the first pass is boot: the first attempt is now
      started_ = true;
      next_init_us_ = now;
      last_hop_wall_us_ = now;
    }
    if (!chan_) return init(now);

    if (!safe_ && now - last_hop_wall_us_ >= kMicUnavailableUs) {
      safe_ = true;
      return MicStep::kUnavailable;
    }
    if (now - last_hop_wall_us_ >= kMicRecreateUs) {
      d_.stop();
      chan_ = false;
      gap_lost_ += hop_.discard();
      if (had_hop_) gap_ = true;
      counters_.restarts++;
      return MicStep::kRestart;  // re-init at next_init_us_: attempts stay >= kMicRetryUs apart
    }

    // Read the rest of the hop.
    const int fill = hop_.fill();
    int got = 0, err = 0;
    const MicRead r = d_.read(raw_ + fill, kHop - fill, &got, &err);
    if (d_.now_us() - now >= kMicWaitedUs) hop_waited_ = true;
    const uint32_t dropped = hop_.on_read(clock_, got);
    if (dropped) {
      gap_ = true;
      gap_lost_ += dropped;
      no_wait_hops_ = 0;
      yield();  // behind: let IDLE run (the drop is already counted; the backlog shrinks)
    }
    if (r != MicRead::kOk) {
      gap_ = true;
      gap_lost_ += hop_.discard();
      counters_.read_errors++;
      if (r == MicRead::kError) d_.sleep_tick();  // an immediate error must not starve the core
      return MicStep::kIdle;
    }
    if (!hop_.full()) return MicStep::kIdle;

    const int64_t t_end = hop_.hop_end_us(clock_);
    hop_.next_hop();
    out->raw = raw_;
    out->t_end_us = t_end;
    out->gap = gap_ && had_hop_;
    out->counted_lost = out->gap ? gap_lost_ : 0;
    gap_ = false;
    gap_lost_ = 0;
    had_hop_ = true;
    safe_ = false;
    last_hop_us_ = d_.now_us();
    hop_wall_due_ = true;  // the timers' reference: the start of the next step, after the caller used the hop

    no_wait_hops_ = hop_waited_ ? 0 : no_wait_hops_ + 1;
    hop_waited_ = false;
    if (no_wait_hops_ >= kMicNoWaitHops) {
      no_wait_hops_ = 0;
      yield_due_ = true;
    }
    return MicStep::kHop;
  }

  // A hop within the last kMicUnavailableUs. Not atomic, like counters() and last_init(): call these from the
  // stepping task only.
  bool capturing(int64_t now_us) const { return had_hop_ && now_us - last_hop_us_ < kMicUnavailableUs; }
  MicCounters counters() const { return counters_; }
  MicInit last_init() const { return last_init_; }  // the most recent attempt
  bool had_hop() const { return had_hop_; }

 private:
  MicStep init(int64_t now) {
    if (now < next_init_us_) {
      d_.sleep_ms(50);
      return MicStep::kIdle;
    }
    next_init_us_ = now + kMicRetryUs;
    if (fake_left_ > 0) {
      fake_left_--;
      last_init_ = {false, "fake", "fake", 0};
    } else {
      last_init_ = d_.start();
    }
    if (!last_init_.ok) {
      counters_.init_failures++;
      return MicStep::kInitFailed;
    }
    chan_ = true;
    hop_.reset();  // the driver reset the clock: both restart from an empty stream
    if (had_hop_) gap_ = true;  // the stream restarted: the hops' capture times give the loss
    last_hop_wall_us_ = d_.now_us();
    return MicStep::kInitOk;
  }

  void yield() {
    counters_.yields++;
    d_.sleep_tick();
  }

  MicDriver& d_;
  const SampleClock& clock_;
  HopAssembler hop_;
  int32_t raw_[kHop] = {};
  int fake_left_;
  bool started_ = false;
  bool chan_ = false;
  int64_t next_init_us_ = 0;
  int64_t last_hop_wall_us_ = 0;  // when the caller was done with the last hop (or the channel (re)started)
  int64_t last_hop_us_ = 0;       // when the last hop completed
  bool had_hop_ = false;
  bool safe_ = true;              // the caller published the safe status at boot
  bool gap_ = false;              // a discontinuity waits for the next hop
  uint32_t gap_lost_ = 0;         // samples counted lost since the last hop
  int no_wait_hops_ = 0;          // hops in a row whose reads never blocked
  bool hop_waited_ = false;       // a read of the hop in progress blocked
  bool yield_due_ = false;
  bool hop_wall_due_ = false;     // a hop was returned: stamp last_hop_wall_us_ at the next step's start
  MicCounters counters_ = {};
  MicInit last_init_ = {false, "none", "none", 0};
};

}  // namespace music
