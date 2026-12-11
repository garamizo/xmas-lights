// sample_clock.h -- capture times of I2S samples from DMA completion stamps (host-compilable: no Arduino,
// FreeRTOS or ESP-IDF includes; tests/music_host.cpp modes `clock` and `gapspan` replay scripts through it).
//
// The I2S receive ISR calls on_dma(samples, esp_timer_get_time()) for every DMA completion it handles and
// on_drop(n) when the driver's queue overflowed and dropped its oldest buffer. Sample k of the stream
// (dropped samples included) was captured at t_dma - (received_total - k) / kClockRate s, so audio that waits in
// DMA is dated older, never newer. The newest (received_total, t_dma) pair is published with a sequence
// lock: one writer (the ISR), readers in the audio task retry while it changes.
//
// Coalesced completions: the IDF RX ISR handles only the newest EOF descriptor, so an interrupt delayed past
// a buffer period reports one buffer for several; the earlier buffers' audio never reaches the queue and no
// overflow is signalled. on_dma() detects it from the stamp spacing: more than 1.5 buffer periods since the
// previous stamp means round(spacing / period) - 1 buffers were missed; they count as received and dropped,
// so the reader sees an ordinary drop (a discontinuity) and later hops keep their real capture times. (The
// drop count moves before the pair is published; on the board the ISR is allocated on the audio task's core,
// so the task never runs in between.)
//
// The writer side (on_dma, on_drop) runs in the I2S ISR, which is IRAM-safe (CONFIG_I2S_ISR_IRAM_SAFE=1:
// it runs while the flash cache is off). Both are always_inline so no out-of-line copy lands in flash (a
// call into flash with the cache off crashes); they use only integer add/compare/multiply and std::atomic
// loads/stores (no division, no float: the ESP32 forbids the FPU in an ISR).
#pragma once
#include <stdint.h>

#include <atomic>
#include <climits>

#include "audio_rate.h"

namespace music {

constexpr int kClockRate = kRate;

#define MUSIC_ISR_INLINE inline __attribute__((always_inline))

class SampleClock {
 public:
  // Writer (ISR): a DMA completion of `samples` samples handled at `t_us` (the buffer size, from the event).
  MUSIC_ISR_INLINE void on_dma(uint32_t samples, int64_t t_us) {
    if (have_t_ && samples > 0) {
      // spacing and period in units of 1 / (kClockRate * 1e6) s: dt_us * kClockRate against samples * 1e6 (32 x 32 ->
      // 64-bit products, inline on the ESP32; the spacing is capped at 10 s, far beyond kMaxMissed buffers)
      const int64_t gap_us = t_us - last_t_;
      const uint32_t dt_us = gap_us <= 0 ? 0u : gap_us > 10000000 ? 10000000u : (uint32_t)gap_us;
      uint64_t dt = (uint64_t)dt_us * (uint32_t)kClockRate;
      const uint64_t period = (uint64_t)samples * 1000000u;
      uint32_t missed = 0;  // round(dt / period) - 1 when dt > 1.5 periods
      while (missed < kMaxMissed && 2 * dt > 3 * period) {
        dt -= period;
        missed++;
      }
      if (missed) {
        rx_ += (uint64_t)missed * samples;
        dropped_.fetch_add(missed * samples, std::memory_order_relaxed);
        missed_buffers_.fetch_add(missed, std::memory_order_relaxed);
      }
    }
    have_t_ = true;
    last_t_ = t_us;
    rx_ += samples;
    const uint32_t s = seq_.load(std::memory_order_relaxed);
    seq_.store(s + 1, std::memory_order_relaxed);  // odd: write in progress
    std::atomic_thread_fence(std::memory_order_release);
    w_[0].store((uint32_t)rx_, std::memory_order_relaxed);
    w_[1].store((uint32_t)(rx_ >> 32), std::memory_order_relaxed);
    w_[2].store((uint32_t)(uint64_t)t_us, std::memory_order_relaxed);
    w_[3].store((uint32_t)((uint64_t)t_us >> 32), std::memory_order_relaxed);
    seq_.store(s + 2, std::memory_order_release);
  }
  // Writer (ISR): the driver dropped `samples` received samples (its oldest queued buffer). They were
  // counted by on_dma when they completed, so only the drop counter moves.
  MUSIC_ISR_INLINE void on_drop(uint32_t samples) { dropped_.fetch_add(samples, std::memory_order_relaxed); }

  // Reader: DMA buffers found missing from coalesced completions (also counted in dropped()); since
  // construction (reset() keeps it: a statistic, not stream state).
  uint32_t missed_buffers() const { return missed_buffers_.load(std::memory_order_relaxed); }
  // Reader: total samples dropped so far (wraps at 2^32; compare with unsigned differences).
  uint32_t dropped() const { return dropped_.load(std::memory_order_relaxed); }
  // Reader: the newest DMA pair.
  void newest(uint64_t* received_total, int64_t* t_us) const {
    uint32_t s0, s1, w0, w1, w2, w3;
    do {
      s0 = seq_.load(std::memory_order_acquire);
      w0 = w_[0].load(std::memory_order_relaxed);
      w1 = w_[1].load(std::memory_order_relaxed);
      w2 = w_[2].load(std::memory_order_relaxed);
      w3 = w_[3].load(std::memory_order_relaxed);
      std::atomic_thread_fence(std::memory_order_acquire);
      s1 = seq_.load(std::memory_order_relaxed);
    } while ((s0 & 1) || s0 != s1);
    *received_total = (uint64_t)w1 << 32 | w0;
    *t_us = (int64_t)((uint64_t)w3 << 32 | w2);
  }
  // Reader: capture time of the boundary just before stream sample `sample_index` (= the end of sample
  // sample_index - 1); pass the count of samples up to a hop's end to date the hop. Rounded to 1 us.
  int64_t capture_time(uint64_t sample_index) const {
    uint64_t rx;
    int64_t t;
    newest(&rx, &t);
    const int64_t behind = (int64_t)(rx - sample_index);  // > 0: samples received after the boundary
    const int64_t us = behind >= 0 ? (behind * 1000000 + kClockRate / 2) / kClockRate
                                   : -((-behind * 1000000 + kClockRate / 2) / kClockRate);
    return t - us;
  }
  // Only while no writer runs (the I2S channel is deleted): back to an empty stream.
  void reset() {
    for (auto& w : w_) w.store(0, std::memory_order_relaxed);
    dropped_.store(0, std::memory_order_relaxed);
    rx_ = 0;
    last_t_ = 0;
    have_t_ = false;
    seq_.store(0, std::memory_order_release);
  }

 private:
  // A longer stall has overrun the 8-buffer DMA ring anyway; the gap's length then comes from the capture
  // times (gap_lost_samples), and later hops stay correctly dated (stamps and indices move together).
  static constexpr uint32_t kMaxMissed = 64;
  // Writer-only state (the ISR).
  uint64_t rx_ = 0;      // samples received, missed buffers included
  int64_t last_t_ = 0;   // the previous stamp
  bool have_t_ = false;
  std::atomic<uint32_t> missed_buffers_{0};
  std::atomic<uint32_t> seq_{0};
  std::atomic<uint32_t> w_[4] = {{0}, {0}, {0}, {0}};  // received_total lo/hi, t_us lo/hi
  std::atomic<uint32_t> dropped_{0};
};

// The audio task's side: it counts the samples it consumed (partial reads included) and the drops it has
// accounted, so a hop ending after `consumed` samples ends at stream index consumed + dropped.
class HopAssembler {
 public:
  static constexpr int kHopSamples = kHop;
  int fill() const { return fill_; }       // samples of the hop in progress
  bool full() const { return fill_ >= kHopSamples; }
  // `n` samples were read into the hop buffer at fill(). Returns 0, or when the clock counted new drops: the
  // samples lost (the drops plus the partial hop, these n included, which is discarded: its samples may lie
  // on either side of the gap). Then fill() is 0.
  uint32_t on_read(const SampleClock& clk, int n) {
    consumed_ += (uint64_t)n;
    fill_ += n;
    const uint32_t d = clk.dropped();
    if (d == seen_) return 0;
    const uint32_t delta = d - seen_;
    seen_ = d;
    dropped_ += delta;
    return delta + discard();
  }
  // A read error or timeout: drop the partial hop; returns its sample count.
  uint32_t discard() {
    const uint32_t n = (uint32_t)fill_;
    fill_ = 0;
    return n;
  }
  // Capture time of the end of the hop in progress (call when full(), then next_hop()).
  int64_t hop_end_us(const SampleClock& clk) const { return clk.capture_time(consumed_ + dropped_); }
  void next_hop() { fill_ = 0; }
  void reset() { *this = HopAssembler(); }  // with SampleClock::reset(), when the channel is re-created

 private:
  uint64_t consumed_ = 0;  // samples read from the driver
  uint64_t dropped_ = 0;   // drops accounted
  uint32_t seen_ = 0;      // the clock's drop counter at the last check
  int fill_ = 0;
};

// Samples lost between two hops of the stream: from their capture times (the end of the previous hop and the
// end of this one, one hop apart when nothing is lost), at least `counted` (the drops and discarded partial
// hops the audio task counted). The times cover a stalled clock or a re-created channel; `counted` covers a
// clock that restarted. Clamped to INT32_MAX (anything over 1 s is a full reset anyway).
inline uint32_t gap_lost_samples(int64_t prev_end_us, int64_t end_us, uint32_t counted) {
  int64_t span = (end_us - prev_end_us) * kClockRate / 1000000 - HopAssembler::kHopSamples;
  if (span < (int64_t)counted) span = counted;
  if (span > INT32_MAX) span = INT32_MAX;
  return (uint32_t)span;
}

}  // namespace music
