// sample_clock.h -- capture times of I2S samples from DMA completion stamps (host-compilable: no Arduino,
// FreeRTOS or ESP-IDF includes; tests/music_host.cpp mode `clock` replays scripts through it).
//
// The I2S receive ISR calls on_dma(received_total, esp_timer_get_time()) for every completed DMA buffer and
// on_drop(n) when the driver's queue overflowed and dropped its oldest buffer. Sample k of the stream
// (dropped samples included) was captured at t_dma - (received_total - k) / 44100 s, so audio that waits in
// DMA is dated older, never newer. The newest (received_total, t_dma) pair is published with a sequence
// lock: one writer (the ISR), readers in the audio task retry while it changes.
#pragma once
#include <stdint.h>

#include <atomic>

namespace music {

constexpr int kClockRate = 44100;

class SampleClock {
 public:
  // Writer (ISR): `received_total` samples have completed DMA by `t_us`.
  void on_dma(uint64_t received_total, int64_t t_us) {
    const uint32_t s = seq_.load(std::memory_order_relaxed);
    seq_.store(s + 1, std::memory_order_relaxed);  // odd: write in progress
    std::atomic_thread_fence(std::memory_order_release);
    w_[0].store((uint32_t)received_total, std::memory_order_relaxed);
    w_[1].store((uint32_t)(received_total >> 32), std::memory_order_relaxed);
    w_[2].store((uint32_t)(uint64_t)t_us, std::memory_order_relaxed);
    w_[3].store((uint32_t)((uint64_t)t_us >> 32), std::memory_order_relaxed);
    seq_.store(s + 2, std::memory_order_release);
  }
  // Writer (ISR): the driver dropped `samples` received samples (its oldest queued buffer).
  void on_drop(uint32_t samples) { dropped_.fetch_add(samples, std::memory_order_relaxed); }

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
    seq_.store(0, std::memory_order_release);
  }

 private:
  std::atomic<uint32_t> seq_{0};
  std::atomic<uint32_t> w_[4] = {{0}, {0}, {0}, {0}};  // received_total lo/hi, t_us lo/hi
  std::atomic<uint32_t> dropped_{0};
};

// The audio task's side: it counts the samples it consumed (partial reads included) and the drops it has
// accounted, so a hop ending after `consumed` samples ends at stream index consumed + dropped.
class HopAssembler {
 public:
  static constexpr int kHopSamples = 441;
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

}  // namespace music
