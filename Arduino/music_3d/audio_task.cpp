// audio_task.cpp -- I2S capture, sample clock and the beat tracker on core 0 (board only).
//
// Capture: ESP-IDF standard-mode I2S (not Arduino's I2SClass, whose DMA depth is fixed at 6 x 240 frames),
// Philips, 44.1 kHz, 32-bit slots, mono left, 8 DMA buffers of 441 frames (80 ms of slack for WiFi bursts on
// core 0). The receive ISR stamps every completed buffer into the SampleClock (sequence lock) and counts
// queue overflows (the driver then drops its oldest buffer). The task reads until it holds one 441-sample hop
// (50 ms read timeout) and dates the hop from the clock, so a backlog makes hops older, never newer.
//
// Gaps: a drop, a read error or a timeout discards the partial hop and marks a discontinuity; it is applied
// to the tracker just before the next hop, with the lost sample count from the hops' capture times (at
// least the counted samples), so a stalled clock or a re-created channel still advances the tracker's
// frame counter by the real time. A full reset empties the event queue (stale beats).
//
// Capture unavailable (init failing, or no complete hop for 500 ms): the safe ShowStatus is published so
// the show settles to warm white. After 2 s without a hop the channel is deleted and re-created; failed
// inits retry every 5 s. -DMUSIC_FAKE_I2S_FAIL=N makes the first N inits fail (bring-up).
#include "audio_task.h"

#include <Arduino.h>
#include <driver/i2s_std.h>
#include <esp_timer.h>
#include <freertos/task.h>

#include <atomic>
#include <new>

#include "sample_clock.h"

namespace {

constexpr int kHop = music::HopAssembler::kHopSamples;
constexpr uint32_t kDmaDesc = 8;
constexpr uint32_t kDmaFrames = 441;  // one hop per DMA buffer
constexpr int64_t kUnavailableUs = 500000;  // no hop this long: publish the safe status
constexpr int64_t kRecreateUs = 2000000;    // no hop this long: delete the channel and re-create it
constexpr int64_t kRetryUs = 5000000;       // between init attempts

music::TrackerConfig make_config() {
  music::TrackerConfig c;
#ifdef MIC_GAIN_DB
  c.agc = false;
  c.fixed_gain_db = (float)(MIC_GAIN_DB);
#endif
  c.silence_dbfs = (float)(SILENCE_DBFS);
  return c;
}

// ~80 kB, allocated once on the heap by audio_reserve() (never the task stack). A static object does not
// fit: the classic ESP32 links .data and .bss into one ~124 kB DRAM segment shared with WiFi and the core.
music::BeatTracker* s_trk = nullptr;
music::SampleClock s_clock;
music::HopAssembler s_hop;
int32_t s_raw[kHop];
float s_x[kHop];

i2s_chan_handle_t s_chan = nullptr;
uint64_t s_received = 0;                 // ISR only (reset while no channel exists)
std::atomic<uint32_t> s_overruns{0};     // ISR increments, since boot
QueueHandle_t s_events = nullptr, s_status = nullptr;

portMUX_TYPE s_mux = portMUX_INITIALIZER_UNLOCKED;
AudioStats s_stats = {};
uint64_t s_hop_sum_us = 0;

bool IRAM_ATTR on_recv(i2s_chan_handle_t, i2s_event_data_t*, void*) {
  s_received += kDmaFrames;
  s_clock.on_dma(s_received, esp_timer_get_time());
  return false;
}

bool IRAM_ATTR on_recv_q_ovf(i2s_chan_handle_t, i2s_event_data_t*, void*) {
  s_clock.on_drop(kDmaFrames);
  s_overruns.fetch_add(1, std::memory_order_relaxed);
  return false;
}

void stop_channel() {
  if (!s_chan) return;
  i2s_channel_disable(s_chan);
  i2s_del_channel(s_chan);
  s_chan = nullptr;
}

bool start_channel() {
  static int fake_failures = MUSIC_FAKE_I2S_FAIL;
  if (fake_failures > 0) {
    fake_failures--;
    Serial.printf("music: I2S init failed: injected (MUSIC_FAKE_I2S_FAIL, %d left); retry in 5 s\n",
                  fake_failures);
    return false;
  }
  i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
  cc.dma_desc_num = kDmaDesc;
  cc.dma_frame_num = kDmaFrames;
  esp_err_t e = i2s_new_channel(&cc, nullptr, &s_chan);
  const char* step = "i2s_new_channel";
  if (e == ESP_OK) {
    i2s_std_config_t sc = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(44100),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {.mclk = I2S_GPIO_UNUSED,
                     .bclk = (gpio_num_t)MIC_SCK,
                     .ws = (gpio_num_t)MIC_WS,
                     .dout = I2S_GPIO_UNUSED,
                     .din = (gpio_num_t)MIC_SD,
                     .invert_flags = {.mclk_inv = false, .bclk_inv = false, .ws_inv = false}},
    };
    sc.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;  // INMP441 L/R to GND: left channel
    step = "i2s_channel_init_std_mode";
    e = i2s_channel_init_std_mode(s_chan, &sc);
    if (e == ESP_OK) {
      i2s_event_callbacks_t cbs = {};
      cbs.on_recv = on_recv;
      cbs.on_recv_q_ovf = on_recv_q_ovf;
      step = "i2s_channel_register_event_callback";
      e = i2s_channel_register_event_callback(s_chan, &cbs, nullptr);
    }
    if (e == ESP_OK) {
      s_received = 0;  // no ISR runs before enable
      s_clock.reset();
      s_hop.reset();
      step = "i2s_channel_enable";
      e = i2s_channel_enable(s_chan);
    }
    if (e != ESP_OK) {
      i2s_del_channel(s_chan);
      s_chan = nullptr;
    }
  } else {
    s_chan = nullptr;
  }
  if (e != ESP_OK) {
    Serial.printf("music: I2S init failed: %s: %s; retry in 5 s\n", step, esp_err_to_name(e));
    return false;
  }
  Serial.printf("music: I2S capture started (SCK %d, WS %d, SD %d)\n", MIC_SCK, MIC_WS, MIC_SD);
  return true;
}

void publish_safe(int64_t stopped_us) {
  const music::ShowStatus st = music::safe_status(stopped_us);
  xQueueOverwrite(s_status, &st);
}

void send_event(const music::BeatEvent& ev) {
  if (xQueueSend(s_events, &ev, 0) == pdTRUE) return;
  music::BeatEvent oldest;  // full: drop the oldest
  xQueueReceive(s_events, &oldest, 0);
  xQueueSend(s_events, &ev, 0);
}

void audio_task(void*) {
  const int64_t boot_us = esp_timer_get_time();
  int64_t next_init_us = boot_us;
  int64_t last_hop_wall_us = boot_us;  // when the last hop completed (or capture (re)started)
  int64_t last_hop_end_us = 0;         // capture time of the last pushed hop
  bool had_hop = false;
  bool safe = true;                    // audio_begin published the safe status
  bool gap = false;                    // a discontinuity waits for the next hop
  uint32_t gap_lost = 0;               // samples counted lost since the last hop
  bool was_stopped = false;
  esp_err_t last_err = ESP_OK;

  for (;;) {
    const int64_t now = esp_timer_get_time();
    if (!s_chan) {
      if (now < next_init_us) {
        vTaskDelay(pdMS_TO_TICKS(50));
        continue;
      }
      next_init_us = now + kRetryUs;
      if (!start_channel()) {
        portENTER_CRITICAL(&s_mux);
        s_stats.init_failures++;
        portEXIT_CRITICAL(&s_mux);
        publish_safe(had_hop ? last_hop_end_us : boot_us);
        continue;
      }
      if (had_hop) gap = true;  // the stream restarted: the hops' capture times give the loss
      last_hop_wall_us = esp_timer_get_time();
      continue;
    }

    if (!safe && now - last_hop_wall_us >= kUnavailableUs) {
      publish_safe(last_hop_end_us);
      safe = true;
      portENTER_CRITICAL(&s_mux);
      s_stats.capturing = false;
      portEXIT_CRITICAL(&s_mux);
    }
    if (now - last_hop_wall_us >= kRecreateUs) {
      Serial.println("music: no audio for 2 s; re-creating the I2S channel");
      stop_channel();
      gap_lost += s_hop.discard();
      if (had_hop) gap = true;
      continue;  // re-init at next_init_us: attempts stay >= 5 s apart
    }

    // Read the rest of the hop.
    const int fill = s_hop.fill();
    size_t got = 0;
    const esp_err_t e = i2s_channel_read(s_chan, s_raw + fill, (size_t)(kHop - fill) * sizeof(int32_t), &got,
                                         pdMS_TO_TICKS(50));
    const uint32_t dropped = s_hop.on_read(s_clock, (int)(got / sizeof(int32_t)));
    if (dropped) {
      gap = true;
      gap_lost += dropped;
    }
    if (e != ESP_OK) {
      gap = true;
      gap_lost += s_hop.discard();
      if (e != last_err) Serial.printf("music: I2S read: %s\n", esp_err_to_name(e));
      last_err = e;
      if (e != ESP_ERR_TIMEOUT) vTaskDelay(1);  // an immediate error must not starve core 0
      continue;
    }
    last_err = ESP_OK;
    if (!s_hop.full()) continue;

    const int64_t t_end = s_hop.hop_end_us(s_clock);
    s_hop.next_hop();
    for (int i = 0; i < kHop; i++) s_x[i] = (float)(s_raw[i] >> 8) * (1.0f / 8388608.0f);  // INMP441: 24-bit

    if (gap && had_hop) {
      // Samples between the last hop's end and this hop's start, from the capture times; at least the
      // samples counted (drops and discarded partial hops).
      int64_t span = (t_end - last_hop_end_us) * 44100 / 1000000 - kHop;
      if (span < (int64_t)gap_lost) span = gap_lost;
      if (span > INT32_MAX) span = INT32_MAX;  // anything over 1 s is a full reset anyway
      const uint32_t lost = (uint32_t)span;
      const uint32_t full_before = s_trk->stats().full_resets;
      s_trk->discontinuity(lost, last_hop_end_us);
      if (s_trk->stats().full_resets != full_before) xQueueReset(s_events);  // stale beats
    }
    gap = false;
    gap_lost = 0;

    music::BeatEvent ev;
    const int64_t t0 = esp_timer_get_time();
    const bool emitted = s_trk->push_hop(s_x, t_end, &ev);
    const int64_t t1 = esp_timer_get_time();
    if (emitted) send_event(ev);
    const music::ShowStatus st = {s_trk->level_dbfs(), s_trk->gate_open(), s_trk->calm(),
                                  s_trk->stopped(), s_trk->gate_opened_us(), s_trk->gate_closed_us()};
    xQueueOverwrite(s_status, &st);
    had_hop = true;
    safe = false;
    last_hop_end_us = t_end;
    last_hop_wall_us = t1;

    const uint32_t hop_us = (uint32_t)(t1 - t0);
    const bool stop_edge = st.stopped && !was_stopped;
    was_stopped = st.stopped;
    portENTER_CRITICAL(&s_mux);
    s_stats.hops++;
    s_hop_sum_us += hop_us;
    if (hop_us > s_stats.hop_max_us) s_stats.hop_max_us = (float)hop_us;
    if (emitted) {
      s_stats.beats++;
      if (ev.downbeat) s_stats.downbeats++;
      if (ev.period_s > 0) s_stats.tempo_bpm = 60.f / ev.period_s;
    }
    if (stop_edge) s_stats.stops++;
    s_stats.discontinuities = s_trk->stats().count;
    s_stats.full_resets = s_trk->stats().full_resets;
    s_stats.capturing = true;
    s_stats.level_dbfs = st.level_dbfs;
    s_stats.gain_db = s_trk->gain_db();
    s_stats.gate_open = st.gate_open;
    s_stats.calm = st.calm;
    s_stats.stopped = st.stopped;
    portEXIT_CRITICAL(&s_mux);
  }
}

}  // namespace

bool audio_reserve() {
  if (!s_trk) s_trk = new (std::nothrow) music::BeatTracker(make_config());
  return s_trk != nullptr;
}

bool audio_begin(QueueHandle_t events, QueueHandle_t status) {
  s_events = events;
  s_status = status;
  s_stats.level_dbfs = -120.f;
  publish_safe(esp_timer_get_time());  // before the first hop
  if (!audio_reserve()) {
    Serial.printf("music: no %u bytes of heap for the beat tracker\n", (unsigned)sizeof(music::BeatTracker));
    return false;
  }
  return xTaskCreatePinnedToCore(audio_task, "audio", 8192, nullptr, 3, nullptr, 0) == pdPASS;
}

AudioStats audio_stats() {
  portENTER_CRITICAL(&s_mux);
  AudioStats s = s_stats;
  s.hop_mean_us = s.hops ? (float)(s_hop_sum_us / s.hops) : 0.f;  // integer us
  s_stats.hops = 0;
  s_stats.hop_max_us = 0;
  s_stats.beats = 0;
  s_stats.downbeats = 0;
  s_hop_sum_us = 0;
  portEXIT_CRITICAL(&s_mux);
  s.overruns = s_overruns.load(std::memory_order_relaxed);
  return s;
}

const char* audio_gain_mode() {
#ifdef MIC_GAIN_DB
  static char buf[24];
  snprintf(buf, sizeof buf, "fixed %.1f dB", (double)(MIC_GAIN_DB));
  return buf;
#else
  return "AGC";
#endif
}
