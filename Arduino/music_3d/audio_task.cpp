// audio_task.cpp -- the microphone and the beat tracker on core 0 (board only).
//
// Capture: music::MicCapture (mic_capture_core.h, host-tested) over the IDF driver (mic_capture.h), stepped by
// the audio task on core 0, which also initializes the channel (the ISR must run on the reading core). Each
// hop's 32-bit slots become floats ((raw >> 8) / 2^23: the INMP441's 24 bits), dated from the SampleClock, so a
// backlog makes hops older, never newer.
//
// Gaps: a drop, a read error, a timeout or a re-created channel marks a discontinuity; it is applied to the
// tracker just before the next hop, with the lost sample count from the hops' capture times (at least the
// counted samples; music::gap_lost_samples), so a stalled clock or a re-created channel still advances the
// tracker's frame counter by the real time. A full reset empties the event queue (stale beats).
//
// Overload: MicCapture sleeps one tick after a counted drop, or after kMicNoWaitHops hops in a row whose reads
// never blocked, so core 0's IDLE task runs and feeds the task watchdog: overload costs beats, not a reboot.
//
// Capture unavailable (init failing, or no complete hop for 500 ms): the safe ShowStatus is published so
// the show settles to warm white. After 2 s without a hop the channel is deleted and re-created; failed
// inits retry every 5 s. -DMUSIC_FAKE_I2S_FAIL=N makes the first N inits fail (bring-up).
#include "audio_task.h"

#include <Arduino.h>
#include <esp_heap_caps.h>
#include <esp_timer.h>
#include <freertos/task.h>
#include <string.h>

#include <new>

#include "mic_capture.h"
#include "sample_clock.h"

namespace {

constexpr int kHop = music::kHop;
constexpr uint32_t kStackBytes = 8192;     // audio task stack (ESP32 FreeRTOS: in bytes)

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
float s_x[kHop];

QueueHandle_t s_events = nullptr, s_status = nullptr;
TaskHandle_t s_task = nullptr;

portMUX_TYPE s_mux = portMUX_INITIALIZER_UNLOCKED;
AudioStats s_stats = {};
uint64_t s_hop_sum_us = 0;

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
  // Constructed here, not at file scope: no static-init order with mic_capture.cpp, and its hop buffer stays
  // off the task stack.
  static music::MicCapture cap(mic_driver(), mic_clock(), MUSIC_FAKE_I2S_FAIL);
  const int64_t boot_us = esp_timer_get_time();
  int64_t last_hop_end_us = 0;         // capture time of the last pushed hop
  bool was_stopped = false;

  for (;;) {
    music::MicHop h;
    const music::MicStep step = cap.step(&h);
    if (step == music::MicStep::kInitFailed || step == music::MicStep::kUnavailable) {
      if (step == music::MicStep::kInitFailed && !strcmp(cap.last_init().id, "fake"))
        Serial.println("music: I2S init failed: injected (MUSIC_FAKE_I2S_FAIL); retry in 5 s");
      publish_safe(cap.had_hop() ? last_hop_end_us : boot_us);
    } else if (step == music::MicStep::kRestart) {
      Serial.println("music: no audio for 2 s; re-creating the I2S channel");
    }
    const music::MicCounters c = cap.counters();
    if (step != music::MicStep::kHop) {
      portENTER_CRITICAL(&s_mux);
      if (step == music::MicStep::kInitFailed || step == music::MicStep::kUnavailable) s_stats.capturing = false;
      s_stats.yields = c.yields;
      s_stats.init_failures = c.init_failures;
      portEXIT_CRITICAL(&s_mux);
      continue;
    }

    for (int i = 0; i < kHop; i++) s_x[i] = (float)(h.raw[i] >> 8) * (1.0f / 8388608.0f);  // INMP441: 24-bit

    if (h.gap) {
      const uint32_t lost = music::gap_lost_samples(last_hop_end_us, h.t_end_us, h.counted_lost);
      const uint32_t full_before = s_trk->stats().full_resets;
      s_trk->discontinuity(lost, last_hop_end_us);
      if (s_trk->stats().full_resets != full_before) xQueueReset(s_events);  // stale beats
    }

    music::BeatEvent ev;
    const int64_t t0 = esp_timer_get_time();
    const bool emitted = s_trk->push_hop(s_x, h.t_end_us, &ev);
    const int64_t t1 = esp_timer_get_time();
    if (emitted) send_event(ev);
    const music::ShowStatus st = {s_trk->level_dbfs(), s_trk->gate_open(), s_trk->calm(),
                                  s_trk->stopped(), s_trk->gate_opened_us(), s_trk->gate_closed_us()};
    xQueueOverwrite(s_status, &st);
    last_hop_end_us = h.t_end_us;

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
    s_stats.yields = c.yields;
    s_stats.init_failures = c.init_failures;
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
    Serial.printf("music: no %u bytes of contiguous heap for the beat tracker (largest free block %u)\n",
                  (unsigned)sizeof(music::BeatTracker),
                  (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));
    return false;
  }
  return xTaskCreatePinnedToCore(audio_task, "audio", kStackBytes, nullptr, 3, &s_task, 0) == pdPASS;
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
  s.overruns = mic_overruns();
  s.missed = mic_missed();
  s.stack_free = s_task ? (uint32_t)uxTaskGetStackHighWaterMark(s_task) : 0;  // bytes on the ESP32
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
