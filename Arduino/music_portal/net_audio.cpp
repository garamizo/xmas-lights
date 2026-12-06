// net_audio.cpp -- see net_audio.h. Board only.
//
// Audio task loop: wait up to 100 ms for a hop; HopConsumer::consume fences it by generation (a new
// generation rebuilds the tracker in place: no allocation); on a new session the events and telemetry queues
// are emptied and the safe status is published; every processed hop publishes the ShowStatus (as
// music_3d's audio_task.cpp), the snapshot mailbox, one telemetry Record and, on a beat, a PortalEvent
// (drop-oldest). No processed hop for 500 ms: the safe status once (the show fades to warm white).
#include "net_audio.h"

#include <Arduino.h>
#include <esp_heap_caps.h>
#include <esp_timer.h>
#include <freertos/task.h>

#include <atomic>
#include <new>

namespace {

constexpr int64_t kSilenceUs = 500000;  // no processed hop this long: publish the safe status
constexpr uint32_t kStackBytes = 8192;  // audio task stack (ESP32 FreeRTOS: in bytes)
constexpr int kMaxBootAllocs = 12;

music::TrackerConfig make_config() {
  music::TrackerConfig c;
  c.silence_dbfs = (float)(SILENCE_DBFS);
  return c;
}

// Boot only (setup(), before any task of ours runs).
BootAlloc s_allocs[kMaxBootAllocs];
int s_n_allocs = 0;

// Allocated once by net_audio_reserve(); after net_audio_begin() only the audio task touches them.
music::BeatTracker* s_trk = nullptr;
portal::HopConsumer* s_consumer = nullptr;
portal::Hop s_hop;  // the audio task's receive slot (static: keeps ~0.9 kB off its stack)

// Queues: thread-safe by construction. Set at boot, never changed.
QueueHandle_t s_hops = nullptr;       // portal::Hop: httpd task -> audio task
QueueHandle_t s_telemetry = nullptr;  // portal::Record: audio task -> stats sender (httpd task)
QueueHandle_t s_snapshot = nullptr;   // portal::Snapshot, one slot: audio task -> any reader
QueueHandle_t s_events = nullptr;     // PortalEvent: audio task -> draw loop
QueueHandle_t s_status = nullptr;     // music::ShowStatus, one slot: audio task -> draw loop
TaskHandle_t s_task = nullptr;

std::atomic<uint32_t> s_live_gen{0};  // written by the httpd task, read by the audio task and the sender

// Counters, guarded by s_mux: written by the httpd task (overruns, queue_peak) and the audio task (the rest),
// read and partly reset by net_audio_board_stats (draw loop).
portMUX_TYPE s_mux = portMUX_INITIALIZER_UNLOCKED;
uint32_t s_hops_done = 0;         // per interval
uint64_t s_hop_sum_us = 0;        // per interval
uint32_t s_hop_max_us = 0;        // per interval
uint32_t s_queue_peak = 0;        // per interval
uint32_t s_overruns = 0;          // since boot
uint32_t s_ring_overflow = 0;     // since boot

void publish_safe(int64_t stopped_us) {
  const music::ShowStatus st = music::safe_status(stopped_us);
  xQueueOverwrite(s_status, &st);
}

void send_event(const PortalEvent& ev) {  // as audio_task.cpp: full -> drop the oldest
  if (xQueueSend(s_events, &ev, 0) == pdTRUE) return;
  PortalEvent oldest;
  xQueueReceive(s_events, &oldest, 0);
  xQueueSend(s_events, &ev, 0);
}

void audio_task(void*) {
  int64_t last_hop_wall_us = esp_timer_get_time();  // when the last processed hop finished
  int64_t last_t_end_us = last_hop_wall_us;          // show time of the last processed hop
  bool safe = true;                                  // net_audio_begin published the safe status

  for (;;) {
    const bool got = xQueueReceive(s_hops, &s_hop, pdMS_TO_TICKS(100)) == pdTRUE;
    if (!safe && esp_timer_get_time() - last_hop_wall_us >= kSilenceUs) {
      publish_safe(last_t_end_us);
      safe = true;
    }
    if (!got) continue;

    const portal::Consumed c = s_consumer->consume(s_hop, s_live_gen.load());
    if (c.new_session) {  // the previous phone's beats and records must not reach the new session
      xQueueReset(s_events);
      xQueueReset(s_telemetry);
      publish_safe(esp_timer_get_time());
    }
    if (!c.processed) continue;

    if (c.emitted) send_event(PortalEvent{c.ev, s_hop.arrival_us});
    const music::ShowStatus st = {s_trk->level_dbfs(), s_trk->gate_open(), s_trk->calm(),
                                  s_trk->stopped(), s_trk->gate_opened_us(), s_trk->gate_closed_us()};
    xQueueOverwrite(s_status, &st);
    const portal::Snapshot snap = s_consumer->snapshot();
    xQueueOverwrite(s_snapshot, &snap);
    const bool recorded = xQueueSend(s_telemetry, &c.rec, 0) == pdTRUE;
    last_hop_wall_us = esp_timer_get_time();
    last_t_end_us = s_hop.t_end_us;
    safe = false;

    portENTER_CRITICAL(&s_mux);
    s_hops_done++;
    s_hop_sum_us += c.push_us;
    if (c.push_us > s_hop_max_us) s_hop_max_us = c.push_us;
    if (!recorded) s_ring_overflow++;
    portEXIT_CRITICAL(&s_mux);
  }
}

}  // namespace

void boot_alloc_record(const char* what, uint32_t bytes, bool ok) {
  if (s_n_allocs < kMaxBootAllocs) s_allocs[s_n_allocs++] = BootAlloc{what, bytes, ok};
}

int boot_allocs(const BootAlloc** list) {
  *list = s_allocs;
  return s_n_allocs;
}

bool net_audio_reserve() {
  if (s_snapshot) return true;  // already done
  s_trk = new (std::nothrow) music::BeatTracker(make_config());
  boot_alloc_record("beat tracker", sizeof(music::BeatTracker), s_trk != nullptr);
  if (!s_trk) return false;
  s_consumer = new (std::nothrow) portal::HopConsumer(s_trk, make_config(), esp_timer_get_time);
  boot_alloc_record("hop consumer", sizeof(portal::HopConsumer), s_consumer != nullptr);
  if (!s_consumer) return false;
  s_hops = xQueueCreate(kHopQueueDepth, sizeof(portal::Hop));
  boot_alloc_record("hop queue", kHopQueueDepth * sizeof(portal::Hop), s_hops != nullptr);
  if (!s_hops) return false;
  s_telemetry = xQueueCreate(kTelemetryDepth, sizeof(portal::Record));
  boot_alloc_record("telemetry queue", kTelemetryDepth * sizeof(portal::Record), s_telemetry != nullptr);
  if (!s_telemetry) return false;
  s_snapshot = xQueueCreate(1, sizeof(portal::Snapshot));
  boot_alloc_record("snapshot mailbox", sizeof(portal::Snapshot), s_snapshot != nullptr);
  return s_snapshot != nullptr;
}

bool net_audio_begin(QueueHandle_t events, QueueHandle_t status) {
  if (!s_snapshot || !events || !status) return false;
  s_events = events;
  s_status = status;
  publish_safe(esp_timer_get_time());  // before the first hop
  const portal::Snapshot snap = s_consumer->snapshot();  // the task does not run yet: no race on the tracker
  xQueueOverwrite(s_snapshot, &snap);
  const bool ok = xTaskCreatePinnedToCore(audio_task, "audio", kStackBytes, nullptr, 3, &s_task, AUDIO_CORE) == pdPASS;
  boot_alloc_record("audio task stack", kStackBytes, ok);
  return ok;
}

bool net_audio_push_hop(portal::Hop& h) {
  const bool ok = xQueueSend(s_hops, &h, pdMS_TO_TICKS(50)) == pdTRUE;
  const uint32_t waiting = (uint32_t)uxQueueMessagesWaiting(s_hops);
  portENTER_CRITICAL(&s_mux);
  if (!ok) s_overruns++;
  if (waiting > s_queue_peak) s_queue_peak = waiting;
  portEXIT_CRITICAL(&s_mux);
  return ok;
}

void net_audio_set_live_gen(uint32_t gen) { s_live_gen.store(gen); }

uint32_t net_audio_live_gen() { return s_live_gen.load(); }

int net_audio_drain(portal::Record* out, int max) {
  int n = 0;
  while (n < max && xQueueReceive(s_telemetry, &out[n], 0) == pdTRUE) n++;
  return n;
}

portal::Snapshot net_audio_snapshot() {
  portal::Snapshot s = {};
  if (s_snapshot) xQueuePeek(s_snapshot, &s, 0);
  return s;
}

void net_audio_board_stats(portal::BoardStats* b) {
  portENTER_CRITICAL(&s_mux);
  b->hop_mean_ms = s_hops_done ? (float)(s_hop_sum_us / s_hops_done) * 1e-3f : 0.f;  // integer us
  b->hop_max_ms = (float)s_hop_max_us * 1e-3f;
  b->overruns = s_overruns;
  b->queue_peak = s_queue_peak;
  b->ring_overflow = s_ring_overflow;
  s_hops_done = 0;
  s_hop_sum_us = 0;
  s_hop_max_us = 0;
  s_queue_peak = 0;
  portEXIT_CRITICAL(&s_mux);
  b->stack_free = s_task ? (uint32_t)uxTaskGetStackHighWaterMark(s_task) : 0;  // bytes on the ESP32
  b->uptime_s = (uint32_t)(esp_timer_get_time() / 1000000);
}
