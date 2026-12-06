// net_audio.cpp -- see net_audio.h. Board only.
//
// Two tasks run the beat tracker's two halves (portal_core.h):
// - front task (core 0, next to WiFi and the http server): waits for a hop; FrontConsumer::consume fences
//   it by generation (a new generation rebuilds the front half in place: no allocation), runs the front
//   half and sends the frame to the back task, waiting while the frame queue is full (the hop queue then
//   fills and its overruns are counted as loss, as before).
// - back task (core 1, next to the LED loop): waits up to 100 ms for a frame; BackConsumer::consume drops
//   one whose generation is no longer live (in flight at a takeover), rebuilds the back half on a new
//   session (the events and telemetry queues are emptied and the safe status is published), runs it, then
//   publishes the ShowStatus (as music_3d's audio_task.cpp), the snapshot mailbox, one telemetry Record and,
//   on a beat, a PortalEvent (drop-oldest). No processed frame for 500 ms: the safe status once.
#include "net_audio.h"

#include <Arduino.h>
#include <esp_heap_caps.h>
#include <esp_timer.h>
#include <freertos/task.h>

#include <atomic>
#include <new>

namespace {

constexpr int64_t kSilenceUs = 500000;      // no processed frame this long: publish the safe status
constexpr uint32_t kFrontStackBytes = 8192;  // front task stack (ESP32 FreeRTOS: in bytes); the front half
                                             // keeps two kHop-float hop buffers on it
constexpr uint32_t kBackStackBytes = 4096;   // back task stack (~2.5 kB used)
constexpr int kFrameQueueDepth = 4;          // frames between the two tasks (40 ms of audio)
constexpr int kMaxBootAllocs = 16;

music::TrackerConfig make_config() {
  music::TrackerConfig c;
  c.silence_dbfs = (float)(SILENCE_DBFS);
  return c;
}

// Boot only (setup(), before any task of ours runs).
BootAlloc s_allocs[kMaxBootAllocs];
int s_n_allocs = 0;

// Allocated once by net_audio_reserve(); after net_audio_begin() the front half and its consumer are touched
// by the front task only, the back half and its consumer by the back task only.
music::TrackerFront* s_front = nullptr;
music::TrackerBack* s_back = nullptr;
portal::FrontConsumer* s_fc = nullptr;
portal::BackConsumer* s_bc = nullptr;
portal::Hop s_hop;         // the front task's receive slot (static: keeps ~0.9 kB off its stack)
portal::Frame s_frame_tx;  // the front task's send slot
portal::Frame s_frame_rx;  // the back task's receive slot

// Queues: thread-safe by construction. Set at boot, never changed.
QueueHandle_t s_hops = nullptr;       // portal::Hop: httpd task -> front task
QueueHandle_t s_frames = nullptr;     // portal::Frame: front task -> back task
QueueHandle_t s_telemetry = nullptr;  // portal::Record: back task -> stats sender (httpd task)
QueueHandle_t s_snapshot = nullptr;   // portal::Snapshot, one slot: back task -> any reader
QueueHandle_t s_events = nullptr;     // PortalEvent: back task -> draw loop
QueueHandle_t s_status = nullptr;     // music::ShowStatus, one slot: back task -> draw loop
TaskHandle_t s_front_task = nullptr, s_back_task = nullptr;

std::atomic<uint32_t> s_live_gen{0};  // written by the httpd task, read by both tasks and the sender

// Counters, guarded by s_mux: written by the httpd task (overruns, queue_peak) and the back task (the rest),
// read and partly reset by net_audio_board_stats (draw loop).
portMUX_TYPE s_mux = portMUX_INITIALIZER_UNLOCKED;
uint32_t s_hops_done = 0;         // per interval
uint64_t s_hop_sum_us = 0;        // per interval (the slower half of each hop)
uint64_t s_front_sum_us = 0;      // per interval
uint64_t s_back_sum_us = 0;       // per interval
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

void front_task(void*) {
  for (;;) {
    if (xQueueReceive(s_hops, &s_hop, portMAX_DELAY) != pdTRUE) continue;
    if (!s_fc->consume(s_hop, s_live_gen.load(), &s_frame_tx)) continue;
    xQueueSend(s_frames, &s_frame_tx, portMAX_DELAY);
  }
}

void back_task(void*) {
  int64_t last_hop_wall_us = esp_timer_get_time();  // when the last processed frame finished
  int64_t last_t_end_us = last_hop_wall_us;          // show time of the last processed frame
  bool safe = true;                                  // net_audio_begin published the safe status

  for (;;) {
    const bool got = xQueueReceive(s_frames, &s_frame_rx, pdMS_TO_TICKS(100)) == pdTRUE;
    if (!safe && esp_timer_get_time() - last_hop_wall_us >= kSilenceUs) {
      publish_safe(last_t_end_us);
      safe = true;
    }
    if (!got) continue;

    const portal::Consumed c = s_bc->consume(s_frame_rx, s_live_gen.load());
    if (c.new_session) {  // the previous phone's beats and records must not reach the new session
      xQueueReset(s_events);
      xQueueReset(s_telemetry);
      publish_safe(esp_timer_get_time());
    }
    if (!c.processed) continue;
    // The http task (core 0) may have started a newer session while this frame ran (core 1): publish
    // nothing of the old phone. Its records and snapshot would be filtered by the sender anyway; this also
    // keeps its beat and status from the draw loop.
    if (s_frame_rx.gen != s_live_gen.load()) continue;

    if (c.emitted) send_event(PortalEvent{c.ev, s_frame_rx.arrival_us});
    const music::ShowStatus st = {s_frame_rx.level_dbfs, s_frame_rx.gate, s_back->confidence().calm(),
                                  s_back->confidence().stopped(), s_frame_rx.gate_opened_us,
                                  s_frame_rx.gate_closed_us};
    xQueueOverwrite(s_status, &st);
    const portal::Snapshot snap = s_bc->snapshot();
    xQueueOverwrite(s_snapshot, &snap);
    const bool recorded = xQueueSend(s_telemetry, &c.rec, 0) == pdTRUE;
    last_hop_wall_us = esp_timer_get_time();
    last_t_end_us = s_frame_rx.f.t_end_us;
    safe = false;

    portENTER_CRITICAL(&s_mux);
    s_hops_done++;
    s_hop_sum_us += c.push_us;
    s_front_sum_us += c.front_us;
    s_back_sum_us += c.back_us;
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
  s_back = new (std::nothrow) music::TrackerBack(make_config());  // the largest block first
  boot_alloc_record("tracker back half", sizeof(music::TrackerBack), s_back != nullptr);
  if (!s_back) return false;
  s_front = new (std::nothrow) music::TrackerFront(make_config());
  boot_alloc_record("tracker front half", sizeof(music::TrackerFront), s_front != nullptr);
  if (!s_front) return false;
  s_fc = new (std::nothrow) portal::FrontConsumer(s_front, make_config(), esp_timer_get_time);
  boot_alloc_record("front consumer", sizeof(portal::FrontConsumer), s_fc != nullptr);
  if (!s_fc) return false;
  s_bc = new (std::nothrow) portal::BackConsumer(s_back, make_config(), esp_timer_get_time);
  boot_alloc_record("back consumer", sizeof(portal::BackConsumer), s_bc != nullptr);
  if (!s_bc) return false;
  s_hops = xQueueCreate(kHopQueueDepth, sizeof(portal::Hop));
  boot_alloc_record("hop queue", kHopQueueDepth * sizeof(portal::Hop), s_hops != nullptr);
  if (!s_hops) return false;
  s_frames = xQueueCreate(kFrameQueueDepth, sizeof(portal::Frame));
  boot_alloc_record("frame queue", kFrameQueueDepth * sizeof(portal::Frame), s_frames != nullptr);
  if (!s_frames) return false;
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
  const portal::Snapshot snap = s_bc->snapshot();  // the tasks do not run yet: no race on the tracker
  xQueueOverwrite(s_snapshot, &snap);
  bool ok = xTaskCreatePinnedToCore(back_task, "audio back", kBackStackBytes, nullptr, 3, &s_back_task, 1) == pdPASS;
  boot_alloc_record("back task stack", kBackStackBytes, ok);
  if (!ok) return false;
  ok = xTaskCreatePinnedToCore(front_task, "audio front", kFrontStackBytes, nullptr, 3, &s_front_task, 0) == pdPASS;
  boot_alloc_record("front task stack", kFrontStackBytes, ok);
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

void net_audio_board_stats(portal::BoardStats* b, float* front_mean_ms, float* back_mean_ms) {
  portENTER_CRITICAL(&s_mux);
  b->hop_mean_ms = s_hops_done ? (float)(s_hop_sum_us / s_hops_done) * 1e-3f : 0.f;  // integer us
  const float fm = s_hops_done ? (float)(s_front_sum_us / s_hops_done) * 1e-3f : 0.f;
  const float bm = s_hops_done ? (float)(s_back_sum_us / s_hops_done) * 1e-3f : 0.f;
  b->hop_max_ms = (float)s_hop_max_us * 1e-3f;
  b->overruns = s_overruns;
  b->queue_peak = s_queue_peak;
  b->ring_overflow = s_ring_overflow;
  s_hops_done = 0;
  s_hop_sum_us = 0;
  s_front_sum_us = 0;
  s_back_sum_us = 0;
  s_hop_max_us = 0;
  s_queue_peak = 0;
  portEXIT_CRITICAL(&s_mux);
  if (front_mean_ms) *front_mean_ms = fm;
  if (back_mean_ms) *back_mean_ms = bm;
  const uint32_t sf = s_front_task ? (uint32_t)uxTaskGetStackHighWaterMark(s_front_task) : 0;  // bytes (ESP32)
  const uint32_t sb = s_back_task ? (uint32_t)uxTaskGetStackHighWaterMark(s_back_task) : 0;
  b->stack_free = sf < sb ? sf : sb;  // the tighter of the two tasks
  b->uptime_s = (uint32_t)(esp_timer_get_time() / 1000000);
}
