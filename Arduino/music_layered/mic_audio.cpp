// mic_audio.cpp -- see mic_audio.h. Board only.
//
// Two tasks run the beat tracker's two halves (portal_core.h):
// - front task (core 0, next to WiFi and the http server): steps the capture (mic_capture_core.h; its first
//   step creates the I2S channel, here, so the interrupt is allocated on core 0 where the reads run). On a hop:
//   MicHopper -> FrontConsumer::consume (generation 1, always live) -> the frame queue, waiting while it is full
//   (the DMA buffers then fill; a drop is counted by the clock and becomes a gap on the next hop). On an init
//   failure or 500 ms without a hop: the safe status (the show settles to the warm glow). Init results and
//   re-creations go to the sketch's callback (telemetry). After each step it copies the capture's state for
//   mic_audio_stats(). The first init's result releases mic_audio_begin (s_first, a binary semaphore).
// - back task (core 1, next to the LED loop): net_audio's back task. Waits up to 100 ms for a frame;
//   BackConsumer::consume rebuilds the back half on the first frame (the events and telemetry queues are
//   emptied and the safe status is published), runs it, then publishes the ShowStatus, the snapshot mailbox,
//   one telemetry Record and, on a beat, a PortalEvent (drop-oldest). No processed frame for 500 ms: the safe
//   status once. (net_audio's takeover fence stays: with one generation it never fires.)
// Overload (MicCapture): after a counted drop, or 4 hops in a row whose reads never blocked, the front task
// sleeps one tick so core 0's IDLE task feeds the watchdog.
#include "mic_audio.h"

#include <Arduino.h>
#include <esp_heap_caps.h>
#include <esp_timer.h>
#include <freertos/semphr.h>
#include <freertos/task.h>
#include <string.h>

#include <atomic>
#include <new>

namespace {

constexpr int64_t kSilenceUs = 500000;      // no processed frame this long: publish the safe status
constexpr uint32_t kFrontStackBytes = 8192;  // front task stack (ESP32 FreeRTOS: in bytes); the front half
                                             // keeps two kHop-float hop buffers on it
constexpr uint32_t kBackStackBytes = 4096;   // back task stack (~2.5 kB used)
constexpr int kFrameQueueDepth = 4;          // frames between the two tasks (40 ms of audio)
constexpr int kMaxBootAllocs = 16;
constexpr uint32_t kLiveGen = 1;             // one session, forever
constexpr TickType_t kFirstInitWait = pdMS_TO_TICKS(1000);
// mic_capture.cpp's channel: 8 DMA buffers of one hop of 32-bit slots (the IDF's own overhead not counted).
constexpr uint32_t kDmaBytes = 8 * music::kHop * sizeof(int32_t);

// Boot only (setup(), before any task of ours runs; mic_audio_begin's record after the semaphore).
BootAlloc s_allocs[kMaxBootAllocs];
int s_n_allocs = 0;

// Allocated once by mic_audio_reserve(); after mic_audio_begin() the front half and its consumer are touched
// by the front task only, the back half and its consumer by the back task only.
music::TrackerFront* s_front = nullptr;
music::TrackerBack* s_back = nullptr;
portal::FrontConsumer* s_fc = nullptr;
portal::BackConsumer* s_bc = nullptr;
portal::Hop s_hop;         // the front task's hop (static: keeps ~0.5 kB off its stack)
portal::Frame s_frame_tx;  // the front task's send slot
portal::Frame s_frame_rx;  // the back task's receive slot

// Queues: thread-safe by construction. Set at boot, never changed.
QueueHandle_t s_frames = nullptr;     // portal::Frame: front task -> back task
QueueHandle_t s_telemetry = nullptr;  // portal::Record: back task -> monitor sender (httpd task)
QueueHandle_t s_snapshot = nullptr;   // portal::Snapshot, one slot: back task -> any reader
QueueHandle_t s_events = nullptr;     // PortalEvent: back task -> draw loop
QueueHandle_t s_status = nullptr;     // music::ShowStatus, one slot: front and back tasks -> draw loop
TaskHandle_t s_front_task = nullptr, s_back_task = nullptr;

// Set by mic_audio_set_event_fn before the tasks start; read by the front task only.
MicEventFn s_event_fn = nullptr;
// The first init's result: written by the front task before it gives s_first (once); read by mic_audio_begin
// after taking it. The semaphore orders the two; after a timeout begin never reads s_first_init.
SemaphoreHandle_t s_first = nullptr;
music::MicInit s_first_init = {false, "none", "none", 0};
bool s_first_seen = false;  // loop task: begin's take succeeded

std::atomic<uint32_t> s_live_gen{0};  // kLiveGen from mic_audio_begin

// Guarded by s_mux: the per-interval counters (back task writes the hop times and ring_overflow, the front
// task the queue peak; mic_audio_board_stats reads and resets) and the capture copy (front task writes after
// every step, mic_audio_stats reads).
portMUX_TYPE s_mux = portMUX_INITIALIZER_UNLOCKED;
uint32_t s_hops_done = 0;         // per interval
uint64_t s_hop_sum_us = 0;        // per interval (the slower half of each hop)
uint64_t s_front_sum_us = 0;      // per interval
uint64_t s_back_sum_us = 0;       // per interval
uint32_t s_hop_max_us = 0;        // per interval
uint32_t s_queue_peak = 0;        // per interval (frame queue)
uint32_t s_ring_overflow = 0;     // since boot
MicAudioStats s_mic = {false, false, 0, 0, 0, 0, 0, {false, "none", "none", 0}};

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
  // Constructed here, not at file scope: the channel (and so the I2S interrupt) is created by this task's first
  // step, on core 0; no static-init order with mic_capture.cpp; the hop buffer stays off the task stack.
  static music::MicCapture cap(mic_driver(), mic_clock(), MUSIC_FAKE_I2S_FAIL);
  static layered::MicHopper hopper;
  const int64_t boot_us = esp_timer_get_time();
  int64_t last_hop_end_us = 0;  // capture time of the last hop
  bool first_pending = true;    // the first init's result is still owed to mic_audio_begin

  for (;;) {
    music::MicHop h;
    const music::MicStep step = cap.step(&h);
    const int64_t now = esp_timer_get_time();
    if (step == music::MicStep::kHop) {
      last_hop_end_us = h.t_end_us;
      hopper.convert(h, &s_hop);
      if (s_fc->consume(s_hop, kLiveGen, &s_frame_tx)) {
        xQueueSend(s_frames, &s_frame_tx, portMAX_DELAY);  // MicCapture's timers start at the next step
        const uint32_t waiting = (uint32_t)uxQueueMessagesWaiting(s_frames);
        portENTER_CRITICAL(&s_mux);
        if (waiting > s_queue_peak) s_queue_peak = waiting;
        portEXIT_CRITICAL(&s_mux);
      }
    } else if (step == music::MicStep::kInitFailed || step == music::MicStep::kUnavailable) {
      if (step == music::MicStep::kInitFailed && !strcmp(cap.last_init().id, "fake"))
        Serial.println("music: I2S init failed: injected (MUSIC_FAKE_I2S_FAIL); retry in 5 s");
      publish_safe(cap.had_hop() ? last_hop_end_us : boot_us);
    } else if (step == music::MicStep::kRestart) {
      Serial.println("music: no audio for 2 s; re-creating the I2S channel");
    }

    {  // MicCapture's state is not atomic: other tasks read this copy (overruns/missed: mic_audio_stats)
      const music::MicCounters c = cap.counters();
      const MicAudioStats m = {cap.capturing(now), cap.had_hop(), 0, 0, c.init_failures, c.restarts, c.yields,
                               cap.last_init()};
      portENTER_CRITICAL(&s_mux);
      s_mic = m;
      portEXIT_CRITICAL(&s_mux);
    }
    if (step == music::MicStep::kInitOk || step == music::MicStep::kInitFailed ||
        step == music::MicStep::kRestart) {
      if (s_event_fn) s_event_fn(cap.last_init(), step, now);
    }
    if (first_pending && (step == music::MicStep::kInitOk || step == music::MicStep::kInitFailed)) {
      first_pending = false;
      s_first_init = cap.last_init();
      xSemaphoreGive(s_first);  // after the copy above: begin then sees this init's stats too
    }
  }
}

void back_task(void*) {
  int64_t last_hop_wall_us = esp_timer_get_time();  // when the last processed frame finished
  int64_t last_t_end_us = last_hop_wall_us;          // show time of the last processed frame
  bool safe = true;                                  // mic_audio_begin published the safe status

  for (;;) {
    const bool got = xQueueReceive(s_frames, &s_frame_rx, pdMS_TO_TICKS(100)) == pdTRUE;
    if (!safe && esp_timer_get_time() - last_hop_wall_us >= kSilenceUs) {
      publish_safe(last_t_end_us);
      safe = true;
    }
    if (!got) continue;

    const portal::Consumed c = s_bc->consume(s_frame_rx, s_live_gen.load());
    if (c.new_session) {  // the first frame: nothing older may reach the show
      xQueueReset(s_events);
      xQueueReset(s_telemetry);
      publish_safe(esp_timer_get_time());
    }
    if (!c.processed) continue;
    if (s_frame_rx.gen != s_live_gen.load()) continue;  // net_audio's takeover fence; never with one generation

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

bool mic_audio_reserve() {
  if (s_snapshot) return true;  // already done
  const music::TrackerConfig cfg = layered::tracker_config();
  s_back = new (std::nothrow) music::TrackerBack(cfg);  // the largest block first
  boot_alloc_record("tracker back half", sizeof(music::TrackerBack), s_back != nullptr);
  if (!s_back) return false;
  s_front = new (std::nothrow) music::TrackerFront(cfg);
  boot_alloc_record("tracker front half", sizeof(music::TrackerFront), s_front != nullptr);
  if (!s_front) return false;
  s_fc = new (std::nothrow) portal::FrontConsumer(s_front, cfg, esp_timer_get_time);
  boot_alloc_record("front consumer", sizeof(portal::FrontConsumer), s_fc != nullptr);
  if (!s_fc) return false;
  s_bc = new (std::nothrow) portal::BackConsumer(s_back, cfg, esp_timer_get_time);
  boot_alloc_record("back consumer", sizeof(portal::BackConsumer), s_bc != nullptr);
  if (!s_bc) return false;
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

void mic_audio_set_event_fn(MicEventFn fn) { s_event_fn = fn; }

bool mic_audio_begin(QueueHandle_t events, QueueHandle_t status) {
  if (!s_snapshot || !events || !status || s_front_task || s_back_task || s_first) return false;  // once only
  s_events = events;
  s_status = status;
  s_first = xSemaphoreCreateBinary();
  if (!s_first) return false;
  s_live_gen.store(kLiveGen);
  publish_safe(esp_timer_get_time());  // before the first hop
  const portal::Snapshot snap = s_bc->snapshot();  // the tasks do not run yet: no race on the tracker
  xQueueOverwrite(s_snapshot, &snap);
  bool ok = xTaskCreatePinnedToCore(back_task, "audio back", kBackStackBytes, nullptr, 3, &s_back_task, 1) == pdPASS;
  boot_alloc_record("back task stack", kBackStackBytes, ok);
  if (!ok) return false;
  ok = xTaskCreatePinnedToCore(front_task, "audio front", kFrontStackBytes, nullptr, 3, &s_front_task, 0) == pdPASS;
  boot_alloc_record("front task stack", kFrontStackBytes, ok);
  if (!ok) return false;
  // The front task's first step creates the channel and its DMA buffers (on core 0); wait for it so they come
  // before WiFi. Late or failed: not fatal, the task retries every 5 s (the sketch prints which). The record is
  // the init's result, not only the buffers' allocation: any init failure (MUSIC_FAKE_I2S_FAIL included) or no
  // result within 1 s prints FAILED.
  s_first_seen = xSemaphoreTake(s_first, kFirstInitWait) == pdTRUE;
  boot_alloc_record("mic first I2S init (DMA buffers)", kDmaBytes, s_first_seen && s_first_init.ok);
  return true;
}

bool mic_audio_first_init(music::MicInit* out) {
  if (!s_first_seen) return false;
  *out = s_first_init;
  return true;
}

uint32_t mic_audio_live_gen() { return s_live_gen.load(); }

int mic_audio_drain(portal::Record* out, int max) {
  int n = 0;
  while (s_telemetry && n < max && xQueueReceive(s_telemetry, &out[n], 0) == pdTRUE) n++;
  return n;
}

portal::Snapshot mic_audio_snapshot() {
  portal::Snapshot s = {};
  if (s_snapshot) xQueuePeek(s_snapshot, &s, 0);
  return s;
}

void mic_audio_board_stats(portal::BoardStats* b, float* front_mean_ms, float* back_mean_ms, uint32_t* hops) {
  portENTER_CRITICAL(&s_mux);
  b->hop_mean_ms = s_hops_done ? (float)(s_hop_sum_us / s_hops_done) * 1e-3f : 0.f;  // integer us
  const float fm = s_hops_done ? (float)(s_front_sum_us / s_hops_done) * 1e-3f : 0.f;
  const float bm = s_hops_done ? (float)(s_back_sum_us / s_hops_done) * 1e-3f : 0.f;
  b->hop_max_ms = (float)s_hop_max_us * 1e-3f;
  b->queue_peak = s_queue_peak;
  b->ring_overflow = s_ring_overflow;
  const uint32_t n = s_hops_done;
  s_hops_done = 0;
  s_hop_sum_us = 0;
  s_front_sum_us = 0;
  s_back_sum_us = 0;
  s_hop_max_us = 0;
  s_queue_peak = 0;
  portEXIT_CRITICAL(&s_mux);
  b->overruns = mic_overruns() + mic_missed();  // since boot (both counters are atomics)
  if (front_mean_ms) *front_mean_ms = fm;
  if (back_mean_ms) *back_mean_ms = bm;
  if (hops) *hops = n;
  const uint32_t sf = s_front_task ? (uint32_t)uxTaskGetStackHighWaterMark(s_front_task) : 0;  // bytes (ESP32)
  const uint32_t sb = s_back_task ? (uint32_t)uxTaskGetStackHighWaterMark(s_back_task) : 0;
  b->stack_free = sf < sb ? sf : sb;  // the tighter of the two tasks
  b->uptime_s = (uint32_t)(esp_timer_get_time() / 1000000);
}

MicAudioStats mic_audio_stats() {
  portENTER_CRITICAL(&s_mux);
  MicAudioStats m = s_mic;
  portEXIT_CRITICAL(&s_mux);
  m.overruns = mic_overruns();  // atomics, read fresh (the copy is only as new as the front task's last step)
  m.missed = mic_missed();
  return m;
}
