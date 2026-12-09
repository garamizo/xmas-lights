// mic_audio.h -- the tree microphone as music_layered's audio source (board only; replaces music_portal's
// net_audio in this firmware). Two tasks run the shared beat tracker in two halves, as net_audio's:
// - front task (core 0, priority 3, next to WiFi and the http server): steps music::MicCapture over the IDF
//   I2S driver (mic_capture.h; the channel is created inside this task, so the I2S interrupt runs on the
//   reading core), turns each hop into a portal::Hop (layered::MicHopper, generation 1), runs the front half
//   (portal::FrontConsumer: DC filter, level, gate, AGC, FFT, features) and sends the frame to the back task.
// - back task (core 1, priority 3, above the LED loop): net_audio's back task (stop gate, LSTM, DBN, vote,
//   confidence; events, status, snapshot, telemetry records).
//
// Ownership: each tracker half and its consumer, the MicCapture and the MicHopper are touched by their own task
// only (after mic_audio_begin). Exactly one TrackerBack steps, on one task: the LSTM's scratch buffers are static
// (beat_tracker.cpp). Everything else crosses tasks through FreeRTOS queues (frames, events, status, telemetry,
// snapshot mailbox), one atomic (the live generation), the first-init semaphore or the s_mux-guarded counters
// and capture copy in mic_audio.cpp.
#pragma once
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <stdint.h>

#include "beat_tracker.h"
#include "mic_capture.h"  // MIC_SCK/WS/SD (common/mic_pins.h), mic_slot_name(), MicInit, MicStep
#include "mic_hops.h"     // SILENCE_DBFS, layered::tracker_config()
#include "portal_core.h"
#include "wave.h"

constexpr int kEventQueueDepth = 16;  // PortalEvent queue (draw loop)
constexpr int kTelemetryDepth = 64;   // portal::Record queue drained by the monitor's sender

// A beat event plus the capture time of the hop that carried it (event age = mic-to-light latency).
struct PortalEvent {
  music::BeatEvent ev;
  int64_t arrival_us;
};

// Boot allocations, recorded as they happen (the tracker block first, before anything can fragment the heap;
// most of them before Serial starts) and printed in the .ino's boot report.
struct BootAlloc {
  const char* what;
  uint32_t bytes;
  bool ok;
};
void boot_alloc_record(const char* what, uint32_t bytes, bool ok);
int boot_allocs(const BootAlloc** list);  // returns the count

// The capture's state as the front task last copied it (after each of its steps). `capturing` (and had_hop,
// init_failures, restarts, last_init) can be stale while the front task blocks on a full frame queue (the back
// task behind): it copies them only between steps. overruns and missed still count then (read fresh from the
// driver).
struct MicAudioStats {
  bool capturing, had_hop;  // capturing: a hop within the last 500 ms
  uint32_t overruns, missed, init_failures, restarts, yields;  // overruns/missed: DMA buffers, since boot
  music::MicInit last_init;  // the most recent init attempt ({false, "none", "none", 0} before the first)
};

// Init results and re-creations, for telemetry: called on the front task (core 0) for kInitOk, kInitFailed and
// kRestart, with the attempt (`init`, meaningful for the two init steps) and the time. Keep it short (the first
// init happens during mic_audio_begin, inside setup()).
using MicEventFn = void (*)(const music::MicInit& init, music::MicStep step, int64_t at_us);

// Allocates, in this order, the tracker's back half (~51 kB contiguous) and front half (~30 kB), the two
// consumers, the frame queue (4 x Frame), the telemetry queue (64 x Record) and the snapshot mailbox. Call first
// in setup(). Stops at the first failure.
bool mic_audio_reserve();
// Before mic_audio_begin (the first init reports at once). nullptr: no callback.
void mic_audio_set_event_fn(MicEventFn fn);
// Sets the live generation to 1, publishes the safe status, starts the back task (core 1, 4096 B stack) and the
// front task (core 0, 8192 B), then waits up to 1 s for the front task's first I2S init (its DMA buffers come
// before WiFi fragments the heap); records the result as the boot allocation "mic first I2S init (DMA buffers)"
// (FAILED for any failed or late first init, not only a failed allocation). A failed or late first init is not
// fatal (the front task retries every 5 s): only a task that cannot start returns false.
// `events`: PortalEvent queue, depth kEventQueueDepth; `status`: music::ShowStatus queue, length 1.
bool mic_audio_begin(QueueHandle_t events, QueueHandle_t status);
// The first init's result as mic_audio_begin saw it; false: none within the 1 s (or begin never ran).
bool mic_audio_first_init(music::MicInit* out);

// 1 after mic_audio_begin (one session, forever), 0 before.
uint32_t mic_audio_live_gen();
// Monitor sender (httpd task): takes up to `max` telemetry records, oldest first. Returns the count.
int mic_audio_drain(portal::Record* out, int max);
// The tracker state after the last processed hop (any task).
portal::Snapshot mic_audio_snapshot();
// Fills the audio-side fields of `b` (hop_mean_ms, hop_max_ms: the slower half of each hop; stack_free: the
// tighter task; overruns: the mic's dropped DMA buffers since boot (queue overflows + coalesced buffers);
// queue_peak: the frame queue's; ring_overflow; uptime_s) and, when given, the mean time of each half (0 without
// hops) and the number of hops processed; resets the per-interval ones (hop times and count, queue peak). One
// caller only: the draw loop's once-per-second tick.
void mic_audio_board_stats(portal::BoardStats* b, float* front_mean_ms = nullptr, float* back_mean_ms = nullptr,
                           uint32_t* hops = nullptr);
// Any task.
MicAudioStats mic_audio_stats();
