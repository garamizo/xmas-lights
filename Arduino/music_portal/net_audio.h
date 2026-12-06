// net_audio.h -- the network audio source: the hop queue fed by the WebSocket handler (httpd task) and two
// tasks that run the shared beat tracker on it in two halves: the front task (core 0, priority 3, next to
// WiFi and the http server: DC filter, level, gate, AGC, FFT and features) and the back task (core 1,
// priority 3, above the LED loop: stop gate, LSTM, DBN, vote, confidence). Neither core alone had room for
// the whole tracker next to WiFi or the LEDs (~8 ms per 10 ms hop on the board).
//
// Ownership: each tracker half and its consumer are touched by its own task only (after net_audio_begin).
// Exactly one TrackerBack steps, on one task: the LSTM's scratch buffers are static (beat_tracker.cpp).
// Everything else crosses tasks through FreeRTOS queues (hops, frames, events, status, telemetry, snapshot
// mailbox), one atomic (the live generation) or the s_mux-guarded counters in net_audio.cpp.
#pragma once
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <stdint.h>

#include "beat_tracker.h"
#include "portal_core.h"
#include "stream_hops.h"
#include "wave.h"

#ifndef SILENCE_DBFS
#define SILENCE_DBFS -60  // silence gate: no beats below this level (dBFS, pre-gain)
#endif

constexpr int kEventQueueDepth = 16;  // PortalEvent queue (draw loop)
constexpr int kHopQueueDepth = 16;    // hops between the WebSocket handler and the front task (160 ms of
                                      // network jitter; 16 x sizeof(portal::Hop) = 16 x 472 B ~ 7.4 kB at
                                      // 22 kHz; the frame queue behind it holds 4 more)
constexpr int kTelemetryDepth = 64;   // portal::Record queue drained by the stats sender

// A beat event plus the board-clock arrival of the frame that held the hop which carried it (event age).
struct PortalEvent {
  music::BeatEvent ev;
  int64_t arrival_us;
};

// Boot allocations, recorded before Serial starts (the tracker block must come first, before anything can
// fragment the heap) and printed in the .ino's boot report.
struct BootAlloc {
  const char* what;
  uint32_t bytes;
  bool ok;
};
void boot_alloc_record(const char* what, uint32_t bytes, bool ok);
int boot_allocs(const BootAlloc** list);  // returns the count

// Allocates, in this order, the tracker's back half (~51 kB contiguous) and front half (~30 kB), the two
// consumers, the hop queue (8 x Hop), the frame queue (4 x Frame), the telemetry queue (64 x Record) and the
// snapshot mailbox. Call first in setup(). Stops at the first failure.
bool net_audio_reserve();
// Starts the back task (core 1, priority 3, 4096 B stack) and the front task (core 0, priority 3, 8192 B).
// `events`: PortalEvent queue, depth kEventQueueDepth; `status`: music::ShowStatus queue, length 1.
// Publishes the safe status first.
bool net_audio_begin(QueueHandle_t events, QueueHandle_t status);

// httpd task (the StreamAssembler's sink): queues one hop, waiting up to 50 ms for room. false = dropped
// (counted in `overruns`; the assembler counts it as loss in the next hop).
bool net_audio_push_hop(portal::Hop& h);
// The live session generation: written by the httpd task at each WebSocket handshake, read by the front task
// before each hop and the back task before each frame (another generation never reaches the tracker) and by
// the sender.
void net_audio_set_live_gen(uint32_t gen);
uint32_t net_audio_live_gen();

// Stats sender (httpd task): takes up to `max` telemetry records, oldest first. Returns the count.
int net_audio_drain(portal::Record* out, int max);
// The tracker state after the last processed hop (any task).
portal::Snapshot net_audio_snapshot();
// Fills the audio-side fields of `b` (hop_mean_ms, hop_max_ms: the slower half of each hop; stack_free: the tighter
// task; overruns, queue_peak, ring_overflow, uptime_s) and, when given, the mean time of each half; resets
// the per-interval ones (hop times, queue peak). One caller only: the draw loop's once-per-second tick,
// which hands the result to portal_set_draw_stats.
void net_audio_board_stats(portal::BoardStats* b, float* front_mean_ms = nullptr, float* back_mean_ms = nullptr);
