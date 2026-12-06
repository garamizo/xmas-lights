// net_audio.h -- the network audio source: the hop queue fed by the WebSocket handler (httpd task) and the
// audio task (core 0, priority 3, as music_3d's audio_task.cpp) that runs the shared beat tracker on it.
//
// Ownership: the tracker and the HopConsumer are touched by the audio task only (after net_audio_begin).
// Everything else crosses tasks through FreeRTOS queues (hop queue, events, status, telemetry, snapshot
// mailbox), one atomic (the live generation) or the s_mux-guarded counters in net_audio.cpp.
#pragma once
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <stdint.h>

#include "beat_tracker.h"
#include "portal_core.h"
#include "stream_hops.h"
#include "wave.h"

#ifndef AUDIO_CORE
#define AUDIO_CORE 0  // core of the audio (tracker) task; WiFi, lwIP and the http server stay on core 0
#endif
#ifndef SILENCE_DBFS
#define SILENCE_DBFS -60  // silence gate: no beats below this level (dBFS, pre-gain)
#endif

constexpr int kEventQueueDepth = 16;  // PortalEvent queue (draw loop)
constexpr int kHopQueueDepth = 16;    // hops between the WebSocket handler and the audio task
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

// Allocates, in this order, the tracker (~80 kB contiguous), the HopConsumer, the hop queue (16 x Hop), the
// telemetry queue (64 x Record) and the snapshot mailbox. Call first in setup(). Stops at the first failure.
bool net_audio_reserve();
// Starts the audio task (core 0, priority 3, 8192 B stack). `events`: PortalEvent queue, depth
// kEventQueueDepth; `status`: music::ShowStatus queue, length 1. Publishes the safe status first.
bool net_audio_begin(QueueHandle_t events, QueueHandle_t status);

// httpd task (the StreamAssembler's sink): queues one hop, waiting up to 50 ms for room. false = dropped
// (counted in `overruns`; the assembler counts it as loss in the next hop).
bool net_audio_push_hop(portal::Hop& h);
// The live session generation: written by the httpd task at each WebSocket handshake, read by the audio
// task before each hop (hops of another generation never reach the tracker) and by the sender.
void net_audio_set_live_gen(uint32_t gen);
uint32_t net_audio_live_gen();

// Stats sender (httpd task): takes up to `max` telemetry records, oldest first. Returns the count.
int net_audio_drain(portal::Record* out, int max);
// The tracker state after the last processed hop (any task).
portal::Snapshot net_audio_snapshot();
// Fills the audio-side fields of `b` (hop_mean_ms, hop_max_ms, stack_free, overruns, queue_peak,
// ring_overflow, uptime_s) and resets the per-interval ones (hop time, queue peak). One caller only: the
// draw loop's once-per-second tick, which hands the result to portal_set_draw_stats.
void net_audio_board_stats(portal::BoardStats* b);
