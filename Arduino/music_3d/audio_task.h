// audio_task.h -- I2S microphone capture and the beat tracker on core 0 (board only).
// INMP441 on the ESP-IDF standard-mode I2S driver (44.1 kHz, 32-bit slots, left channel, 8 x 441-frame DMA;
// -DMIC_SLOT_RIGHT reads the right slot instead, if the left-slot mapping is wrong on the board).
// Every 441-sample hop goes through music::BeatTracker; beat events go to `events` (depth 16, the oldest is
// dropped when full) and every hop overwrites the one-slot `status` mailbox with a music::ShowStatus.
#pragma once
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <stdint.h>

#include "beat_tracker.h"
#include "wave.h"

#ifndef MIC_SCK
#define MIC_SCK 26  // INMP441 SCK (bit clock)
#endif
#ifndef MIC_WS
#define MIC_WS 25  // INMP441 WS (word select)
#endif
#ifndef MIC_SD
#define MIC_SD 33  // INMP441 SD (data out)
#endif
#ifndef SILENCE_DBFS
#define SILENCE_DBFS -60  // silence gate: no beats below this level (dBFS, pre-gain)
#endif
// MIC_GAIN_DB: unset = AGC (target -20 dBFS, -20..+40 dB); set = that fixed gain in dB.
// MIC_SLOT_RIGHT: defined = capture the right slot (L/R pin high, or a board whose left-slot mapping is off).
#ifndef MUSIC_FAKE_I2S_FAIL
#define MUSIC_FAKE_I2S_FAIL 0  // bring-up: the first N I2S inits fail
#endif

constexpr int kEventQueueDepth = 16;

// Counters since the previous audio_stats() call (hop time, beats) or since boot (the rest).
struct AudioStats {
  uint32_t hops;              // hops processed since the previous call
  float hop_mean_us, hop_max_us;  // BeatTracker::push_hop time per hop
  uint32_t beats, downbeats;  // events emitted since the previous call
  uint32_t overruns;          // I2S queue overflows (DMA buffers dropped) since boot
  uint32_t missed;            // DMA buffers lost to coalesced completions (a late RX interrupt) since boot
  uint32_t yields;            // overload sleeps (one tick, so core 0's IDLE task runs) since boot
  uint32_t stack_free;        // audio task stack high-water mark: bytes never used (0 before the task)
  uint32_t discontinuities, full_resets;  // tracker discontinuities since boot (BeatTracker::stats)
  uint32_t init_failures;     // failed I2S inits since boot
  uint32_t stops;             // stop-gate stops since boot
  bool capturing;             // a hop completed within the last 500 ms
  float level_dbfs, gain_db;  // the last hop's level meter and AGC gain
  float tempo_bpm;            // 60 / the last event's period_s (0 before the first)
  bool gate_open, calm, stopped;
};

// Allocates the beat tracker (~80 kB contiguous heap); call it first in setup(), before WiFi fragments the
// heap. audio_begin() calls it if needed. Returns false when the heap has no such block.
bool audio_reserve();
// Creates the audio task (core 0, priority 3). `events`: queue of music::BeatEvent (depth kEventQueueDepth);
// `status`: queue of music::ShowStatus, length 1. Publishes the safe status before returning. Returns false
// if the tracker or the task could not be allocated (I2S failures are retried inside the task every 5 s).
bool audio_begin(QueueHandle_t events, QueueHandle_t status);
// A snapshot of the counters; resets the per-call ones (hop time, hops, beats).
AudioStats audio_stats();
// "AGC" or "fixed <n> dB", for the boot report.
const char* audio_gain_mode();
