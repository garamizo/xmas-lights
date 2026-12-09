// mic_capture.h -- the INMP441 on the ESP-IDF standard-mode I2S driver: the board's music::MicDriver (board only;
// the capture loop itself is music::MicCapture in mic_capture_core.h, host-tested). Shared by music_3d's audio
// task and music_layered's front task (through a one-line wrapper .cpp).
//
// Channel: Philips, 22 kHz (music::kRate), 32-bit slots, mono left (-DMIC_SLOT_RIGHT: right), 8 DMA buffers of
// one hop (80 ms of slack for WiFi bursts on core 0); SD has the pull-down the INMP441 datasheet asks for, so a
// pulled data wire reads zeros. Not Arduino's I2SClass, whose DMA depth is fixed at 6 x 240 frames. The receive
// ISR (IRAM) stamps every completion into the SampleClock (sequence lock; a completion arriving more than 1.5
// buffer periods late is a coalesced one and the buffers it hides count as missed) and counts queue overflows
// (the driver then drops its oldest buffer). read() blocks at most 50 ms.
//
// Core affinity: the SampleClock assumes the ISR runs on the reading task's core, and the IDF allocates the
// interrupt on the core that initializes the channel. So start() (called by MicCapture::step()) and every
// read must run in one task pinned to one core, the one that steps the MicCapture: music_3d's audio task on
// core 0 initializes the channel inside the task, never from setup(). MicCapture's state (capturing(),
// counters()) is not atomic: read it only from that task.
//
// Serial: `music: I2S init failed: <step>: <err>; retry in 5 s`, `music: I2S capture started (...)` and
// `music: I2S read: <err>` (once per distinct read error; a timeout is one).
#pragma once
#include <stdint.h>

#include "../common/mic_pins.h"  // MIC_SCK, MIC_WS, MIC_SD
#include "mic_capture_core.h"
// MIC_SLOT_RIGHT: defined = capture the right slot (L/R pin high, or a board whose left-slot mapping is off).
#ifndef MUSIC_FAKE_I2S_FAIL
#define MUSIC_FAKE_I2S_FAIL 0  // bring-up: the first N I2S inits fail (MicCapture's fake_failures)
#endif

music::MicDriver& mic_driver();          // the one IDF driver (file-static channel, ISR state and SampleClock)
const music::SampleClock& mic_clock();   // the driver's clock, for MicCapture
uint32_t mic_overruns();                 // ISR queue-overflow callbacks since boot
uint32_t mic_missed();                   // coalesced buffers counted by the SampleClock since boot
const char* mic_slot_name();             // "left" / "right"
