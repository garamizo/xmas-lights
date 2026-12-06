// portal_server.h -- the esp_http_server side of music_portal: GET / (the gzipped page), GET /data (bulb
// positions), the /ws WebSocket (audio in, one session at a time, newest wins) and the stats sender
// (every 100 ms, JSON text frames). The handlers and the sender run in the httpd task (core 0, priority 2).
#pragma once
#include "boot_log.h"
#include "portal_core.h"

// The boot log (defined and saved by the sketch); GET /log prints it.
extern portal::BootLog g_boot_log;

// Allocates the receive buffer (2052 B, one frame) and the send buffer (3072 B, one JSON). Call in setup()
// after net_audio_reserve(), before the audio task and WiFi.
bool portal_reserve();
// Starts httpd and the 100 ms sender timer. Returns false on failure (printed); the caller retries every 5 s.
bool portal_begin();
// The draw loop's once-per-second tick: the audio-side stats from net_audio_board_stats() plus the draw
// stats. The sender reports this copy (so the page's per-interval numbers change once per second).
void portal_set_draw_stats(const portal::BoardStats& audio, float fps, float p99_ms, float max_ms,
                           float age_p95_ms);
