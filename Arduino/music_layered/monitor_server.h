// monitor_server.h -- music_layered's esp_http_server (board only; replaces music_portal's portal_server in this
// firmware): GET / (the gzipped monitor page, in 1 KB chunks), GET /data (bulb positions), GET /log (the boot
// log) and the /ws WebSocket for up to two viewers, which get the monitor JSON (layered::monitor_json) every
// 100 ms. The handlers and the sender run in the httpd task (core 0, priority 2).
#pragma once
#include "boot_log.h"
#include "monitor_json.h"
#include "portal_core.h"

// The boot log (defined and saved by the sketch); GET /log prints it.
extern portal::BootLog g_boot_log;

// Allocates the send buffer (3072 B, one JSON). Call in setup() after mic_audio_reserve(), before WiFi.
bool monitor_reserve();
// Starts httpd and the 100 ms sender timer. Returns false on failure (printed); the caller retries every 5 s.
bool monitor_begin();
// The draw loop's once-per-second tick: the audio-side stats from mic_audio_board_stats() plus the draw stats,
// and the show's state. The sender reports this copy (so the page's per-interval numbers change once a second).
void monitor_set_info(const portal::BoardStats& b, float fps, float p99_ms, float max_ms, float age_p95_ms,
                      const layered::ShowInfo& li);
