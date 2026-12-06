#pragma once
// Firmware update over WiFi, on the portal's http server (the PC connects to the board: no firewall rule needed
// on the PC). `just ota-music-layered <ip>` builds and uploads.
//   POST /update   body: firmware.bin, header X-OTA-Key: OTA_PASSWORD (credentials.h, required to build).
//                  The image goes to the other OTA slot; the board restarts into it.
//   GET  /version  "<app ELF SHA-256> <valid|pending|undefined>\n": the recipe checks that the board runs the
//                  build it sent and that the build was kept.
// A new image is kept (rollback cancelled) once /update is registered and the server has been up for
// kOtaKeepAfterUs: an image that crashes, hangs in its boot allocations or loses power before then goes back to
// the previous image on the next boot. Flashing (over the air) a build without this file locks OTA out: such an
// image is kept at boot by Arduino and has no /update; recovery is a USB flash.
#include <esp_http_server.h>
#include <stdint.h>

constexpr int64_t kOtaKeepAfterUs = 30000000;

httpd_handle_t portal_http_handle();  // the portal's server (portal_server.cpp), nullptr until portal_begin()
// Loop task, periodically (music_layered: once per second) while the server is up: registers the handlers (in
// the server's own task, through httpd_queue_work; retried until it works), then keeps this image once they are
// registered and the server has been up long enough.
void ota_tick(httpd_handle_t server, int64_t now_us, int64_t server_up_us);
// Boot allocations failed: a new, unverified image rolls back now (restart); otherwise nothing.
void ota_reject_if_pending();
