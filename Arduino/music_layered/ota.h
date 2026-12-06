#pragma once
// Firmware update over WiFi: POST the new firmware.bin to http://<board>/update (`just ota-music-layered <ip>`).
// Served by the portal's http server (the PC connects to the board, so no firewall rule is needed on the PC).
// The image goes to the other OTA slot; the board restarts into it. A new image is kept only if it brings the
// http server up (ota_mark_good): if it crashes or loses power before that, the bootloader returns to the
// previous image on the next boot.
#include <esp_http_server.h>

httpd_handle_t portal_http_handle();  // the portal's server (portal_server.cpp), nullptr until portal_begin()
bool ota_begin(httpd_handle_t server);  // registers /update; call once the server is up
void ota_mark_good();                   // this image works: cancel the rollback (no-op for a USB-flashed image)
