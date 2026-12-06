// See ota.h. The handler runs in the http server's task (core 0, priority 2): while an image is received the
// phone's audio session stalls, and each flash sector erase pauses both cores for a few ms (the show stutters).
#include "ota.h"

#include <Arduino.h>
#include <esp_ota_ops.h>
#include <string.h>

#include <atomic>

#include "../common/credentials.h"

// Arduino-ESP32 marks every new image valid at boot unless this returns true; ota_mark_good() does it instead.
extern "C" bool verifyRollbackLater() { return true; }

namespace {

std::atomic<bool> s_busy{false};
uint8_t s_buf[1024];  // httpd task only (one upload at a time: s_busy)

esp_err_t reply(httpd_req_t* req, const char* status, const char* text) {
  Serial.printf("music_layered: OTA: %s\n", text);
  httpd_resp_set_status(req, status);
  httpd_resp_set_type(req, "text/plain");
  return httpd_resp_sendstr(req, text);
}

esp_err_t receive(httpd_req_t* req) {
#ifdef OTA_PASSWORD
  char key[64] = {};
  if (httpd_req_get_hdr_value_str(req, "X-OTA-Key", key, sizeof key) != ESP_OK || strcmp(key, OTA_PASSWORD) != 0)
    return reply(req, "403 Forbidden", "wrong or missing X-OTA-Key\n");
#endif
  const esp_partition_t* part = esp_ota_get_next_update_partition(nullptr);
  if (!part) return reply(req, "500 Internal Server Error", "no OTA partition\n");
  const size_t total = req->content_len;
  if (total == 0 || total > part->size) return reply(req, "400 Bad Request", "body must be firmware.bin\n");
  Serial.printf("music_layered: OTA: receiving %u bytes into %s\n", (unsigned)total, part->label);
  esp_ota_handle_t h = 0;
  // Erases the whole image's range now (~0.3-1.4 s), so the receive loop below only writes: a sector erase
  // pauses both cores' flash cache.
  esp_err_t e = esp_ota_begin(part, total, &h);
  if (e != ESP_OK) return reply(req, "500 Internal Server Error", esp_err_to_name(e));
  size_t got = 0;
  int timeouts = 0;
  while (got < total) {
    const int n = httpd_req_recv(req, (char*)s_buf, std::min(sizeof s_buf, total - got));
    // The server's receive timeout is 1 s. Give up after 5 s without data: the server has one task, so a dead
    // upload must not hold it. On the bench about half the uploads stopped dead after 64 KB (cause not found:
    // not the heap, the erase, the PC's send rate or the WiFi transmit power); the next try usually went through,
    // so `just ota-music-layered` retries.
    if (n == HTTPD_SOCK_ERR_TIMEOUT && ++timeouts < 5) continue;
    if (n <= 0) {
      esp_ota_abort(h);
      Serial.printf("music_layered: OTA: stopped after %u of %u bytes (%s)\n", (unsigned)got, (unsigned)total,
                    n == HTTPD_SOCK_ERR_TIMEOUT ? "no data for 5 s" : "connection closed");
      return ESP_FAIL;  // httpd closes the socket
    }
    timeouts = 0;
    e = esp_ota_write(h, s_buf, n);
    if (e != ESP_OK) {
      esp_ota_abort(h);
      return reply(req, "500 Internal Server Error", esp_err_to_name(e));
    }
    got += n;
    if ((got >> 18) != ((got - n) >> 18)) Serial.printf("music_layered: OTA: %u KB\n", (unsigned)(got >> 10));
  }
  e = esp_ota_end(h);  // checks the image (header, SHA-256)
  if (e == ESP_OK) e = esp_ota_set_boot_partition(part);
  if (e != ESP_OK) return reply(req, "400 Bad Request", esp_err_to_name(e));
  reply(req, "200 OK", "ok, restarting\n");
  delay(500);  // let the reply leave
  esp_restart();
  return ESP_OK;
}

esp_err_t on_update(httpd_req_t* req) {
  bool idle = false;
  if (!s_busy.compare_exchange_strong(idle, true)) return reply(req, "409 Conflict", "an update is running\n");
  const esp_err_t r = receive(req);
  s_busy = false;
  return r;
}

}  // namespace

bool ota_begin(httpd_handle_t server) {
  if (!server) return false;
  httpd_uri_t u = {};
  u.uri = "/update";
  u.method = HTTP_POST;
  u.handler = on_update;
  const esp_err_t e = httpd_register_uri_handler(server, &u);
  if (e != ESP_OK) Serial.printf("music_layered: OTA: register /update failed: %s\n", esp_err_to_name(e));
  return e == ESP_OK;
}

void ota_mark_good() {
  esp_ota_img_states_t state;
  const esp_partition_t* run = esp_ota_get_running_partition();
  if (run && esp_ota_get_state_partition(run, &state) == ESP_OK && state == ESP_OTA_IMG_PENDING_VERIFY) {
    esp_ota_mark_app_valid_cancel_rollback();
    Serial.printf("music_layered: OTA: new image in %s kept (no rollback)\n", run->label);
  }
}
