// See ota.h. The handlers run in the http server's task (core 0, priority 2, one request at a time): while an
// image is received the phone's audio session stalls.
#include "ota.h"

#include <Arduino.h>
#include <esp_app_desc.h>
#include <esp_ota_ops.h>
#include <esp_timer.h>
#include <stdio.h>
#include <string.h>

#include <atomic>

#include "../common/credentials.h"

#ifndef OTA_PASSWORD
#error "music_layered needs #define OTA_PASSWORD \"...\" in Arduino/common/credentials.h (the key for /update)"
#endif

// Arduino-ESP32 keeps every new image at boot unless this returns true; ota_tick() keeps it instead.
extern "C" bool verifyRollbackLater() { return true; }

namespace {

uint8_t s_buf[1024];        // httpd task only
std::atomic<int> s_reg{0};  // 0: not queued, 1: queued, 2: registered, -1: failed (retry)
std::atomic<bool> s_kept{false};  // set by the loop task, read by the boot guard (esp_timer task)

const char* state_name() {
  esp_ota_img_states_t st;
  const esp_partition_t* run = esp_ota_get_running_partition();
  if (!run || esp_ota_get_state_partition(run, &st) != ESP_OK) return "undefined";  // USB-flashed: no state
  return st == ESP_OTA_IMG_PENDING_VERIFY ? "pending" : st == ESP_OTA_IMG_VALID ? "valid" : "undefined";
}

// Rejections close the connection (ESP_FAIL) instead of leaving httpd to drain the unread body.
esp_err_t reject(httpd_req_t* req, const char* status, const char* text) {
  Serial.printf("music_layered: OTA: %s", text);
  httpd_resp_set_status(req, status);
  httpd_resp_set_type(req, "text/plain");
  httpd_resp_sendstr(req, text);
  return ESP_FAIL;
}

esp_err_t on_update(httpd_req_t* req) {
  char key[sizeof OTA_PASSWORD + 1] = {};  // one byte more: a longer header is truncated and fails the compare
  if (httpd_req_get_hdr_value_str(req, "X-OTA-Key", key, sizeof key) != ESP_OK || strcmp(key, OTA_PASSWORD) != 0)
    return reject(req, "403 Forbidden", "wrong or missing X-OTA-Key\n");
  const esp_partition_t* part = esp_ota_get_next_update_partition(nullptr);
  if (!part) return reject(req, "500 Internal Server Error", "no OTA partition\n");
  const size_t total = req->content_len;
  if (total == 0 || total > part->size) return reject(req, "400 Bad Request", "body must be firmware.bin\n");
  Serial.printf("music_layered: OTA: receiving %u bytes into %s\n", (unsigned)total, part->label);
  // Erases the whole image's range now (~0.3-1.4 s), so the receive loop below only writes: a sector erase
  // pauses both cores' flash cache.
  esp_ota_handle_t h = 0;
  esp_err_t e = esp_ota_begin(part, total, &h);
  if (e != ESP_OK) {
    if (h) esp_ota_abort(h);  // begin can fail in its erase after allocating the handle
    char msg[80];
    snprintf(msg, sizeof msg, "esp_ota_begin: %s\n", esp_err_to_name(e));
    return reject(req, "500 Internal Server Error", msg);
  }
  size_t got = 0;
  int timeouts = 0;
  while (got < total) {
    const int n = httpd_req_recv(req, (char*)s_buf, std::min(sizeof s_buf, total - got));
    // The server's receive timeout is 1 s. Give up after 5 s without data: the server has one task, so a dead
    // upload must not hold it. On the bench about half the uploads stopped dead after a few KB (cause not
    // found: not the heap, the erase, the PC's send rate or the WiFi transmit power; the owner suspects the router);
    // the next try usually went through, so `just ota-music-layered` retries.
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
      char msg[80];
      snprintf(msg, sizeof msg, "esp_ota_write: %s\n", esp_err_to_name(e));
      return reject(req, "500 Internal Server Error", msg);
    }
    got += n;
    if ((got >> 18) != ((got - n) >> 18)) Serial.printf("music_layered: OTA: %u KB\n", (unsigned)(got >> 10));
  }
  e = esp_ota_end(h);  // checks the image (header, SHA-256); frees the handle either way
  if (e == ESP_OK) e = esp_ota_set_boot_partition(part);
  if (e != ESP_OK) {
    char msg[80];
    snprintf(msg, sizeof msg, "not a valid image: %s\n", esp_err_to_name(e));
    return reject(req, "400 Bad Request", msg);
  }
  Serial.println("music_layered: OTA: ok, restarting");
  httpd_resp_set_type(req, "text/plain");
  httpd_resp_sendstr(req, "ok, restarting\n");
  delay(500);  // let the reply leave
  esp_restart();
  return ESP_OK;
}

esp_err_t on_version(httpd_req_t* req) {
  char text[96];
  const uint8_t* sha = esp_app_get_description()->app_elf_sha256;
  int n = 0;
  for (int i = 0; i < 32; i++) n += snprintf(text + n, sizeof text - n, "%02x", sha[i]);
  snprintf(text + n, sizeof text - n, " %s\n", state_name());
  httpd_resp_set_type(req, "text/plain");
  return httpd_resp_sendstr(req, text);
}

// httpd task (httpd_queue_work): registering from another task can race the server matching a request.
void register_handlers(void* hd) {
  httpd_uri_t u = {};
  u.uri = "/update";
  u.method = HTTP_POST;
  u.handler = on_update;
  esp_err_t e = httpd_register_uri_handler((httpd_handle_t)hd, &u);
  if (e == ESP_OK || e == ESP_ERR_HTTPD_HANDLER_EXISTS) {
    httpd_uri_t v = {};
    v.uri = "/version";
    v.method = HTTP_GET;
    v.handler = on_version;
    e = httpd_register_uri_handler((httpd_handle_t)hd, &v);
    if (e == ESP_ERR_HTTPD_HANDLER_EXISTS) e = ESP_OK;
  }
  if (e != ESP_OK)
    Serial.printf("music_layered: OTA: registering /update and /version failed: %s\n", esp_err_to_name(e));
  s_reg = e == ESP_OK ? 2 : -1;
}

void guard_expired(void*) {
  if (s_kept) return;
  Serial.println("music_layered: OTA: new image not kept within 2 min of boot: rolling back");
  esp_ota_mark_app_invalid_rollback_and_reboot();
}

}  // namespace

void ota_boot_guard() {
  if (strcmp(state_name(), "pending") != 0) return;
  esp_timer_create_args_t a = {};
  a.callback = guard_expired;
  a.name = "ota_guard";
  esp_timer_handle_t t = nullptr;
  if (esp_timer_create(&a, &t) == ESP_OK) esp_timer_start_once(t, kOtaGuardUs);
}

void ota_tick(httpd_handle_t server, int64_t now_us, int64_t server_up_us) {
  if (!server) return;
  const int r = s_reg;
  if (r == 0 || r == -1) {
    s_reg = 1;
    if (httpd_queue_work(server, register_handlers, server) != ESP_OK) s_reg = -1;  // the next pass tries again
    return;
  }
  if (r != 2 || s_kept || now_us - server_up_us < kOtaKeepAfterUs) return;
  s_kept = true;
  if (strcmp(state_name(), "pending") == 0 && esp_ota_mark_app_valid_cancel_rollback() == ESP_OK)
    Serial.printf("music_layered: OTA: new image in %s kept (no rollback)\n", esp_ota_get_running_partition()->label);
}

void ota_reject_if_pending() {
  if (strcmp(state_name(), "pending") != 0) return;
  Serial.println("music_layered: OTA: new image failed its boot allocations: rolling back");
  delay(100);
  esp_ota_mark_app_invalid_rollback_and_reboot();
}
