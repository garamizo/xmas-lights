// music_layered: patterns_layered's playlist (warm glow + rotating 3D patterns) with Alexa, and music_portal's
// phone streaming. The board serves the page (GET /), the bulb positions (GET /data), the boot log (GET /log)
// and a WebSocket (/ws, int16 audio frames in, stats JSON out); the audio tasks run madmom lite (madmom's
// online beat network and DBN ported to C++, model CC BY-NC-SA 4.0, non-commercial) on the stream. All of that
// is music_portal's code, compiled here unchanged through the one-line wrapper .cpp files. Alexa (Sinric Pro,
// ../common/alexa.h, state-only: this loop alone sets the brightness) runs on a plain WebSocket
// (SINRICPRO_NOSSL, platformio.ini): a TLS handshake needs more heap than this firmware has.
//
// Skeleton: the playlist always runs; beat events are drained and discarded (see MUSIC FRAME in loop()).
//
// The page needs a secure context for the microphone. Over plain http, Chrome needs the flag
// chrome://flags/#unsafely-treat-insecure-origin-as-secure with the board's address (location.origin) added,
// then a relaunch. Credentials: ../common/credentials.h (WiFi and the Sinric Pro keys).
#include <FastLED.h>
#include <Preferences.h>
#include <WiFi.h>
#include <esp_heap_caps.h>
#include <esp_ota_ops.h>
#include <esp_random.h>
#include <esp_timer.h>
#include <esp_wifi.h>

#include <algorithm>

#include "../common/credentials.h"
// coordinates.h (NUM_LEDS, cartesian) comes in through geometry.h; it has no include guard, so include it once only.
#include "geometry.h"
#include "show.h"
#include "patterns.h"
#ifndef NO_ALEXA
#include "../common/alexa.h"
#endif
#include "net_audio.h"
#include "portal_server.h"

#ifndef LED_PIN
#define LED_PIN 13  // LED strip control pin; override with -DLED_PIN=N
#endif
#ifndef LED_BRIGHTNESS
#define LED_BRIGHTNESS 64  // Alexa's 100 % (the tree's supply browns out at 255)
#endif
#ifndef BOOT_BRIGHTNESS
#define BOOT_BRIGHTNESS 8  // until the web server is up (WiFi powering up under a bright tree browns out)
#endif
#ifndef WIFI_TX_POWER
#define WIFI_TX_POWER WIFI_POWER_8_5dBm  // wifi_power_t (default 19.5 dBm): lower peak current on the tree's supply
#endif
#ifndef SINRIC_STACK
#define SINRIC_STACK 8192  // Sinric Pro task stack, bytes (no TLS); the stats line prints its high-water mark
#endif
// Front of the tree (the direction it is viewed from), in degrees counter-clockwise seen from above, from
// the side where bulb 0 is: the calibration puts bulb 0 on +x, so 0 = bulb 0 faces the viewer. Flat
// patterns (windmill, splash, rays) use the vertical plane facing it. Change it here or pass -DFRONT_DEG=N.
#ifndef FRONT_DEG
#define FRONT_DEG 0
#endif
// Diagnostic flags: -DNO_ALEXA (no Sinric Pro: tells a heap or supply problem from an Alexa one),
// -DFAKE_SINRIC_FAIL (the Sinric start is skipped and reported as failed), -DPOWER_LIMIT_MA=N (FastLED's 5 V
// power cap; its model is for WS2812, so a board-test lever, not a guarantee).

constexpr int64_t kRampUs = 3000000;  // then BOOT_BRIGHTNESS -> LED_BRIGHTNESS over 3 s
static int64_t ramp_start_us = -1;    // -1: the server is not up yet
static bool alexa_up = false;         // the Sinric task runs: Alexa's level caps the brightness

// Boot log in NVS (survives power loss): reason, furthest stage and uptime of the last 16 boots. Saved at each
// stage and once a minute for the first 10 min, but never once a session has streamed: a flash write stalls
// both cores' flash cache, and the tracker reads its tables from flash every hop.
portal::BootLog g_boot_log = {};
static portal::BootRecord* boot_rec = nullptr;
static Preferences prefs;
static bool streamed = false, full_bright = false;
static int64_t next_log_save_us = 60000000;

static void boot_log_save(int64_t now) {
  if (!boot_rec) return;
  boot_rec->up_s = (uint16_t)std::min<int64_t>(now / 1000000, 65535);
  prefs.putBytes("boots", &g_boot_log, sizeof g_boot_log);
}

static void boot_stage(portal::BootStage s, int64_t now) {
  if (!boot_rec || (uint8_t)s <= boot_rec->stage) return;
  boot_rec->stage = (uint8_t)s;
  boot_log_save(now);
}

constexpr int64_t kServerRetryUs = 5000000;

// Draw loop state (loop task, core 1).
CRGB leds[NUM_LEDS];
static Show show(PATTERNS, NUM_PATTERNS);
static QueueHandle_t events = nullptr, status = nullptr;
static music::ShowStatus st;
static bool boot_ok = false;     // every boot allocation succeeded: WiFi and the server may start
static bool server_up = false;
static int64_t next_server_try_us = 0;
static uint32_t shown_ip = 0;

// Draw stats for the once-per-second line: frame intervals and event age (LEDs shown - frame arrival).
static constexpr int kMaxSamples = 256;
static float frame_ms[kMaxSamples], age_ms[kMaxSamples];
static int n_frames = 0, n_ages = 0;
static int64_t prev_shown_us = 0, stats_us = 0;

static float percentile(float* v, int n, float p) {  // nearest rank; sorts v
  if (n == 0) return 0;
  std::sort(v, v + n);
  int k = (int)ceilf(p * n) - 1;
  return v[k < 0 ? 0 : k];
}

static float tx_dbm() {
  int8_t q = 0;
  return esp_wifi_get_max_tx_power(&q) == ESP_OK ? q / 4.0f : -1.0f;
}

// Alexa's power and level as 0..LED_BRIGHTNESS; LED_BRIGHTNESS without Alexa (NO_ALEXA, or its task failed).
static uint8_t alexa_level() {
#ifndef NO_ALEXA
  if (alexa_up) return alexa_brightness();
#endif
  return LED_BRIGHTNESS;
}

static void network_tick(int64_t now) {
  if (!boot_ok || WiFi.status() != WL_CONNECTED) return;
  const IPAddress ip = WiFi.localIP();
  if ((uint32_t)ip != 0 && (uint32_t)ip != shown_ip) {
    shown_ip = (uint32_t)ip;
    Serial.printf("music_layered: open http://%s/ (Chrome flag: chrome://flags/#unsafely-treat-insecure-origin-as-secure)\n",
                  ip.toString().c_str());
    Serial.printf("music_layered: connected, WiFi transmit power %.1f dBm\n", tx_dbm());
    boot_stage(portal::BootStage::kWifiConnected, now);
  }
  if (!server_up && now >= next_server_try_us) {
    server_up = portal_begin();  // prints its own error
    next_server_try_us = now + kServerRetryUs;
    if (server_up && ramp_start_us < 0) {
      ramp_start_us = now;
      boot_stage(portal::BootStage::kServerUp, now);
      Serial.printf("music_layered: server up: brightness %d -> %d over %d s\n", BOOT_BRIGHTNESS, LED_BRIGHTNESS,
                    (int)(kRampUs / 1000000));
    }
  }
}

static void boot_log_tick(int64_t now) {  // once per second (draw loop)
  if (!streamed && net_audio_live_gen() != 0) {
    streamed = true;
    boot_stage(portal::BootStage::kStreaming, now);
  }
  if (!streamed && now >= next_log_save_us && now < 600000000) {
    boot_log_save(now);
    next_log_save_us += 60000000;
  }
}

static void stats_tick(int64_t now) {
  portal::BoardStats b = {};
  float front_ms = 0, back_ms = 0;
  net_audio_board_stats(&b, &front_ms, &back_ms);
  float fmax = 0;
  for (int i = 0; i < n_frames; i++) fmax = std::max(fmax, frame_ms[i]);
  const float fps = n_frames * 1e6f / (float)(now - stats_us);
  const float fp99 = percentile(frame_ms, n_frames, 0.99f);
  const float ap95 = percentile(age_ms, n_ages, 0.95f);
  portal_set_draw_stats(b, fps, fp99, fmax, ap95);
  const portal::Snapshot s = net_audio_snapshot();
  // Sinric Pro: connected, and its task's stack high-water mark (bytes). Never pass a null handle: FreeRTOS
  // would report the calling task's stack.
  int sinric_link = 0;
  char sinric_free[12] = "n/a";
#ifndef NO_ALEXA
  sinric_link = alexa_connected() ? 1 : 0;
  if (TaskHandle_t t = alexa_task()) snprintf(sinric_free, sizeof sinric_free, "%u", (unsigned)uxTaskGetStackHighWaterMark(t));
#endif
  Serial.printf("audio: gen %u pos %u, hop %.2f/%.2f ms (mean/max; front %.2f core 0, back %.2f core 1), overruns %u, queue peak %u, ring overflow %u, "
                "level %.1f dBFS, gain %.1f dB, gate %d calm %d stop %d, meter %d, disc %u (full %u), stack free %u B | "
                "draw: %.1f fps, p99 %.1f ms, max %.1f ms, age p95 %.1f ms (%d) | sinric %d stack_free %s | "
                "heap %u min %u largest %u\n",
                (unsigned)s.gen, (unsigned)s.processed, b.hop_mean_ms, b.hop_max_ms, front_ms, back_ms,
                (unsigned)b.overruns,
                (unsigned)b.queue_peak, (unsigned)b.ring_overflow, s.level_dbfs, s.gain_db, s.gate, s.calm,
                s.stopped, s.meter, (unsigned)s.discontinuities, (unsigned)s.full_resets, (unsigned)b.stack_free,
                fps, fp99, fmax, ap95, n_ages, sinric_link, sinric_free, (unsigned)ESP.getFreeHeap(),
                (unsigned)ESP.getMinFreeHeap(), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));
  n_frames = n_ages = 0;
  stats_us = now;
  network_tick(now);
}

void setup() {
  // Boot allocations first, in this order, before anything (Serial, WiFi) can fragment the heap: the tracker's
  // back and front halves, the consumers, hop, frame and telemetry queues, receive and send buffers, the two
  // audio tasks.
  const unsigned free_before = ESP.getFreeHeap();
  const unsigned largest_before = heap_caps_get_largest_free_block(MALLOC_CAP_8BIT);
  bool ok = net_audio_reserve() && portal_reserve();
  if (ok) {
    events = xQueueCreate(kEventQueueDepth, sizeof(PortalEvent));
    boot_alloc_record("event queue", kEventQueueDepth * sizeof(PortalEvent), events != nullptr);
    if (events) {
      status = xQueueCreate(1, sizeof(music::ShowStatus));
      boot_alloc_record("status mailbox", sizeof(music::ShowStatus), status != nullptr);
    }
    ok = events && status && net_audio_begin(events, status);
  }
  boot_ok = ok;
  st = music::safe_status(esp_timer_get_time());

  FastLED.addLeds<WS2811, LED_PIN, RGB>(leds, NUM_LEDS).setCorrection(TypicalLEDStrip);
#ifdef POWER_LIMIT_MA
  FastLED.setMaxPowerInVoltsAndMilliamps(5, POWER_LIMIT_MA);
#endif
  FastLED.setBrightness(portal::boot_brightness(0, -1, BOOT_BRIGHTNESS, LED_BRIGHTNESS, kRampUs));
  random16_add_entropy(esp_random());
  geometry_init(FRONT_DEG);
  Serial.setTxBufferSize(1024);  // before Serial.begin: prints must not stall the draw loop
  Serial.begin(115200);
  static_assert(ESP_RST_POWERON == 1 && ESP_RST_PANIC == 4 && ESP_RST_BROWNOUT == 9, "boot_log.cpp's reason names");
  const esp_reset_reason_t reason = esp_reset_reason();
  Serial.printf("music_layered: reset reason: %s\n", portal::reset_reason_name((uint8_t)reason));
  if (prefs.begin("mlayered", false)) {  // not music_portal's "portal": a board switching firmwares keeps two logs
    if (prefs.getBytesLength("boots") != sizeof g_boot_log ||
        prefs.getBytes("boots", &g_boot_log, sizeof g_boot_log) != sizeof g_boot_log)
      g_boot_log = {};  // none yet, or another layout: start over
    boot_rec = &portal::boot_log_start(g_boot_log, (uint8_t)reason);
    boot_log_save(esp_timer_get_time());
    static char text[16 * 96];
    portal::boot_log_format(g_boot_log, text, sizeof text);
    Serial.printf("music_layered: boot log (oldest first; also at /log):\n%s", text);
  } else {
    Serial.println("music_layered: NVS unavailable: no boot log");
  }

  const esp_partition_t* part = esp_ota_get_running_partition();
  Serial.printf("music_layered: free heap %u bytes, largest block %u bytes at boot; partition %s (%u KB)\n",
                free_before, largest_before, part ? part->label : "?", part ? (unsigned)(part->size / 1024) : 0u);
  const BootAlloc* allocs;
  const int n_allocs = boot_allocs(&allocs);
  for (int i = 0; i < n_allocs; i++)
    Serial.printf("music_layered: boot allocation %s, %u bytes: %s\n", allocs[i].what, (unsigned)allocs[i].bytes,
                  allocs[i].ok ? "ok" : "FAILED");
  Serial.printf("music_layered: %d bulbs, LED pin %d, brightness %d (%d until the server is up), silence %d dBFS, "
                "front %d deg; free heap %u bytes\n", NUM_LEDS, LED_PIN, LED_BRIGHTNESS, BOOT_BRIGHTNESS,
                (int)(SILENCE_DBFS), (int)(FRONT_DEG), (unsigned)ESP.getFreeHeap());
  if (!ok) {
    const char* what = n_allocs > 0 && !allocs[n_allocs - 1].ok ? allocs[n_allocs - 1].what : "?";
    Serial.printf("music_layered: BOOT ALLOCATION FAILED (%s); largest free block %u bytes; no WiFi, no server, "
                  "no Alexa, playlist only\n", what, (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));
    ramp_start_us = esp_timer_get_time();  // no WiFi will start: nothing to protect
  } else {
    boot_stage(portal::BootStage::kWifiStarting, esp_timer_get_time());
    WiFi.mode(WIFI_STA);  // starts the radio, so the transmit power below holds from the first association
    // IDF call, not WiFi.setTxPower: that one waits for the asynchronous STA_START event and refuses here
    const esp_err_t e = esp_wifi_set_max_tx_power(WIFI_TX_POWER);  // units of 0.25 dBm, as wifi_power_t
    if (e != ESP_OK) Serial.printf("music_layered: setting the WiFi transmit power failed (%s)\n", esp_err_to_name(e));
    Serial.printf("music_layered: WiFi transmit power %.1f dBm\n", tx_dbm());
    WiFi.setSleep(false);  // modem sleep adds 100+ ms receive stalls
    WiFi.setAutoReconnect(true);
    WiFi.begin(WIFI_SSID, WIFI_PASS);  // no wait: the URL is printed when an address arrives
#ifndef NO_ALEXA
    // State-only: the callbacks store power and level; this loop sets the brightness, never above the ramp.
#ifdef FAKE_SINRIC_FAIL
    alexa_up = false;  // bring-up test of the failure path: the start is skipped
#else
    alexa_up = alexa_begin_sinric(LED_BRIGHTNESS, SINRIC_STACK, true);
#endif
    if (alexa_up)
      Serial.printf("music_layered: Alexa (Sinric Pro, no TLS) task started, stack %u bytes\n", (unsigned)SINRIC_STACK);
    else
      Serial.println("music_layered: Alexa task failed; Alexa off this boot");
#else
    Serial.println("music_layered: built with NO_ALEXA: no Sinric Pro");
#endif
  }
  prev_shown_us = stats_us = esp_timer_get_time();
}

void loop() {
  // MUSIC FRAME (Task 8): bursts and song changes go here. For now the beat events are drained and discarded
  // (their arrival times still feed the event-age stats) and the playlist runs on its own.
  int64_t fresh[kEventQueueDepth];  // arrival times of the events drawn first in this frame
  int n_fresh = 0;
  PortalEvent pe;
  while (events && xQueueReceive(events, &pe, 0) == pdTRUE)
    if (n_fresh < kEventQueueDepth) fresh[n_fresh++] = pe.arrival_us;
  if (status) xQueuePeek(status, &st, 0);  // keeps the last status if empty

  const int64_t now = esp_timer_get_time();
  compose(show, millis(), leds);
  // end of MUSIC FRAME
  FastLED.setBrightness(
      std::min(portal::boot_brightness(now, ramp_start_us, BOOT_BRIGHTNESS, LED_BRIGHTNESS, kRampUs), alexa_level()));
  FastLED.show();
  if (!full_bright && ramp_start_us >= 0 && now - ramp_start_us >= kRampUs) {
    full_bright = true;
    boot_stage(portal::BootStage::kFullBrightness, now);
  }

  const int64_t shown = esp_timer_get_time();
  if (n_frames < kMaxSamples) frame_ms[n_frames++] = (float)(shown - prev_shown_us) * 1e-3f;
  prev_shown_us = shown;
  for (int i = 0; i < n_fresh && n_ages < kMaxSamples; i++) age_ms[n_ages++] = (float)(shown - fresh[i]) * 1e-3f;
  if (shown - stats_us >= 1000000) {
    boot_log_tick(shown);
    stats_tick(shown);
  }
  yield();
}
