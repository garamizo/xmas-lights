// music_portal: a phone (or laptop) browser streams its microphone to the tree over WiFi. The board serves
// the page (GET /), the bulb positions (GET /data) and a WebSocket (/ws, int16 audio frames in, stats JSON out,
// portal_server.cpp); the audio task on core 0 (net_audio.cpp) runs madmom lite (madmom's online beat
// network and DBN ported to C++, model CC BY-NC-SA 4.0, non-commercial) on the stream; this loop on core 1
// draws music_3d's wave show, mixed with the calm show (warm white) when no one streams or it is quiet.
//
// The page needs a secure context for the microphone. Over plain http, Chrome needs the flag
// chrome://flags/#unsafely-treat-insecure-origin-as-secure with the board's address (location.origin) added,
// then a relaunch. WiFi credentials: ../common/credentials.h (WIFI_SSID, WIFI_PASS; the Sinric keys are unused).
#include <FastLED.h>
#include <Preferences.h>
#include <WiFi.h>
#include <esp_heap_caps.h>
#include <esp_ota_ops.h>
#include <esp_timer.h>
#include <esp_wifi.h>

#include <algorithm>

#include "../common/credentials.h"
#include "../patterns_3d/coordinates.h"  // NUM_LEDS, cartesian (no include guard: once per translation unit)
#include "net_audio.h"
#include "portal_server.h"
#include "wave.h"

#ifndef LED_PIN
#define LED_PIN 13  // LED strip control pin; override with -DLED_PIN=N
#endif
#ifndef LED_BRIGHTNESS
#define LED_BRIGHTNESS 255
#endif
#ifndef BOOT_BRIGHTNESS
#define BOOT_BRIGHTNESS 8  // until the web server is up (WiFi powering up under a bright tree browns out)
#endif
#ifndef WIFI_TX_POWER
#define WIFI_TX_POWER WIFI_POWER_8_5dBm  // wifi_power_t (default 19.5 dBm): lower peak current on the tree's supply
#endif
constexpr int64_t kRampUs = 3000000;  // then BOOT_BRIGHTNESS -> LED_BRIGHTNESS over 3 s
static int64_t ramp_start_us = -1;    // -1: the server is not up yet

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
static float rgb[NUM_LEDS][3];
static music::WaveShow show;
static music::ShowMix mix;
static QueueHandle_t events = nullptr, status = nullptr;
static music::ShowStatus st;
static int64_t last_beat_us = music::kNever;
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

static void network_tick(int64_t now) {
  if (!boot_ok || WiFi.status() != WL_CONNECTED) return;
  const IPAddress ip = WiFi.localIP();
  if ((uint32_t)ip != 0 && (uint32_t)ip != shown_ip) {
    shown_ip = (uint32_t)ip;
    Serial.printf("music_portal: open http://%s/ (Chrome flag: chrome://flags/#unsafely-treat-insecure-origin-as-secure)\n",
                  ip.toString().c_str());
    Serial.printf("music_portal: connected, WiFi transmit power %.1f dBm\n", tx_dbm());
    boot_stage(portal::BootStage::kWifiConnected, now);
  }
  if (!server_up && now >= next_server_try_us) {
    server_up = portal_begin();  // prints its own error
    next_server_try_us = now + kServerRetryUs;
    if (server_up && ramp_start_us < 0) {
      ramp_start_us = now;
      boot_stage(portal::BootStage::kServerUp, now);
      Serial.printf("music_portal: server up: brightness %d -> %d over %d s\n", BOOT_BRIGHTNESS, LED_BRIGHTNESS,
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
  Serial.printf("audio: gen %u pos %u, hop %.2f/%.2f ms (mean/max; front %.2f core 0, back %.2f core 1), overruns %u, queue peak %u, ring overflow %u, "
                "level %.1f dBFS, gain %.1f dB, gate %d calm %d stop %d, meter %d, disc %u (full %u), stack free %u B | "
                "draw: %.1f fps, p99 %.1f ms, max %.1f ms, age p95 %.1f ms (%d) | heap %u min %u largest %u\n",
                (unsigned)s.gen, (unsigned)s.processed, b.hop_mean_ms, b.hop_max_ms, front_ms, back_ms,
                (unsigned)b.overruns,
                (unsigned)b.queue_peak, (unsigned)b.ring_overflow, s.level_dbfs, s.gain_db, s.gate, s.calm,
                s.stopped, s.meter, (unsigned)s.discontinuities, (unsigned)s.full_resets, (unsigned)b.stack_free,
                fps, fp99, fmax, ap95, n_ages, (unsigned)ESP.getFreeHeap(), (unsigned)ESP.getMinFreeHeap(),
                (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));
  n_frames = n_ages = 0;
  stats_us = now;
  network_tick(now);
}

static inline uint8_t to8(float v) { return (uint8_t)(v * 255.f + 0.5f); }  // v is 0..1

#ifdef TRACKER_PROFILE
// Timing test (-DTRACKER_PROFILE): 10 s of synthetic music (noise kicks at 120 bpm over quiet noise)
// through a temporary tracker, both halves in sequence on one core, nothing else competing for the CPU.
// A timing build only: it stops after the report (its buffers leave too little heap for WiFi).
namespace music { extern int64_t g_prof_us[5]; }
static void tracker_bench() {
  printf("bench: CPU %u MHz, free heap %u, largest block %u\n", (unsigned)getCpuFrequencyMhz(),
         (unsigned)ESP.getFreeHeap(), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));
  music::TrackerConfig cfg;
  auto* trk = new (std::nothrow) music::BeatTracker(cfg);
  if (!trk) { printf("bench: tracker allocation failed\n"); return; }
  static float x[music::kHop];
  uint32_t rng = 1;
  const int kHops = 1000;
  int64_t total = 0, worst = 0;
  memset(music::g_prof_us, 0, sizeof music::g_prof_us);
  music::BeatEvent ev;
  int beats = 0;
  for (int h = 0; h < kHops; h++) {
    for (int i = 0; i < music::kHop; i++) {
      rng = rng * 1664525u + 1013904223u;
      const float n = ((int32_t)rng >> 8) * (1.0f / 8388608.0f);
      constexpr int kPeriod = music::kRate / 2, kEnv = music::kRate / 20;  // 0.5 s beat period, 50 ms kick
      const int s = (h * music::kHop + i) % kPeriod;
      x[i] = n * (s < kEnv ? 0.6f * (1.0f - (float)s / kEnv) + 0.02f : 0.02f);
    }
    const int64_t t0 = esp_timer_get_time();
    if (trk->push_hop(x, t0, &ev)) beats++;
    const int64_t dt = esp_timer_get_time() - t0;
    total += dt;
    if (dt > worst) worst = dt;
    if (h % 100 == 99) delay(1);  // let the idle task feed the watchdog
  }
  const char* names[5] = {"pre", "front end", "LSTM", "DBN", "vote+conf"};
  printf("bench: %d hops, push_hop mean %.2f ms, max %.2f ms, %d beats\n", kHops, total / 1000.0 / kHops,
         worst / 1000.0, beats);
  for (int i = 0; i < 5; i++) printf("bench:   %-10s %.2f ms/hop\n", names[i], music::g_prof_us[i] / 1000.0 / kHops);
  delete trk;
  // ESP-DSP FFT (board path) against the portable reference on the same noise frame.
  static float fx[fft::kN], m_dsp[fft::kM], m_ref[fft::kM];
  for (int i = 0; i < fft::kN; i++) {
    rng = rng * 1664525u + 1013904223u;
    fx[i] = ((int32_t)rng >> 8) * (1.0f / 8388608.0f);
  }
  fft::rfft_mag(fx, m_dsp);  // first call builds the tables
  int64_t t0 = esp_timer_get_time();
  for (int r = 0; r < 20; r++) fft::rfft_mag(fx, m_dsp);
  const int64_t t_dsp = esp_timer_get_time() - t0;
  fft::rfft_mag_portable(fx, m_ref);
  t0 = esp_timer_get_time();
  for (int r = 0; r < 20; r++) fft::rfft_mag_portable(fx, m_ref);
  const int64_t t_ref = esp_timer_get_time() - t0;
  float peak = 0, err = 0;
  for (int k = 0; k < fft::kM; k++) {
    peak = fmaxf(peak, m_ref[k]);
    err = fmaxf(err, fabsf(m_dsp[k] - m_ref[k]));
  }
  printf("bench: FFT esp-dsp %.3f ms, portable %.3f ms, max diff %.2e of peak %.2f (rel %.1e)\n",
         t_dsp / 20000.0, t_ref / 20000.0, err, peak, err / peak);
}
#endif

void setup() {
#ifdef TRACKER_PROFILE
  tracker_bench();
  printf("bench: done (timing build: no WiFi, no show)\n");
  for (;;) delay(1000);
#endif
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
  st = music::safe_status(esp_timer_get_time());  // warm white until a session streams (or forever on failure)

  FastLED.addLeds<WS2811, LED_PIN, RGB>(leds, NUM_LEDS).setCorrection(TypicalLEDStrip);
  FastLED.setBrightness(portal::boot_brightness(0, -1, BOOT_BRIGHTNESS, LED_BRIGHTNESS, kRampUs));
  Serial.setTxBufferSize(1024);  // before Serial.begin: prints must not stall the draw loop
  Serial.begin(115200);
  static_assert(ESP_RST_POWERON == 1 && ESP_RST_PANIC == 4 && ESP_RST_BROWNOUT == 9, "boot_log.cpp's reason names");
  const esp_reset_reason_t reason = esp_reset_reason();
  Serial.printf("music_portal: reset reason: %s\n", portal::reset_reason_name((uint8_t)reason));
  if (prefs.begin("portal", false)) {
    if (prefs.getBytesLength("boots") != sizeof g_boot_log ||
        prefs.getBytes("boots", &g_boot_log, sizeof g_boot_log) != sizeof g_boot_log)
      g_boot_log = {};  // none yet, or another layout: start over
    boot_rec = &portal::boot_log_start(g_boot_log, (uint8_t)reason);
    boot_log_save(esp_timer_get_time());
    static char text[16 * 96];
    portal::boot_log_format(g_boot_log, text, sizeof text);
    Serial.printf("music_portal: boot log (oldest first; also at /log):\n%s", text);
  } else {
    Serial.println("music_portal: NVS unavailable: no boot log");
  }

  const esp_partition_t* part = esp_ota_get_running_partition();
  Serial.printf("music_portal: free heap %u bytes, largest block %u bytes at boot; partition %s (%u KB)\n",
                free_before, largest_before, part ? part->label : "?", part ? (unsigned)(part->size / 1024) : 0u);
  const BootAlloc* allocs;
  const int n_allocs = boot_allocs(&allocs);
  for (int i = 0; i < n_allocs; i++)
    Serial.printf("music_portal: boot allocation %s, %u bytes: %s\n", allocs[i].what, (unsigned)allocs[i].bytes,
                  allocs[i].ok ? "ok" : "FAILED");
  Serial.printf("music_portal: %d bulbs, LED pin %d, brightness %d (%d until the server is up), silence %d dBFS; "
                "free heap %u bytes\n", NUM_LEDS, LED_PIN, LED_BRIGHTNESS, BOOT_BRIGHTNESS, (int)(SILENCE_DBFS),
                (unsigned)ESP.getFreeHeap());
  if (!ok) {
    const char* what = n_allocs > 0 && !allocs[n_allocs - 1].ok ? allocs[n_allocs - 1].what : "?";
    Serial.printf("music_portal: BOOT ALLOCATION FAILED (%s); largest free block %u bytes; no WiFi, no server, "
                  "warm white only\n", what, (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));
    ramp_start_us = esp_timer_get_time();  // no WiFi will start: nothing to protect
  } else {
    boot_stage(portal::BootStage::kWifiStarting, esp_timer_get_time());
    WiFi.mode(WIFI_STA);  // starts the radio, so the transmit power below holds from the first association
    // IDF call, not WiFi.setTxPower: that one waits for the asynchronous STA_START event and refuses here
    const esp_err_t e = esp_wifi_set_max_tx_power(WIFI_TX_POWER);  // units of 0.25 dBm, as wifi_power_t
    if (e != ESP_OK) Serial.printf("music_portal: setting the WiFi transmit power failed (%s)\n", esp_err_to_name(e));
    Serial.printf("music_portal: WiFi transmit power %.1f dBm\n", tx_dbm());
    WiFi.setSleep(false);  // modem sleep adds 100+ ms receive stalls
    WiFi.setAutoReconnect(true);
    WiFi.begin(WIFI_SSID, WIFI_PASS);  // no wait: the URL is printed when an address arrives
  }
  prev_shown_us = stats_us = esp_timer_get_time();
}

void loop() {
  int64_t fresh[kEventQueueDepth];  // arrival times of the events drawn first in this frame
  int n_fresh = 0;
  PortalEvent pe;
  while (events && xQueueReceive(events, &pe, 0) == pdTRUE) {
    show.on_beat(pe.ev.t_us, pe.ev.downbeat, pe.ev.period_s, pe.ev.strength);
    last_beat_us = pe.ev.t_us;
    if (n_fresh < kEventQueueDepth) fresh[n_fresh++] = pe.arrival_us;
  }
  if (status) xQueuePeek(status, &st, 0);  // keeps the last status if empty

  const int64_t now = esp_timer_get_time();
  mix.update(now, st, last_beat_us);
  show.render(now, cartesian, NUM_LEDS, mix, rgb);
  for (int i = 0; i < NUM_LEDS; i++) leds[i] = CRGB(to8(rgb[i][0]), to8(rgb[i][1]), to8(rgb[i][2]));
  FastLED.setBrightness(portal::boot_brightness(now, ramp_start_us, BOOT_BRIGHTNESS, LED_BRIGHTNESS, kRampUs));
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
