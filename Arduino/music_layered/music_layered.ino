// music_layered: the layered playlist (warm glow + rotating 3D patterns) with Alexa, reacting to the tree's
// INMP441 microphone (I2S, pins from ../common/mic_pins.h; capture in mic_capture.cpp). The audio tasks
// (mic_audio.h) run madmom lite (madmom's online beat network and DBN ported to C++, model CC BY-NC-SA 4.0,
// non-commercial) in two halves, through the consumers in audio_core.cpp. The board serves a monitor
// (monitor_server.h):
// the page (GET /), the bulb positions (GET /data), the boot log (GET /log) and a WebSocket (/ws, the monitor
// JSON every 100 ms to up to two viewers). Alexa (Sinric Pro, ../common/alexa.h, state-only: this loop alone
// sets the brightness) runs on a plain WebSocket (SINRICPRO_NOSSL, platformio.ini): a TLS handshake needs more
// heap than this firmware has.
//
// The playlist always runs. On top, each beat the tracker is confident about (gate open, not calm, not stopped,
// strength >= MIN_BURST_STRENGTH) draws an explosion (the wave show's burst), faded by ShowMix's 1 - m. While
// music plays (song.h), the pattern holds for the whole song and the playlist moves on at each song change
// (a gap, a tempo jump or the 4-minute cap); with no music the 30 s rotation runs. Whatever the music does, no
// pattern stays on screen longer than SONG_MAX_MS (song_frame in layered_music.h).
//
// Credentials: ../common/credentials.h (WiFi and the Sinric Pro keys).
//
// Dark boot (led_gate.h): the LEDs stay dark from power-up until Alexa's stored on/off state arrives through
// Sinric Pro's restore (alexa.h's restore window keeps a restored brightness from switching it on), then ramp
// over 3 s. The 5 s no-state and 60 s offline fallbacks respect the power bit saved in NVS. An OFF
// stays dark through stale ON requests in the restore window on every connection.
// Telemetry (telemetry.h): a status line every 10 s and an event line as things happen, over UDP
// to the board relay on the home PC (LOG_HOST:LOG_PORT, src/xmas_lights/board_relay.py), which dates them
// into events.txt and status.txt.
#include <FastLED.h>
#include <Preferences.h>
#include <WiFi.h>
#include <esp_heap_caps.h>
#include <esp_ota_ops.h>
#include <esp_random.h>
#include <esp_timer.h>
#include <esp_wifi.h>
#include <lwip/sockets.h>

#include <algorithm>

#include "../common/credentials.h"
// coordinates.h (NUM_LEDS, cartesian) comes in through geometry.h; it has no include guard, so include it once only.
#include "geometry.h"
#include "show.h"
#include "patterns.h"
#include "layered_music.h"
#include "song.h"
#ifndef NO_ALEXA
#include "../common/alexa.h"
#include "power_store.h"
#endif
#include "mic_audio.h"
#include "monitor_server.h"
#include "led_gate.h"
#include "telemetry.h"

#ifndef LED_PIN
#define LED_PIN 13  // LED strip control pin; override with -DLED_PIN=N
#endif
#ifndef LED_BRIGHTNESS
#define LED_BRIGHTNESS 64  // Alexa's 100 % (the tree's supply browns out at 255)
#endif
#ifndef WIFI_TX_POWER
// wifi_power_t. The ESP32's default: the 220 uF capacitor across VIN-GND took care of the brownouts at boot;
// lower it (WIFI_POWER_8_5dBm) if they come back.
#define WIFI_TX_POWER WIFI_POWER_19_5dBm
#endif
#ifndef LOG_HOST
#define LOG_HOST "192.168.1.131"  // the board relay (home PC); a numeric address only: no DNS on the draw path
#endif
#ifndef LOG_PORT
#define LOG_PORT 5140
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
#ifndef BURST_GAIN
#define BURST_GAIN 1.0f  // explosions' brightness scale (1: the wave show's bursts as they are)
#endif
#ifndef LED_DITHER
#define LED_DITHER 1  // FastLED temporal dithering (its default); -DLED_DITHER=0 turns it off (flicker test)
#endif
#ifndef PATTERN_SPEED
#define PATTERN_SPEED 50  // the playlist's animation speed, percent of the patterns' own (slow under the explosions)
#endif
static_assert(PATTERN_SPEED >= 1 && PATTERN_SPEED <= 400, "-DPATTERN_SPEED=1..400 (percent)");
#ifndef MIN_BURST_STRENGTH
#define MIN_BURST_STRENGTH 0.0f  // beats weaker than this draw no explosion (0: off; the quiet-room lever)
#endif
// Diagnostic flags: -DNO_ALEXA (no Sinric Pro: tells a heap or supply problem from an Alexa one),
// -DFAKE_SINRIC_FAIL (the Sinric start is skipped and reported as failed), -DPOWER_LIMIT_MA=N (FastLED's 5 V
// power cap; its model is for WS2812, so a board-test lever, not a guarantee), -DDRAW_PROFILE (timing at
// boot, see draw_profile()), -DFORCE_PAIR=i,j (the playlist alternates patterns i and j of PATTERNS, a crossfade
// every 30 s, music or not: the on-tree fps check of the slowest pair), -DNO_TELEMETRY (no UDP lines).

constexpr int64_t kRampUs = 3000000;  // from the LED gate's decision: 0 -> LED_BRIGHTNESS over 3 s
static int64_t ramp_start_us = -1;    // -1: the LED gate has not decided (dark)
static gate::LedGate led_gate;
static bool alexa_up = false;         // the Sinric task runs: Alexa's level caps the brightness

// Boot log in NVS (survives power loss): reason, furthest stage and uptime of the last 16 boots. Saved at each
// stage and once a minute for the first 10 min, audio or not (the mic runs from boot). A flash write stalls both
// cores' flash cache for a few to tens of ms; the 8 DMA buffers (80 ms) absorb it, and a longer stall shows as a
// counted discontinuity. `streaming`, the last stage, waits for the whole firmware: server up, full brightness
// and a processed mic hop (layered::streaming_due), so a mic that works from boot does not hide the later stages.
audio::BootLog g_boot_log = {};
static audio::BootRecord* boot_rec = nullptr;
static Preferences prefs;
#ifndef NO_ALEXA
static PowerStore power_store;
#endif
static bool streamed = false, full_bright = false;
static int64_t next_log_save_us = 60000000;

static void boot_log_save(int64_t now) {
  if (!boot_rec) return;
  boot_rec->up_s = (uint16_t)std::min<int64_t>(now / 1000000, 65535);
  prefs.putBytes("boots", &g_boot_log, sizeof g_boot_log);
}

static void boot_stage(audio::BootStage s, int64_t now) {
  if (!boot_rec || (uint8_t)s <= boot_rec->stage) return;
  boot_rec->stage = (uint8_t)s;
  boot_log_save(now);
}

constexpr int64_t kServerRetryUs = 5000000;

// Draw loop state (loop task, core 1).
CRGB leds[NUM_LEDS];
#ifdef FORCE_PAIR
static constexpr int kForcePair[] = {FORCE_PAIR};
static_assert(sizeof kForcePair / sizeof kForcePair[0] == 2, "-DFORCE_PAIR=i,j: two pattern indices");
static_assert(kForcePair[0] >= 0 && kForcePair[0] < NUM_PATTERNS && kForcePair[1] >= 0 &&
                  kForcePair[1] < NUM_PATTERNS && kForcePair[0] != kForcePair[1],
              "-DFORCE_PAIR=i,j: two different indices into PATTERNS");
static Pattern* const kForced[] = {PATTERNS[kForcePair[0]], PATTERNS[kForcePair[1]]};
static Show show(kForced, 2);  // two patterns: every rotation step goes to the other one
#else
static Show show(PATTERNS, NUM_PATTERNS);
#endif
static music::WaveShow bursts_show;  // not `wave`: patterns.h has a function of that name
static music::ShowMix mix;
static int64_t last_beat_us = music::kNever;
static song::SongDetector detector;
static LiveState live_state;
static bool audio_live = false;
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
// Explosions (accepted beats) since boot, this second, and this second's strongest one.
static uint32_t bursts_total = 0;
static int bursts_sec = 0;
static float burst_str_max = 0;

static float bpm(float period_s) { return period_s > 0 ? 60.f / period_s : 0.f; }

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

// The LED gate's inputs from the Alexa observer (Sinric task, core 0), read by the loop: the first connect,
// power and level callbacks of this boot (-1: none yet).
static portMUX_TYPE gate_mux = portMUX_INITIALIZER_UNLOCKED;
static int64_t first_connect_us = -1, first_power_us = -1, first_level_us = -1;

// Telemetry (telemetry.h). Events are queued from any task with their own time and sent from the loop.
static tele::Event tele_event(tele::Ev k, int64_t at_us, int32_t a = 0, int32_t b = 0, int32_t c = 0,
                              int32_t d = 0, const char* text = nullptr, const char* text2 = nullptr) {
  tele::Event e{};
  e.up_ms = (uint64_t)(at_us / 1000);
  e.ev = k;
  e.a = a, e.b = b, e.c = c, e.d = d;
  snprintf(e.text, sizeof e.text, "%s", text ? text : "");
  snprintf(e.text2, sizeof e.text2, "%s", text2 ? text2 : "");
  return e;
}
#ifndef NO_TELEMETRY
struct MuxLock {
  portMUX_TYPE m = portMUX_INITIALIZER_UNLOCKED;
  void lock() { portENTER_CRITICAL(&m); }
  void unlock() { portEXIT_CRITICAL(&m); }
};
static tele::EventRing<MuxLock> tele_ring;
static uint32_t tele_id = 0, tele_boot = 0, tele_n = 0;
static sockaddr_in tele_dest = {};
static bool tele_dest_ok = false;
static int tele_sock = -1;
static tele::Window tele_window;
static int tele_ticks = 0;
static uint32_t tele_send_failed = 0, tele_dropped = 0, tele_last_overruns = 0, tele_last_disc = 0;
static float tele_carry_ms = 0;  // the last status line's send time, counted in the next second
static void tele_push(const tele::Event& e) { tele_ring.push(e); }
#else
static void tele_push(const tele::Event&) {}
#endif

// Even if the task fails to start, honour a saved OFF. NO_ALEXA remains a standalone diagnostic.
static uint8_t alexa_level() {
#ifndef NO_ALEXA
  if (alexa_up) return alexa_brightness();
  if (!alexa_power_of(alexa_state.load())) return 0;
#endif
  return LED_BRIGHTNESS;
}

static void network_tick(int64_t now) {
  if (!boot_ok || WiFi.status() != WL_CONNECTED) return;
  const IPAddress ip = WiFi.localIP();
  if ((uint32_t)ip != 0 && (uint32_t)ip != shown_ip) {
    shown_ip = (uint32_t)ip;
    Serial.printf("music_layered: open http://%s/\n", ip.toString().c_str());
    Serial.printf("music_layered: connected, WiFi transmit power %.1f dBm\n", tx_dbm());
    boot_stage(audio::BootStage::kWifiConnected, now);
  }
  if (!server_up && now >= next_server_try_us) {
    server_up = monitor_begin();  // prints its own error
    next_server_try_us = now + kServerRetryUs;
    static bool failed_once = false;  // one event for the first failure, not one per retry
    if (server_up) {
      boot_stage(audio::BootStage::kServerUp, now);
      Serial.println("music_layered: server up");
      tele_push(tele_event(tele::Ev::kServer, now, 1));
    } else if (!failed_once) {
      failed_once = true;
      tele_push(tele_event(tele::Ev::kServer, now, 0));
    }
  }
}

static void boot_log_tick(int64_t now) {  // once per second (draw loop)
  if (!streamed && layered::streaming_due(server_up, full_bright, mic_audio_snapshot().processed != 0)) {
    streamed = true;
    boot_stage(audio::BootStage::kStreaming, now);
  }
  if (now >= next_log_save_us && now < 600000000) {
    boot_log_save(now);
    next_log_save_us += 60000000;
  }
}

#ifndef NO_TELEMETRY
static bool tele_send(const char* line, int n) {  // non-blocking; false: not sent (counted)
  if (n <= 0 || tele_sock < 0) return false;
  if (sendto(tele_sock, line, n, 0, (const sockaddr*)&tele_dest, sizeof tele_dest) < 0) {
    tele_send_failed++;
    return false;
  }
  return true;
}

// Once a second from stats_tick: queued events and every 10th second the status line, at most 3 lines in all
// (tele::send_plan), and the one-second numbers into the window. `over` is the mic's dropped DMA buffers
// (b.overruns: overruns + missed since boot) as a delta, `qpeak` the frame queue's peak; the mic fields: front and
// back are the means over the window's seconds that saw hops (`hops` this second), disc its delta, age its worst
// one-second p95 (Window::age_p95_max_ms).
static void tele_tick(int64_t now, const audio::BoardStats& b, float fps, float frame_max_ms, float age_p95_ms,
                      uint32_t hops, float front_ms, float back_ms, const audio::Snapshot& snap,
                      const MicAudioStats& mic) {
  const int64_t t0 = esp_timer_get_time();
  const bool linked = tele_dest_ok && WiFi.status() == WL_CONNECTED;
  if (linked && tele_sock < 0) {
    tele_sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (tele_sock >= 0) fcntl(tele_sock, F_SETFL, O_NONBLOCK);
  }
  const tele::SendPlan plan = tele::send_plan(linked && tele_sock >= 0, tele_ticks + 1 >= 10);
  char line[tele::kMaxLine];
  tele::Event e;
  for (int i = 0; i < plan.events && tele_ring.pop(&e); i++)
    tele_send(line, tele::format_event(line, sizeof line, {tele_id, tele_boot, e.up_ms, tele_n++}, e));
  const float send_ms = (float)(esp_timer_get_time() - t0) * 1e-3f + tele_carry_ms;
  tele_carry_ms = 0;
  tele_window.add({(uint32_t)ESP.getFreeHeap(), (uint32_t)ESP.getMinFreeHeap(),
                   (uint32_t)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT), fps, frame_max_ms,
                   tele::counter_delta(tele_last_overruns, b.overruns), b.queue_peak, (uint32_t)bursts_sec, send_ms,
                   age_p95_ms, hops, front_ms, back_ms});
  if (++tele_ticks < 10) return;
  tele_ticks = 0;
  tele_dropped += tele_ring.take_dropped();
  const tele::MicNow mn{mic.capturing ? 1 : 0, snap.level_dbfs, snap.gain_db,
                        tele::counter_delta(tele_last_disc, snap.discontinuities), tele_window.front_mean(),
                        tele_window.back_mean()};
  if (plan.status) {
    const int64_t t1 = esp_timer_get_time();
    int sinric = 0, power = 1, level = 100;
#ifndef NO_ALEXA
    const uint32_t st_alexa = alexa_state.load();
    sinric = alexa_connected() ? 1 : 0, power = alexa_power_of(st_alexa) ? 1 : 0, level = alexa_level_of(st_alexa);
#endif
    const tele::Now s{(int)WiFi.RSSI(), tx_dbm(), sinric, power, level, (int)FastLED.getBrightness(),
                      audio_live ? 1 : 0, detector.music() ? 1 : 0, bpm(detector.song_tempo_s()),
                      show.current() ? show.current()->name : "-", tele_dropped, tele_send_failed};
    if (tele_send(line, tele::format_status(line, sizeof line, {tele_id, tele_boot, (uint64_t)(now / 1000), tele_n++},
                                            s, tele_window, mn))) {
      tele_dropped = 0;
      tele_send_failed = 0;
    }
    tele_carry_ms = (float)(esp_timer_get_time() - t1) * 1e-3f;
  }
  tele_window.reset();
}
#endif

// The show's and the mic's state for the monitor page (once a second).
static layered::ShowInfo show_info(float front_ms, float back_ms, const MicAudioStats& m) {
  layered::ShowInfo li = {};
  snprintf(li.pattern, sizeof li.pattern, "%s", show.current() ? show.current()->name : "-");
  li.music = detector.music();
  li.live = audio_live;
  li.bpm = bpm(detector.song_tempo_s());
  li.bursts = bursts_total;
  li.power = 1, li.level = 100;
#ifndef NO_ALEXA
  const uint32_t a = alexa_state.load();
  li.power = alexa_power_of(a) ? 1 : 0, li.level = alexa_level_of(a);
  li.sinric = alexa_connected();
#endif
  li.bright = FastLED.getBrightness();
  snprintf(li.led, sizeof li.led, "%s", ramp_start_us < 0 ? "-" : gate::why_name(led_gate.why));
  li.silence_dbfs = (float)(SILENCE_DBFS);
  li.capturing = m.capturing;
  li.overruns = m.overruns, li.missed = m.missed, li.init_failures = m.init_failures, li.restarts = m.restarts;
  li.front_ms = front_ms, li.back_ms = back_ms;
  if (!m.last_init.ok && strcmp(m.last_init.id, "none") != 0)  // the last attempt failed: its short step id and error
    snprintf(li.err, sizeof li.err, "%s: %s", m.last_init.id,
             strcmp(m.last_init.id, "fake") ? esp_err_to_name((esp_err_t)m.last_init.err) : "MUSIC_FAKE_I2S_FAIL");
  return li;
}

static void stats_tick(int64_t now) {
  audio::BoardStats b = {};
  float front_ms = 0, back_ms = 0;
  uint32_t hops = 0;
  mic_audio_board_stats(&b, &front_ms, &back_ms, &hops);
  float fmax = 0;
  for (int i = 0; i < n_frames; i++) fmax = std::max(fmax, frame_ms[i]);
  const float fps = n_frames * 1e6f / (float)(now - stats_us);
  const float fp99 = percentile(frame_ms, n_frames, 0.99f);
  const float ap95 = percentile(age_ms, n_ages, 0.95f);
  const MicAudioStats m = mic_audio_stats();
  monitor_set_info(b, fps, fp99, fmax, ap95, show_info(front_ms, back_ms, m));
  const audio::Snapshot s = mic_audio_snapshot();
  // Sinric Pro: connected, and its task's stack high-water mark (bytes). Never pass a null handle: FreeRTOS
  // would report the calling task's stack.
  int sinric_link = 0;
  char sinric_free[12] = "n/a";
#ifndef NO_ALEXA
  sinric_link = alexa_connected() ? 1 : 0;
  if (TaskHandle_t t = alexa_task()) snprintf(sinric_free, sizeof sinric_free, "%u", (unsigned)uxTaskGetStackHighWaterMark(t));
#endif
  // overruns/missed: the mic's dropped DMA buffers since boot (b.overruns, the telemetry's source, is their sum).
  Serial.printf("audio: mic %d overruns %u missed %u init_fail %u restarts %u, hop %.2f/%.2f ms (mean/max; front %.2f core 0, back %.2f core 1), queue peak %u, ring overflow %u, "
                "level %.1f dBFS, gain %.1f dB, gate %d calm %d stop %d, meter %d, disc %u (full %u), stack free %u B | "
                "draw: %.1f fps, p99 %.1f ms, max %.1f ms, age p95 %.1f ms (%d) | sinric %d stack_free %s | "
                "heap %u min %u largest %u | music %d live %d tempo %.1f | bursts %u (+%d, max str %.2f)\n",
                m.capturing ? 1 : 0, (unsigned)m.overruns, (unsigned)m.missed, (unsigned)m.init_failures,
                (unsigned)m.restarts, b.hop_mean_ms, b.hop_max_ms, front_ms, back_ms, (unsigned)b.queue_peak,
                (unsigned)b.ring_overflow, s.level_dbfs, s.gain_db, s.gate, s.calm, s.stopped, s.meter, (unsigned)s.discontinuities, (unsigned)s.full_resets, (unsigned)b.stack_free,
                fps, fp99, fmax, ap95, n_ages, sinric_link, sinric_free, (unsigned)ESP.getFreeHeap(),
                (unsigned)ESP.getMinFreeHeap(), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT),
                detector.music() ? 1 : 0, audio_live ? 1 : 0, bpm(detector.song_tempo_s()), (unsigned)bursts_total,
                bursts_sec, burst_str_max);
#ifndef NO_TELEMETRY
  tele_tick(now, b, fps, fmax, ap95, hops, front_ms, back_ms, s, m);
#endif
  n_frames = n_ages = 0;
  bursts_sec = 0;
  burst_str_max = 0;
  stats_us = now;
  network_tick(now);
}

#ifdef DRAW_PROFILE
// Timing build (-DDRAW_PROFILE): at boot, after the boot allocations and before WiFi (no network traffic yet),
// 50 frames each of: every pattern's draw alone, every ordered pair's crossfade (Show::frame inside the fade),
// three overlapping full-strength bursts (add_bursts_crgb) and compose's own work (glow + star over an
// overlay). Synthetic show times, 20 ms apart (the whole run stays inside the 1.5 s fade); `leds` is the
// scratch buffer (not shown). The real `show` is untouched: it has not begun, so its first frame starts its
// first pattern afresh. Then the firmware runs normally.
static void draw_profile() {
  constexpr int kFrames = 50;
  constexpr uint32_t kStepMs = 20;
  struct Stat {
    int64_t sum = 0, max = 0;
    void add(int64_t dt) { sum += dt; max = std::max(max, dt); }
    float mean_ms() const { return sum * 1e-3f / kFrames; }
  };
  auto line = [](const char* what, const Stat& s) {
    Serial.printf("profile: %s: mean %.2f ms, max %.2f ms\n", what, s.mean_ms(), s.max * 1e-3f);
  };
  Serial.printf("profile: CPU %u MHz, %d bulbs, %d frames per item\n", (unsigned)getCpuFrequencyMhz(), NUM_LEDS, kFrames);
  for (int i = 0; i < NUM_PATTERNS; i++) {
    Stat s;
    PATTERNS[i]->start();
    for (int k = 0; k < kFrames; k++) {
      fill_solid(leds, NUM_LEDS, CRGB::Black);  // as Show does before a draw
      const int64_t t0 = esp_timer_get_time();
      PATTERNS[i]->draw(k * kStepMs, leds);
      s.add(esp_timer_get_time() - t0);
    }
    char what[40];
    snprintf(what, sizeof what, "draw %d %s", i, PATTERNS[i]->name);
    line(what, s);
    delay(1);
  }
  Stat worst;
  int wa = -1, wb = -1;
  for (int a = 0; a < NUM_PATTERNS; a++)
    for (int b = 0; b < NUM_PATTERNS; b++) {
      if (a == b) continue;
      Pattern* const pair[2] = {PATTERNS[a], PATTERNS[b]};
      // A Show over the two starts a shuffled one of them: retry until it is a, then next() fades to b.
      for (int tries = 0; tries < 32; tries++) {
        Show s2(pair, 2);
        s2.frame(0, leds);
        if (s2.current() != pair[0]) continue;
        s2.next(0);
        Stat s;
        for (int k = 0; k < kFrames; k++) {
          const int64_t t0 = esp_timer_get_time();
          s2.frame(k * kStepMs, leds);
          s.add(esp_timer_get_time() - t0);
        }
        char what[48];
        snprintf(what, sizeof what, "fade %d -> %d (%s -> %s)", a, b, pair[0]->name, pair[1]->name);
        line(what, s);
        if (s.sum > worst.sum) {
          worst = s;
          wa = a;
          wb = b;
        }
        break;
      }
      delay(1);
    }
  music::WaveShow w;
  for (int j = 0; j < 3; j++) w.on_beat(j * 100000, j == 0, 0.1f, 1.f);  // three beats 100 ms apart
  Stat bursts;
  fill_solid(leds, NUM_LEDS, CRGB::Black);
  for (int k = 0; k < kFrames; k++) {
    const int64_t t0 = esp_timer_get_time();
    add_bursts_crgb(w, 250000 + k * 2000, 1.f, leds);  // all three live (0.9 s each)
    bursts.add(esp_timer_get_time() - t0);
  }
  line("bursts x3", bursts);
  static CRGB overlay[NUM_LEDS];  // black: compose's own work only
  Stat comp;
  for (int k = 0; k < kFrames; k++) {
    const int64_t t0 = esp_timer_get_time();
    compose_over(k * kStepMs, overlay, leds);
    comp.add(esp_timer_get_time() - t0);
  }
  line("compose (glow + star)", comp);
  if (wa >= 0) {
    const float frame_ms = worst.mean_ms() + bursts.mean_ms() + comp.mean_ms();
    Serial.printf("profile: slowest pair %d -> %d (%s -> %s): mean %.2f ms, max %.2f ms; with bursts x3 and compose "
                  "%.2f ms (%.0f fps before FastLED.show)\n", wa, wb, PATTERNS[wa]->name, PATTERNS[wb]->name,
                  worst.mean_ms(), worst.max * 1e-3f, frame_ms, 1000.f / frame_ms);
  }
  fill_solid(leds, NUM_LEDS, CRGB::Black);
}
#endif

// The dark boot: once per frame, before the brightness is set.
static void led_gate_tick(int64_t now) {
  gate::Inputs in{now, false, -1, -1};
#ifndef NO_ALEXA
  in.alexa = alexa_up;
#endif
  portENTER_CRITICAL(&gate_mux);
  in.connected_us = first_connect_us, in.power_us = first_power_us;
  const int64_t level_us = first_level_us;
  portEXIT_CRITICAL(&gate_mux);
  if (!led_gate.step(in)) return;
  ramp_start_us = now;
  int power = 1, level = 100;
#ifndef NO_ALEXA
  const uint32_t a = alexa_state.load();
  power = alexa_power_of(a) ? 1 : 0, level = alexa_level_of(a);
#endif
  const auto after_connect_ms = [&](int64_t t) -> int32_t {
    return t >= 0 && in.connected_us >= 0 ? (int32_t)((t - in.connected_us) / 1000) : -1;
  };
  Serial.printf("music_layered: LEDs %s (%s) at %.1f s\n", power ? "on" : "off", gate::why_name(led_gate.why),
                now * 1e-6);
  tele_push(tele_event(tele::Ev::kLed, now, power, level, after_connect_ms(in.power_us), after_connect_ms(level_us),
                       gate::why_name(led_gate.why)));
}

// Events for changes the loop sees: the mic's audio, the song detector's music, the playlist's pattern.
static void change_events(int64_t now) {
  static bool was_live = false, was_music = false;
  static const Pattern* was_pattern = nullptr;
  if (audio_live != was_live) {
    was_live = audio_live;
    tele_push(tele_event(tele::Ev::kAudio, now, audio_live ? 1 : 0, (int32_t)mic_audio_live_gen()));
  }
  if (detector.music() != was_music) {
    was_music = detector.music();
    tele_push(tele_event(tele::Ev::kMusic, now, was_music ? 1 : 0));
  }
  if (show.current() && show.current() != was_pattern) {
    was_pattern = show.current();
    tele_push(tele_event(tele::Ev::kPattern, now, 0, 0, 0, 0, was_pattern->name));
  }
}

void setup() {
  // Boot allocations first, in this order, before anything (Serial, WiFi) can fragment the heap: the tracker's
  // back and front halves, the consumers, frame and telemetry queues, the snapshot mailbox, the monitor's send
  // buffer, the event and status queues. Then Serial (its buffers are small), so the front task's own lines
  // (mic_capture.cpp: the first I2S init, read errors) print and it never prints while Serial is being set up.
  // Then, still before WiFi, the two audio tasks and the mic's DMA buffers (the front task's first I2S init;
  // mic_audio_begin waits up to 1 s for it).
  const unsigned free_before = ESP.getFreeHeap();
  const unsigned largest_before = heap_caps_get_largest_free_block(MALLOC_CAP_8BIT);
  bool ok = mic_audio_reserve() && monitor_reserve();
  if (ok) {
    events = xQueueCreate(kEventQueueDepth, sizeof(PortalEvent));
    boot_alloc_record("event queue", kEventQueueDepth * sizeof(PortalEvent), events != nullptr);
    if (events) {
      status = xQueueCreate(1, sizeof(music::ShowStatus));
      boot_alloc_record("status mailbox", sizeof(music::ShowStatus), status != nullptr);
    }
    ok = events && status;
  }
  Serial.setTxBufferSize(1024);  // before Serial.begin: prints must not stall the draw loop
  Serial.begin(115200);
  if (ok) {
    // Init results and re-creations as telemetry events (front task, core 0; the filter lives on that task).
    // A lambda: the .ino converter would prototype a named function above mic_audio.h's types.
    mic_audio_set_event_fn([](const music::MicInit& init, music::MicStep step, int64_t at_us) {
      static tele::MicEventFilter filter;  // one failure event per distinct (step, err) until a success
      if (step == music::MicStep::kInitOk) {
        filter.on_success();
        tele_push(tele_event(tele::Ev::kMic, at_us, 1));
      } else if (step == music::MicStep::kInitFailed) {
        if (filter.on_failure(init.id, init.err)) tele_push(tele_event(tele::Ev::kMic, at_us, 0, init.err, 0, 0, init.id));
      } else if (step == music::MicStep::kRestart) {
        tele_push(tele_event(tele::Ev::kMic, at_us, 2));
      }
    });
    ok = mic_audio_begin(events, status);
  }
  boot_ok = ok;
  st = music::safe_status(esp_timer_get_time());

  FastLED.addLeds<WS2811, LED_PIN, RGB>(leds, NUM_LEDS).setCorrection(TypicalLEDStrip);
  FastLED.setDither(LED_DITHER ? BINARY_DITHER : DISABLE_DITHER);
  show.set_speed(PATTERN_SPEED, millis());
#ifdef POWER_LIMIT_MA
  FastLED.setMaxPowerInVoltsAndMilliamps(5, POWER_LIMIT_MA);
#endif
  FastLED.setBrightness(0);  // dark until the LED gate decides (led_gate.h)
  random16_add_entropy(esp_random());
  geometry_init(FRONT_DEG);
  static_assert(ESP_RST_POWERON == 1 && ESP_RST_PANIC == 4 && ESP_RST_BROWNOUT == 9, "boot_log.cpp's reason names");
  const esp_reset_reason_t reason = esp_reset_reason();
  Serial.printf("music_layered: reset reason: %s\n", audio::reset_reason_name((uint8_t)reason));
  if (prefs.begin("mlayered", false)) {  // its own namespace: a board that ran another firmware keeps that log apart
    if (prefs.getBytesLength("boots") != sizeof g_boot_log ||
        prefs.getBytes("boots", &g_boot_log, sizeof g_boot_log) != sizeof g_boot_log)
      g_boot_log = {};  // none yet, or another layout: start over
    boot_rec = &audio::boot_log_start(g_boot_log, (uint8_t)reason);
    boot_log_save(esp_timer_get_time());
    static char text[16 * 96];
    audio::boot_log_format(g_boot_log, text, sizeof text);
    Serial.printf("music_layered: boot log (oldest first; also at /log):\n%s", text);
  } else {
    Serial.println("music_layered: NVS unavailable: no boot log");
  }
  {  // the boot event: this reset's reason and how far the previous boot got (from the boot log)
    static const char* const kStage[] = {"booted", "wifi_starting", "wifi_connected", "server_up",
                                         "full_brightness", "streaming"};
    static_assert((int)audio::BootStage::kStreaming == 5, "kStage follows audio::BootStage");
    const uint32_t seq = boot_rec ? boot_rec->seq : 0;
    const audio::BootRecord* prev =
        seq > 1 && g_boot_log.rec[(seq - 1) % audio::kBootLogDepth].seq == seq - 1
            ? &g_boot_log.rec[(seq - 1) % audio::kBootLogDepth] : nullptr;
    tele_push(tele_event(tele::Ev::kBoot, esp_timer_get_time(), prev ? prev->up_s : 0, prev ? 0 : -1, 0, 0,
                         audio::reset_reason_name((uint8_t)reason),
                         prev && prev->stage <= 5 ? kStage[prev->stage] : "-"));
#ifndef NO_TELEMETRY
    tele_id = esp_random();
    tele_boot = seq;
    tele_dest.sin_family = AF_INET;
    tele_dest.sin_port = htons(LOG_PORT);
    tele_dest_ok = inet_aton(LOG_HOST, &tele_dest.sin_addr) != 0;
    if (tele_dest_ok) Serial.printf("music_layered: telemetry to %s:%d (UDP)\n", LOG_HOST, LOG_PORT);
    else Serial.printf("music_layered: LOG_HOST \"%s\" is not a numeric address: no telemetry\n", LOG_HOST);
#endif
  }

#ifndef NO_ALEXA
  const int saved_power = boot_rec ? power_store.load(prefs) : -1;
  if (saved_power >= 0) alexa_init_power(saved_power != 0);
  tele_push(tele_event(tele::Ev::kPowerStore, esp_timer_get_time(), saved_power, 0, 0, 0,
                       boot_rec ? "load" : "unavailable"));
#endif

  const esp_partition_t* part = esp_ota_get_running_partition();
  Serial.printf("music_layered: free heap %u bytes, largest block %u bytes at boot; partition %s (%u KB)\n",
                free_before, largest_before, part ? part->label : "?", part ? (unsigned)(part->size / 1024) : 0u);
  const BootAlloc* allocs;
  const int n_allocs = boot_allocs(&allocs);
  for (int i = 0; i < n_allocs; i++)
    Serial.printf("music_layered: boot allocation %s, %u bytes: %s\n", allocs[i].what, (unsigned)allocs[i].bytes,
                  allocs[i].ok ? "ok" : "FAILED");
  Serial.printf("music_layered: %d bulbs, LED pin %d, brightness %d (dark until Alexa's state is known), silence %d dBFS, "
                "front %d deg; free heap %u bytes\n", NUM_LEDS, LED_PIN, LED_BRIGHTNESS,
                (int)(SILENCE_DBFS), (int)(FRONT_DEG), (unsigned)ESP.getFreeHeap());
  {  // the mic's setup. The first I2S init printed its own line ("music: I2S capture started (...)" or "music:
     // I2S init failed: ..."); only the cases where it printed nothing are added here.
#ifdef MIC_GAIN_DB
    char gain[24];
    snprintf(gain, sizeof gain, "fixed %.1f dB", (double)(MIC_GAIN_DB));
#else
    const char* gain = "AGC";
#endif
    music::MicInit fi;
    const char* first = !ok ? "; not started (boot allocation failed)"
                        : !mic_audio_first_init(&fi) ? "; no I2S init result within 1 s, still trying"
                                                     : "";
    Serial.printf("music_layered: mic: SCK %d WS %d SD %d, %s slot, gain %s%s\n", MIC_SCK, MIC_WS, MIC_SD,
                  mic_slot_name(), gain, first);
  }
#ifdef FORCE_PAIR
  Serial.printf("music_layered: FORCE_PAIR: the playlist alternates %d (%s) and %d (%s), music or not\n", kForcePair[0],
                kForced[0]->name, kForcePair[1], kForced[1]->name);
#endif
#ifdef DRAW_PROFILE
  draw_profile();
#endif
  if (!ok) {
    const char* what = n_allocs > 0 && !allocs[n_allocs - 1].ok ? allocs[n_allocs - 1].what : "?";
    Serial.printf("music_layered: BOOT ALLOCATION FAILED (%s); largest free block %u bytes; no WiFi, no server, "
                  "no Alexa, playlist only\n", what, (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));
  } else {
    boot_stage(audio::BootStage::kWifiStarting, esp_timer_get_time());
    WiFi.mode(WIFI_STA);  // starts the radio, so the transmit power below holds from the first association
    // IDF call, not WiFi.setTxPower: that one waits for the asynchronous STA_START event and refuses here
    const esp_err_t e = esp_wifi_set_max_tx_power(WIFI_TX_POWER);  // units of 0.25 dBm, as wifi_power_t
    if (e != ESP_OK) Serial.printf("music_layered: setting the WiFi transmit power failed (%s)\n", esp_err_to_name(e));
    Serial.printf("music_layered: WiFi transmit power %.1f dBm\n", tx_dbm());
    WiFi.setSleep(false);  // modem sleep adds 100+ ms receive stalls
#ifndef NO_TELEMETRY
    WiFi.onEvent([](arduino_event_id_t id, arduino_event_info_t info) {  // Arduino's event task
      static bool linked = false;
      static int last_reason = -1;
      const int64_t now = esp_timer_get_time();
      if (id == ARDUINO_EVENT_WIFI_STA_GOT_IP) {
        linked = true, last_reason = -1;
        tele_push(tele_event(tele::Ev::kWifi, now, 1, (int32_t)WiFi.RSSI(), (int32_t)WiFi.channel()));
      } else if (id == ARDUINO_EVENT_WIFI_STA_DISCONNECTED) {
        const int reason = info.wifi_sta_disconnected.reason;
        if (linked || reason != last_reason)  // not one per reconnect attempt
          tele_push(tele_event(tele::Ev::kWifi, now, 0, reason));
        linked = false, last_reason = reason;
      }
    });
#endif
    WiFi.setAutoReconnect(true);
    WiFi.begin(WIFI_SSID, WIFI_PASS);  // no wait: the URL is printed when an address arrives
#ifndef NO_ALEXA
    // State-only: the callbacks store power and level; this loop sets the brightness, never above the ramp.
#ifdef FAKE_SINRIC_FAIL
    alexa_up = false;  // bring-up test of the failure path: the start is skipped
#else
    // The observer, before the task starts (the restore may come at once). Sinric task: keep it short. (A lambda:
    // the .ino converter would prototype a named function above alexa.h's types.)
    alexa_set_observer([](AlexaCb what, uint32_t packed, bool in_window) {
      const int64_t now = esp_timer_get_time();
      const bool power_cb = what == AlexaCb::kPower || what == AlexaCb::kBlockedOn;
      portENTER_CRITICAL(&gate_mux);
      if (what == AlexaCb::kConnected && first_connect_us < 0) first_connect_us = now;
      if (power_cb && first_power_us < 0) first_power_us = now;
      if (what == AlexaCb::kLevel && first_level_us < 0) first_level_us = now;
      portEXIT_CRITICAL(&gate_mux);
      if (power_cb || what == AlexaCb::kLevel) {
        const bool power = alexa_power_of(packed);
        if (what == AlexaCb::kPower || !in_window) power_store.request(power);
        const char* cmd = what == AlexaCb::kBlockedOn ? "blocked_on" : power_cb ? "power" : "level";
        tele_push(tele_event(tele::Ev::kAlexa, now, power, alexa_level_of(packed), in_window, 0, cmd));
      } else
        tele_push(tele_event(tele::Ev::kSinric, now, what == AlexaCb::kConnected ? 1 : 0));
    });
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
  // The status first, then the beat events against it (spec "The frame"): every event updates last_beat_us,
  // an accepted one gets an explosion; all of them, with the verdict, go to the song detector.
  if (status) xQueuePeek(status, &st, 0);  // keeps the last status if empty
  song::Beat beats[kEventQueueDepth];
  int64_t fresh[kEventQueueDepth];  // arrival times, for the event-age stats
  int n = 0;
  PortalEvent pe;
  while (events && n < kEventQueueDepth && xQueueReceive(events, &pe, 0) == pdTRUE) {
    const music::BeatEvent& e = pe.ev;
    const bool accepted =
        handle_beat(st, MIN_BURST_STRENGTH, bursts_show, last_beat_us, e.t_us, e.downbeat, e.period_s, e.strength);
    if (accepted) {
      bursts_total++;
      bursts_sec++;
      burst_str_max = std::max(burst_str_max, e.strength);
    }
    beats[n] = {e.t_us, e.period_s, accepted};
    fresh[n++] = pe.arrival_us;
  }

  const int64_t now = esp_timer_get_time();
  const uint32_t now_ms = millis();  // the playlist's clock; beats, mix and bursts use `now`
  mix.update(now, st, last_beat_us);
  const audio::Snapshot snap = mic_audio_snapshot();
  audio_live = audio_live_step(live_state, mic_audio_live_gen(), snap.gen, snap.processed, now);
#ifdef FORCE_PAIR
  constexpr bool kDriveShow = false;  // a forced pair keeps its 30 s crossfades (the fps check needs them with bursts on screen)
#else
  constexpr bool kDriveShow = true;
#endif
  const SongStep song_step = song_frame(detector, show, now, now_ms, st, audio_live, beats, n, kDriveShow);
  if (song_step.why != song::Reason::kNone) {
    char line[96];
    song_line(line, sizeof line, song_step);
    Serial.println(line);
  }
  music_frame(show, now_ms, bursts_show, mix, BURST_GAIN, now, leds);
  change_events(now);
  led_gate_tick(now);  // dark (0) until it decides, then a 0 -> LED_BRIGHTNESS ramp, capped by Alexa's level
  FastLED.setBrightness(
      std::min(audio::boot_brightness(now, ramp_start_us, 0, LED_BRIGHTNESS, kRampUs), alexa_level()));
  FastLED.show();
#ifndef NO_ALEXA
  if (boot_rec && alexa_up) {
    int power;
    const auto result = power_store.flush(prefs, now, power);
    if (result != PowerStore::Result::kIdle)
      tele_push(tele_event(tele::Ev::kPowerStore, now, power, 0, 0, 0,
                           result == PowerStore::Result::kSaved ? "save" : "failed"));
  }
#endif
  if (!full_bright && ramp_start_us >= 0 && now - ramp_start_us >= kRampUs) {
    full_bright = true;
    boot_stage(audio::BootStage::kFullBrightness, now);
  }

  const int64_t shown = esp_timer_get_time();
  if (n_frames < kMaxSamples) frame_ms[n_frames++] = (float)(shown - prev_shown_us) * 1e-3f;
  prev_shown_us = shown;
  for (int i = 0; i < n && n_ages < kMaxSamples; i++) age_ms[n_ages++] = (float)(shown - fresh[i]) * 1e-3f;
  if (shown - stats_us >= 1000000) {
    boot_log_tick(shown);
    stats_tick(shown);
  }
  yield();
}
