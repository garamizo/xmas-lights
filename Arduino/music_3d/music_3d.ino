// Music-reactive tree: an INMP441 I2S microphone feeds madmom lite (madmom's online beat network and DBN,
// ported to C++, CC BY-NC-SA 4.0, non-commercial) on core 0 (audio_task.cpp); this loop on core 1 draws
// the wave show (a colour band up the tree on each downbeat, a burst on each beat), mixed with the calm
// show when the beats are unsure or it is quiet, on the calibrated bulbs. Alexa (Sinric Pro) turns it on/off
// and sets the brightness (alexa.h); it runs without WiFi too.
#include <FastLED.h>
#include <esp_heap_caps.h>
#include <esp_ota_ops.h>
#include <esp_timer.h>

#include <algorithm>

#include "../patterns_3d/coordinates.h"  // NUM_LEDS, cartesian (no include guard: include it once only)
#include "audio_task.h"
#include "wave.h"
#include "../common/alexa.h"  // needs ../common/credentials.h

#ifndef LED_PIN
#define LED_PIN 13  // LED strip control pin; override with -DLED_PIN=N
#endif
#ifndef LED_BRIGHTNESS
#define LED_BRIGHTNESS 255  // Alexa's 100 %
#endif
#ifndef MUSIC_DEBUG
#define MUSIC_DEBUG 0  // 1: print audio and draw stats once per second
#endif

CRGB leds[NUM_LEDS];
static float rgb[NUM_LEDS][3];
static music::WaveShow show;
static music::ShowMix mix;
static QueueHandle_t events = nullptr, status = nullptr;
static music::ShowStatus st;
static int64_t last_beat_us = music::kNever;

#if MUSIC_DEBUG
// Draw-loop stats for the once-per-second line: frame intervals and event age at first display.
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

static void print_stats(int64_t now) {
  const AudioStats a = audio_stats();
  float fmax = 0;
  for (int i = 0; i < n_frames; i++) fmax = std::max(fmax, frame_ms[i]);
  const float fps = n_frames * 1e6f / (float)(now - stats_us);
  const float fp99 = percentile(frame_ms, n_frames, 0.99f);
  const float ap95 = percentile(age_ms, n_ages, 0.95f);
  // heap: free now / minimum ever (read it after "Connected to SinricPro"); stack: the audio task's unused bytes
  Serial.printf("audio: hop %.2f/%.2f ms (mean/max, %u hops), overruns %u, missed %u, yields %u, disc %u "
                "(full %u), inits failed %u, level %.1f dBFS, gain %.1f dB, tempo %.1f bpm, beats %u down %u, "
                "gate %d calm %d stop %d (stops %u), stack free %u B%s | draw: %.1f fps, p99 %.1f ms, max %.1f ms, "
                "age p95 %.1f ms (%d) | heap %u min %u\n",
                a.hop_mean_us / 1000.f, a.hop_max_us / 1000.f, a.hops, a.overruns, a.missed, a.yields,
                a.discontinuities, a.full_resets, a.init_failures, a.level_dbfs, a.gain_db, a.tempo_bpm, a.beats,
                a.downbeats, a.gate_open, a.calm, a.stopped, a.stops, a.stack_free,
                a.capturing ? "" : " NO CAPTURE", fps, fp99, fmax, ap95, n_ages, ESP.getFreeHeap(),
                ESP.getMinFreeHeap());
  n_frames = n_ages = 0;
  stats_us = now;
}
#endif

static inline uint8_t to8(float v) { return (uint8_t)(v * 255.f + 0.5f); }  // v is 0..1

void setup() {
  const unsigned largest_before = heap_caps_get_largest_free_block(MALLOC_CAP_8BIT);
  const bool reserved = audio_reserve();  // ~80 kB contiguous, before WiFi takes the heap
  FastLED.addLeds<WS2811, LED_PIN, RGB>(leds, NUM_LEDS).setCorrection(TypicalLEDStrip);
  Serial.setTxBufferSize(1024);  // before alexa_begin's Serial.begin: prints must not stall the draw loop
  alexa_begin(LED_BRIGHTNESS);  // also Serial.begin(115200)
  st = music::safe_status(esp_timer_get_time());
  events = xQueueCreate(kEventQueueDepth, sizeof(music::BeatEvent));
  status = xQueueCreate(1, sizeof(music::ShowStatus));
  Serial.printf("music_3d: largest free heap block %u bytes at boot; beat tracker %u bytes: %s\n", largest_before,
                (unsigned)sizeof(music::BeatTracker), reserved ? "allocated" : "ALLOCATION FAILED");
  if (!reserved)
    Serial.printf("music_3d: audio_reserve() needs %u contiguous bytes; largest free block now %u bytes\n",
                  (unsigned)sizeof(music::BeatTracker), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));
  const bool ok = reserved && events && status && audio_begin(events, status);
  const esp_partition_t* part = esp_ota_get_running_partition();
  Serial.printf("music_3d: %d bulbs, LED pin %d, brightness %d; mic SCK %d WS %d SD %d; gain %s, silence %d dBFS\n",
                NUM_LEDS, LED_PIN, LED_BRIGHTNESS, MIC_SCK, MIC_WS, MIC_SD, audio_gain_mode(), (int)(SILENCE_DBFS));
  Serial.printf("music_3d: partition %s (%u KB), free heap %u bytes%s\n", part ? part->label : "?",
                part ? (unsigned)(part->size / 1024) : 0u, ESP.getFreeHeap(),
                ok ? "" : "; AUDIO TASK NOT STARTED (warm white only)");
#if MUSIC_DEBUG
  prev_shown_us = stats_us = esp_timer_get_time();
#endif
}

void loop() {
#if MUSIC_DEBUG
  int64_t fresh[kEventQueueDepth];
  int n_fresh = 0;
#endif
  music::BeatEvent ev;
  while (events && xQueueReceive(events, &ev, 0) == pdTRUE) {
    show.on_beat(ev.t_us, ev.downbeat, ev.period_s, ev.strength);
    last_beat_us = ev.t_us;
#if MUSIC_DEBUG
    if (n_fresh < kEventQueueDepth) fresh[n_fresh++] = ev.t_us;
#endif
  }
  if (status) xQueuePeek(status, &st, 0);  // keeps the last status if empty (never: overwritten each hop)

  const int64_t now = esp_timer_get_time();
  mix.update(now, st, last_beat_us);
  show.render(now, cartesian, NUM_LEDS, mix, rgb);
  for (int i = 0; i < NUM_LEDS; i++) leds[i] = CRGB(to8(rgb[i][0]), to8(rgb[i][1]), to8(rgb[i][2]));
  FastLED.show();

#if MUSIC_DEBUG
  const int64_t shown = esp_timer_get_time();
  if (n_frames < kMaxSamples) frame_ms[n_frames++] = (float)(shown - prev_shown_us) * 1e-3f;
  prev_shown_us = shown;
  for (int i = 0; i < n_fresh && n_ages < kMaxSamples; i++) age_ms[n_ages++] = (float)(shown - fresh[i]) * 1e-3f;
  if (shown - stats_us >= 1000000) print_stats(shown);
#endif
  yield();
}
