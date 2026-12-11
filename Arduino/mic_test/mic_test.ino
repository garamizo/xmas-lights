// mic_test -- INMP441 bench test: the onboard LED glows with the microphone level. No WiFi, no LED strip.
//
// The capture is set up as music_layered sets it up (IDF standard-mode I2S, Philips, 22 kHz, 32-bit slots,
// mono left slot or -DMIC_SLOT_RIGHT, pins from ../common/mic_pins.h, pull-down on SD), so a lit LED here means
// the wiring and the slot are right for music_layered too. It does not show that music_layered keeps up with
// WiFi running.
//
// LED: each 20 ms block's RMS level in dBFS, mapped linearly from MIC_TEST_FLOOR_DB (off) to MIC_TEST_FULL_DB
// (full); instant attack, ~300 ms decay. A pulled SD wire reads zeros: LED off, level -inf. Blinking at 2 Hz:
// the I2S init failed (retried every 5 s) or no block arrived for 1 s; serial says which.
// Serial (115200), once per second: level and peak in dBFS, or "no data".
#include <Arduino.h>
#include <driver/gpio.h>
#include <driver/i2s_std.h>
#include <math.h>

#include "../common/mic_pins.h"

#ifndef MIC_TEST_LED
#define MIC_TEST_LED LED_BUILTIN  // GPIO 2 on the nodemcu-32s
#endif
#ifndef MIC_TEST_FLOOR_DB
#define MIC_TEST_FLOOR_DB -75  // this level and below: LED off (provisional: tune from the serial level)
#endif
#ifndef MIC_TEST_FULL_DB
#define MIC_TEST_FULL_DB -30  // this level and above: LED full
#endif

#ifdef MIC_SLOT_RIGHT
constexpr const char* kSlotName = "right";
#else
constexpr const char* kSlotName = "left";
#endif

constexpr uint32_t kRate = 22000;
constexpr int kBlock = 440;                   // 20 ms
constexpr uint32_t kReadTimeoutMs = 100;      // i2s_channel_read's timeout is in milliseconds
constexpr uint32_t kNoDataMs = 1000;          // no complete block this long: error blink
constexpr uint32_t kRetryMs = 5000;           // between init attempts
constexpr uint32_t kBlinkMs = 250;            // toggle period: 2 Hz
const float kDecay = expf(-20.0f / 300.0f);  // per block: ~300 ms decay (float: -20/300 in int is 0)

i2s_chan_handle_t chan = nullptr;
int32_t buf[kBlock];
int fill = 0;                         // samples in buf
uint32_t last_block_ms = 0, last_init_ms = 0, last_print_ms = 0, last_blink_ms = 0;
bool blink_on = false, was_failing = false;
float duty = 0;                       // LED envelope, 0..255
float level_db = -INFINITY;           // last block's RMS level
float peak = 0;                       // this second's peak |x|
const char* last_error = "no block yet";

bool mic_init() {
  i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
  const char* step = "i2s_new_channel";
  esp_err_t e = i2s_new_channel(&cc, nullptr, &chan);
  if (e == ESP_OK) {
    i2s_std_config_t sc = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(kRate),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {.mclk = I2S_GPIO_UNUSED,
                     .bclk = (gpio_num_t)MIC_SCK,
                     .ws = (gpio_num_t)MIC_WS,
                     .dout = I2S_GPIO_UNUSED,
                     .din = (gpio_num_t)MIC_SD,
                     .invert_flags = {.mclk_inv = false, .bclk_inv = false, .ws_inv = false}},
    };
#ifdef MIC_SLOT_RIGHT
    sc.slot_cfg.slot_mask = I2S_STD_SLOT_RIGHT;
#else
    sc.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;  // INMP441 L/R to GND
#endif
    step = "i2s_channel_init_std_mode";
    e = i2s_channel_init_std_mode(chan, &sc);
    if (e == ESP_OK) {
      step = "gpio_pulldown_en";  // a pulled SD wire reads zeros, not noise
      e = gpio_pulldown_en((gpio_num_t)MIC_SD);
    }
    if (e == ESP_OK) {
      step = "i2s_channel_enable";
      e = i2s_channel_enable(chan);
    }
    if (e != ESP_OK) i2s_del_channel(chan);
  }
  if (e != ESP_OK) {
    chan = nullptr;
    last_error = "I2S init failed";
    Serial.printf("mic: %s failed: %s; retry in 5 s\n", step, esp_err_to_name(e));
    return false;
  }
  fill = 0;
  last_block_ms = millis();
  Serial.printf("mic: capture started (SCK %d, WS %d, SD %d, %s slot)\n", MIC_SCK, MIC_WS, MIC_SD, kSlotName);
  return true;
}

// One full block: DC removed, RMS in dBFS (-inf for an all-zero block), the second's peak.
void on_block() {
  float x[kBlock], mean = 0;
  for (int i = 0; i < kBlock; i++) {
    x[i] = (float)(buf[i] >> 8) * (1.0f / 8388608.0f);  // INMP441: 24-bit data in a 32-bit slot
    mean += x[i];
  }
  mean /= kBlock;
  float ss = 0;
  for (int i = 0; i < kBlock; i++) {
    const float d = x[i] - mean;  // without the INMP441's DC offset, which would dominate a quiet room's peak
    ss += d * d;
    peak = fmaxf(peak, fabsf(d));
  }
  const float rms = sqrtf(ss / kBlock);
  level_db = rms > 0 ? 20.0f * log10f(rms) : -INFINITY;

  float t = (level_db - MIC_TEST_FLOOR_DB) / (float)(MIC_TEST_FULL_DB - MIC_TEST_FLOOR_DB);
  t = isfinite(t) ? fminf(fmaxf(t, 0.0f), 1.0f) : 0.0f;
  duty = fmaxf(255.0f * t, duty * kDecay);
  last_block_ms = millis();
}

void setup() {
  Serial.begin(115200);
  delay(200);
  if (!ledcAttach(MIC_TEST_LED, 5000, 8)) Serial.printf("mic: ledcAttach(%d) failed: no LED output\n", MIC_TEST_LED);
  last_init_ms = millis();
  mic_init();
}

void loop() {
  const uint32_t now = millis();
  if (!chan && now - last_init_ms >= kRetryMs) {
    last_init_ms = now;
    mic_init();
  }
  if (chan) {
    size_t got = 0;
    const esp_err_t e = i2s_channel_read(chan, buf + fill, (size_t)(kBlock - fill) * sizeof(int32_t), &got,
                                         kReadTimeoutMs);
    fill += (int)(got / sizeof(int32_t));
    if (e != ESP_OK) {
      fill = 0;  // a gap: drop the partial block
      last_error = esp_err_to_name(e);
    } else if (fill == kBlock) {
      on_block();
      fill = 0;
    }
  } else {
    delay(10);
  }

  const bool failing = !chan || millis() - last_block_ms >= kNoDataMs;
  if (failing) {
    if (!was_failing) {
      last_blink_ms = millis();  // a new failure starts with the LED on
      blink_on = true;
    }
    while (millis() - last_blink_ms >= kBlinkMs) {  // fixed schedule: 100 ms read timeouts do not stretch it
      last_blink_ms += kBlinkMs;
      blink_on = !blink_on;
    }
    ledcWrite(MIC_TEST_LED, blink_on ? 255 : 0);
  } else {
    ledcWrite(MIC_TEST_LED, (uint32_t)(duty + 0.5f));
  }
  was_failing = failing;

  if (millis() - last_print_ms >= 1000) {
    last_print_ms = millis();
    if (failing) {
      Serial.printf("mic: no data (%s)\n", last_error);
    } else {
      Serial.printf("mic: level %.1f peak %.1f dBFS (SCK %d WS %d SD %d, %s slot)\n", level_db,
                    peak > 0 ? 20.0f * log10f(peak) : -INFINITY, MIC_SCK, MIC_WS, MIC_SD, kSlotName);
    }
    peak = 0;
  }
}
