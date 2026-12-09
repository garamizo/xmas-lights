// mic_capture.cpp -- the board's music::MicDriver: the IDF standard-mode I2S channel, its IRAM callbacks and
// the SampleClock (board only; see mic_capture.h).
#include "mic_capture.h"

#include <Arduino.h>
#include <driver/gpio.h>
#include <driver/i2s_std.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

#include <atomic>

namespace {

constexpr uint32_t kDmaDesc = 8;
constexpr uint32_t kDmaFrames = music::kHop;  // one hop per DMA buffer

music::SampleClock s_clock;
i2s_chan_handle_t s_chan = nullptr;
std::atomic<uint32_t> s_overruns{0};  // ISR increments, since boot

#ifdef MIC_SLOT_RIGHT
constexpr const char* kSlotName = "right";
#else
constexpr const char* kSlotName = "left";
#endif

// IRAM ISR callbacks (CONFIG_I2S_ISR_IRAM_SAFE=1): SampleClock's writer side is always_inline, so nothing
// here calls into flash. evt->size is the buffer's bytes (32-bit mono: 4 per sample).
bool IRAM_ATTR on_recv(i2s_chan_handle_t, i2s_event_data_t* evt, void*) {
  s_clock.on_dma((uint32_t)(evt->size / sizeof(int32_t)), esp_timer_get_time());
  return false;
}

bool IRAM_ATTR on_recv_q_ovf(i2s_chan_handle_t, i2s_event_data_t* evt, void*) {
  s_clock.on_drop((uint32_t)(evt->size / sizeof(int32_t)));
  s_overruns.fetch_add(1, std::memory_order_relaxed);
  return false;
}

class IdfMicDriver : public music::MicDriver {
 public:
  music::MicInit start() override {
    i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    cc.dma_desc_num = kDmaDesc;
    cc.dma_frame_num = kDmaFrames;
    esp_err_t e = i2s_new_channel(&cc, nullptr, &s_chan);
    const char* step = "i2s_new_channel";
    const char* id = "new_channel";
    if (e == ESP_OK) {
      i2s_std_config_t sc = {
          .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(music::kRate),
          .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
          .gpio_cfg = {.mclk = I2S_GPIO_UNUSED,
                       .bclk = (gpio_num_t)MIC_SCK,
                       .ws = (gpio_num_t)MIC_WS,
                       .dout = I2S_GPIO_UNUSED,
                       .din = (gpio_num_t)MIC_SD,
                       .invert_flags = {.mclk_inv = false, .bclk_inv = false, .ws_inv = false}},
      };
#ifdef MIC_SLOT_RIGHT
      sc.slot_cfg.slot_mask = I2S_STD_SLOT_RIGHT;  // escape hatch: the left-slot mapping is wrong on this board
#else
      sc.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;  // INMP441 L/R to GND: left channel
#endif
      step = "i2s_channel_init_std_mode";
      id = "init_std";
      e = i2s_channel_init_std_mode(s_chan, &sc);
      if (e == ESP_OK) {
        // after the driver configured the pin: a floating SD (wire pulled) must read ~zeros, not noise
        step = "gpio_pulldown_en";
        id = "pulldown";
        e = gpio_pulldown_en((gpio_num_t)MIC_SD);
      }
      if (e == ESP_OK) {
        i2s_event_callbacks_t cbs = {};
        cbs.on_recv = on_recv;
        cbs.on_recv_q_ovf = on_recv_q_ovf;
        step = "i2s_channel_register_event_callback";
        id = "callbacks";
        e = i2s_channel_register_event_callback(s_chan, &cbs, nullptr);
      }
      if (e == ESP_OK) {
        s_clock.reset();  // no ISR runs before enable
        step = "i2s_channel_enable";
        id = "enable";
        e = i2s_channel_enable(s_chan);
      }
      if (e != ESP_OK) {
        i2s_del_channel(s_chan);
        s_chan = nullptr;
      }
    } else {
      s_chan = nullptr;
    }
    if (e != ESP_OK) {
      Serial.printf("music: I2S init failed: %s: %s; retry in 5 s\n", step, esp_err_to_name(e));
      return {false, step, id, (int)e};
    }
    Serial.printf("music: I2S capture started (SCK %d, WS %d, SD %d, %s slot)\n", MIC_SCK, MIC_WS, MIC_SD,
                  kSlotName);
    return {true, "", "", (int)ESP_OK};
  }

  void stop() override {
    if (!s_chan) return;
    i2s_channel_disable(s_chan);
    i2s_del_channel(s_chan);
    s_chan = nullptr;
  }

  music::MicRead read(int32_t* dst, int samples, int* got, int* err) override {
    size_t bytes = 0;
    const esp_err_t e = s_chan ? i2s_channel_read(s_chan, dst, (size_t)samples * sizeof(int32_t), &bytes,
                                                  pdMS_TO_TICKS(50))
                               : ESP_ERR_INVALID_STATE;
    *got = (int)(bytes / sizeof(int32_t));
    *err = (int)e;
    if (e != ESP_OK && e != last_err_) Serial.printf("music: I2S read: %s\n", esp_err_to_name(e));
    last_err_ = e;
    if (e == ESP_OK) return music::MicRead::kOk;
    return e == ESP_ERR_TIMEOUT ? music::MicRead::kTimeout : music::MicRead::kError;
  }

  int64_t now_us() override { return esp_timer_get_time(); }
  void sleep_ms(int ms) override { vTaskDelay(pdMS_TO_TICKS(ms)); }
  void sleep_tick() override { vTaskDelay(1); }

 private:
  esp_err_t last_err_ = ESP_OK;  // the previous read's result, kept across re-creations: each error prints once
};

IdfMicDriver s_driver;

}  // namespace

music::MicDriver& mic_driver() { return s_driver; }
const music::SampleClock& mic_clock() { return s_clock; }
uint32_t mic_overruns() { return s_overruns.load(std::memory_order_relaxed); }
uint32_t mic_missed() { return s_clock.missed_buffers(); }
const char* mic_slot_name() { return kSlotName; }
