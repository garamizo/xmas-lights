# Microphone bring-up: new pins, Sinric without TLS, a mic test sketch

Date: 2026-12-08. Branch `feat/mic-bringup`. Size: a small change.

## Why

The owner now has the INMP441 microphone, so `music_3d` can run on a board for the first time. Three
things came up on the first try:

- The wiring they chose is SCK GPIO 14, WS GPIO 27, SD GPIO 4, not the defaults (26, 25, 33). Passing
  three `-DMIC_*` flags on every flash is error-prone; the new pins should be the defaults.
- `music_3d`'s serial log fills with Sinric Pro TLS failures (`BIGNUM - Memory allocation failed`, every
  second): the TLS handshake needs ~40-50 KB of heap that the firmware lacks after allocating the ~80 KB
  beat tracker. `music_layered` hit the same thing and runs Sinric Pro on a plain WebSocket
  (`-DSINRICPRO_NOSSL`; messages stay HMAC-signed).
- Checking that the mic works should not need the tree or reading a stats line: a bench test on USB
  power, with the onboard LED's brightness following the sound level.

## Goals

1. Default mic pins SCK 14, WS 27, SD 4, defined once and shared by `music_3d` and the test sketch.
2. `music_3d` connects to Sinric Pro without TLS.
3. `Arduino/mic_test/`: the onboard LED (GPIO 2 on the nodemcu-32s) glows in proportion to the mic level.

## Non-goals

- No change to `music_3d`'s capture, tracker or show; no change to `music_portal`/`music_layered`
  (phone audio, no I2S mic).
- No change to the other Alexa firmwares (`patterns_3d`, `patterns_layered`, `patterns_1d`): they have the
  heap for TLS.
- No diagnosis logic (slot detection, verdicts) in the test sketch; it stays as simple as the owner asked.
- Old specs, plans and handoffs keep the old pins (they are history).

## Approaches

- **Chosen: a stand-alone PlatformIO sketch, LED PWM proportional to level** (the owner's call). Minimal,
  no WiFi, no LED strip, nothing to read; works off any USB charger.
- A richer serial diagnostic (both I2S slots, level per slot, verdicts: no data / wrong slot / stuck line),
  host-tested. Dropped by the owner as more than needed.
- A test mode inside `music_3d`. Rejected: it keeps the WiFi, Sinric and the 80 KB tracker the bench test
  is meant to avoid.

## Design

### Shared pins: `Arduino/common/mic_pins.h`

```cpp
#pragma once
#ifndef MIC_SCK
#define MIC_SCK 14  // INMP441 SCK (bit clock)
#endif
#ifndef MIC_WS
#define MIC_WS 27   // INMP441 WS (word select)
#endif
#ifndef MIC_SD
#define MIC_SD 4    // INMP441 SD (data out)
#endif
```

`music_3d/audio_task.h` replaces its three `#ifndef MIC_*` blocks with `#include "../common/mic_pins.h"`
(the same relative-include style as `#include "../common/alexa.h"`). `-DMIC_*` overrides keep working.
None of these pins is an ESP32 strapping pin (0, 2, 5, 12, 15); all three have internal pulls and can
drive outputs.

### `music_3d`: Sinric without TLS

`Arduino/music_3d/platformio.ini`: `build_flags = -O2 -DSINRICPRO_NOSSL`, with a comment as in
`music_layered/platformio.ini` (why: TLS heap). `build_flags` reach the SinricPro library too.

### `Arduino/mic_test/`

PlatformIO project in the style of `strip_test` (same pinned platform, `board = nodemcu-32s`,
`src_dir = .`, `monitor_speed = 115200`); no library dependencies.

- I2S capture as `music_3d` configures it, with the ESP-IDF standard-mode driver (`driver/i2s_std.h`):
  Philips format, 22 kHz, 32-bit slots, mono left slot (`-DMIC_SLOT_RIGHT`: right), pins from
  `../common/mic_pins.h`, pull-down on SD after init. A pass here validates the wiring, the slot and basic
  capture; it does not show that `music_3d` keeps up alongside WiFi, Sinric and the tracker (its own board
  check, below). `i2s_channel_read` in `loop()` with a 100 ms timeout (the argument is in milliseconds);
  only the samples actually received count, accumulated until a block is full; no tasks, no callbacks.
- Read failure (an error or a timeout): the partial block is discarded and the failure is counted; after
  1 s without a complete block the LED shows the error blink (below) until blocks arrive again, and the
  serial line reports `no data (<IDF error name>)` instead of a level.
- Level: per block of 440 samples (20 ms), samples `(raw >> 8) / 2^23` (24-bit INMP441 data), the block
  mean removed (the INMP441's DC offset), RMS in dBFS.
- LED: `ledcAttach(MIC_TEST_LED, 5000, 8)` (a failed attach is reported on serial; the level line still
  runs); duty from the level mapped linearly in dB from `MIC_TEST_FLOOR_DB` (-75) -> 0 to
  `MIC_TEST_FULL_DB` (-30) -> 255, clamped (dB because loudness is heard on a log scale). Both ends are
  provisional, overridable with `-D`, and tuned on the board from the serial level (the INMP441's noise
  floor is near -87 dBFS; normal speech at 1 m lands around -60). Fast attack, ~300 ms decay, so a
  single clap is a visible flash. `MIC_TEST_LED` defaults to `LED_BUILTIN` (GPIO 2), `-DMIC_TEST_LED=N`
  overrides.
- Serial, once per second: `mic: level <dBFS> peak <dBFS> (SCK <n> WS <n> SD <n>, <left|right> slot)`;
  a block of all-zero samples prints level `-inf` (no data on SD). One boot line with the pins, or the
  failing IDF call if the I2S init fails. Error blink (init failed, or no block for 1 s): the LED blinks
  at 2 Hz, so a failure is visible without a PC; init is retried every 5 s.
- Builds and flashes without `common/credentials.h`.

### `just` and docs

- `just mic-test <port> [-D flags]`: flashes `mic_test` through `just pio` (as `lights-music` does).
- `just pio` help: mic pin defaults 14, 27, 4, also listing `mic_test`.
- README "Music show": wiring table with the new pins; flags line; a short "Test the microphone" paragraph
  (flash `just mic-test`, clap, the onboard LED flashes; dark: check wiring, then `-DMIC_SLOT_RIGHT`).
- `CLAUDE.md`: `music_3d` pins, the `NOSSL` flag, a `mic_test/` entry.

## Testing

- `pio run` builds `music_3d` and `mic_test` (both in the worktree).
- The full pytest suite stays green (no host code changes; `tests/test_music_3d.py` compiles the host core,
  which does not include `audio_task.h`).
- On the board (owner), bench (USB power, no strip): `just mic-test <port>`: the LED is clearly brighter
  with talking or a clap nearby (~30 cm) than in silence, and falls back within a second; the serial level
  moves with the sound (tens of dB between silence and a clap). No change at all with sound: check wiring,
  then `-DMIC_SLOT_RIGHT`. Thresholds adjusted here if the LED is always dark or always full.
- On the board (owner), production: `just lights-music <port> -DLED_BRIGHTNESS=64 -DMUSIC_DEBUG=1`: no
  `ssl_client` errors; Sinric connects and Alexa on/off and brightness work; the boot line shows
  `SCK 14, WS 27, SD 4, left slot` (it prints before any sample is read, so it proves only the pins); the
  debug line's level rises and falls as music starts and stops, hops keep counting, no repeated
  `NO CAPTURE`, and the overrun/missed/yield counters stay flat while Sinric is connected.

## Left to the builder

- Exact comment wording, the decay constant within ~200-400 ms, file layout inside `mic_test/`.
