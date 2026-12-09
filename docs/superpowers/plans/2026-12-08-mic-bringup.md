# Microphone bring-up Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** New default INMP441 pins (SCK 14, WS 27, SD 4) shared by `music_3d` and a new `mic_test` sketch that
drives the onboard LED from the mic level; `music_3d` talks to Sinric Pro without TLS.

**Architecture:** One guarded header `Arduino/common/mic_pins.h` replaces the pin defaults in
`music_3d/audio_task.h`. `-DSINRICPRO_NOSSL` goes into `music_3d/platformio.ini`. `Arduino/mic_test/` is a
stand-alone PlatformIO sketch (no WiFi, no FastLED): IDF standard-mode I2S configured like `music_3d`, 20 ms
blocks -> RMS dBFS -> LEDC PWM on `LED_BUILTIN`, a serial line once per second.

**Tech Stack:** PlatformIO, pioarduino 55.03.31-2 (Arduino-ESP32 3.3.1, IDF 5.5), `driver/i2s_std.h`, LEDC
(`ledcAttach`/`ledcWrite`), `just`.

**Spec:** `docs/superpowers/specs/2026-12-08-mic-bringup-design.md`

## Global Constraints

- Default pins: `MIC_SCK` 14, `MIC_WS` 27, `MIC_SD` 4, each `#ifndef`-guarded so `-DMIC_*` overrides work.
- `-DMIC_SLOT_RIGHT` selects the right slot in both sketches; default left.
- I2S: Philips, 22000 Hz, 32-bit data and slots, mono, SD pull-down after `i2s_channel_init_std_mode`;
  samples `(raw >> 8) / 8388608.0f`.
- `mic_test`: block 440 samples; LED map `MIC_TEST_FLOOR_DB` (-75) -> 0, `MIC_TEST_FULL_DB` (-30) -> 255,
  clamped; instant attack, ~300 ms decay; `MIC_TEST_LED` defaults to `LED_BUILTIN`; read timeout 100 (ms);
  error blink 2 Hz after init failure or 1 s without a complete block; init retry every 5 s.
- `mic_test` must build without `Arduino/common/credentials.h`.
- No change to `music_3d`'s capture code, `music_portal`, `music_layered`, or the other Alexa firmwares.
  Old specs/plans/handoffs keep the old pins.
- `credentials.h` is gitignored and absent in the worktree: to build `music_3d` here, copy it from the main
  checkout (`cp /home/garamizo/xmas-lights/Arduino/common/credentials.h Arduino/common/`); never commit it.

## Review Focus

1. SD wire loose or unplugged: the pull-down makes samples zero; `mic_test` must show level `-inf`, LED off,
   not noise and not the error blink (data does arrive, it is zeros). Task 2, Step 4.
2. L/R tied high (data in the right slot): LED stays dark with sound; `-DMIC_SLOT_RIGHT` build must light it.
   Task 2, Step 4 (build check) and the README paragraph.
3. I2S init failing (e.g. `-DMIC_SCK=40`, not a GPIO on the ESP32): serial names the failing IDF call, LED blinks
   2 Hz, init retried every 5 s, no reboot loop. Task 2, Step 4.
4. `-DMIC_*` overrides still reach `music_3d` after the move to the shared header (a stale copy of the old
   defaults must not win). Task 1, Step 1.
5. Flash flags appended to `PLATFORMIO_BUILD_FLAGS` (e.g. `-DLED_BRIGHTNESS=64`) must not drop the ini's
   `-DSINRICPRO_NOSSL`: PlatformIO appends them. Task 1, Step 4 checks the verbose build line.

---

### Task 1: Shared pins header; `music_3d` without TLS

**Files:**
- Create: `Arduino/common/mic_pins.h`
- Modify: `Arduino/music_3d/audio_task.h:14-22` (the three `#ifndef MIC_*` blocks)
- Modify: `Arduino/music_3d/platformio.ini` (`build_flags`, comment)
- Modify: `justfile:94` (pin defaults in `just pio` help), `README.md:110-129` (wiring table, flags line),
  `CLAUDE.md` (`music_3d` entry: pins, `-DSINRICPRO_NOSSL`; `common/` entry: `mic_pins.h`)

**Interfaces:**
- Produces: `Arduino/common/mic_pins.h` defining `MIC_SCK`, `MIC_WS`, `MIC_SD` (guarded), included as
  `"../common/mic_pins.h"` from a sketch directory.

- [ ] **Step 1: Write the header check (fails: no header yet)**

```bash
set -o pipefail
pins() { printf '#include "Arduino/common/mic_pins.h"\nSCK=MIC_SCK WS=MIC_WS SD=MIC_SD\n' | g++ -E -P -x c++ "$@" - | tail -1; }
pins                                              # expected: SCK=14 WS=27 SD=4
pins -DMIC_SCK=26 -DMIC_WS=25 -DMIC_SD=33         # expected: SCK=26 WS=25 SD=33
```

Run now: fails (non-zero exit, "mic_pins.h: No such file").

- [ ] **Step 2: Create `mic_pins.h` (spec's block, header comment naming the wiring incl. L/R to GND); in
  `audio_task.h` replace the three blocks with `#include "../common/mic_pins.h"`**

- [ ] **Step 3: Rerun Step 1's commands** — expected the two lines above. The production include path:
  `grep -n '#include "../common/mic_pins.h"' Arduino/music_3d/audio_task.h` prints one line, and
  `grep -rnE "define MIC_(SCK|WS|SD)\b" Arduino --include=*.h --include=*.cpp --include=*.ino` prints only
  `Arduino/common/mic_pins.h`.

- [ ] **Step 4: NOSSL and build**

`platformio.ini`: `build_flags = -O2 -DSINRICPRO_NOSSL`, comment as in `music_layered/platformio.ini:24-26`.
Copy `credentials.h` (Global Constraints), then:

Run (one command; keeps pio's exit status and looks only at real compiler lines of the SinricPro library):

```bash
set -o pipefail
PLATFORMIO_BUILD_FLAGS="-DLED_BRIGHTNESS=64" pio run -d Arduino/music_3d -v > /tmp/claude-1000/s/077253557231/scratchpad/m3d.log 2>&1 \
  && grep -E "xtensa-esp32-elf-g\+\+ .*SinricPro" /tmp/claude-1000/s/077253557231/scratchpad/m3d.log \
     | grep -- "-DSINRICPRO_NOSSL" | grep -c -- "-DLED_BRIGHTNESS=64"
```

Expected: exit 0 and a count > 0 (the flag change forces a recompile, so the compile lines are there).
Then `pio run -d Arduino/music_3d`: `SUCCESS`.

- [ ] **Step 5: Docs** — README table SCK 14 / WS 27 / SD 4 and the flags line "(default 14, 27, 4)"; justfile
  help "(default 14, 27, 4)"; CLAUDE.md `music_3d` pins, the NOSSL note (as `music_layered` has it), `common/`
  lists `mic_pins.h` (shared by `music_3d` and `mic_test`).

- [ ] **Step 6: Commit** (`git status` must not list `credentials.h`)

```bash
git add Arduino/common/mic_pins.h Arduino/music_3d/audio_task.h Arduino/music_3d/platformio.ini justfile README.md CLAUDE.md
git commit -m "feat(music_3d): mic pins 14/27/4 in a shared header; Sinric Pro without TLS"
```

### Task 2: `mic_test` sketch

**Files:**
- Create: `Arduino/mic_test/platformio.ini`, `Arduino/mic_test/mic_test.ino`
- Modify: `justfile` (recipe `mic-test` after `lights-music`), `README.md` ("Test the microphone" paragraph
  before the music_3d flags), `CLAUDE.md` (`mic_test/` entry next to `strip_test/`)

**Interfaces:**
- Consumes: `../common/mic_pins.h` (Task 1).

- [ ] **Step 1: `platformio.ini`** — copy `strip_test/platformio.ini` minus `lib_deps`; header comment
  `; Build: pio run   Flash: just mic-test <port>   Monitor: pio device monitor`.

- [ ] **Step 2: `mic_test.ino`**

Macros (all `#ifndef`): `MIC_TEST_LED` (`LED_BUILTIN`), `MIC_TEST_FLOOR_DB` (-75), `MIC_TEST_FULL_DB` (-30).
Structure, one file, no tasks:
- `bool mic_init()` — the channel setup of `audio_task.cpp` (`i2s_new_channel` master RX, std config as in
  Global Constraints, slot mask left/right, `i2s_channel_init_std_mode`, `gpio_pulldown_en(MIC_SD)`,
  `i2s_channel_enable`; no callbacks); on failure prints `mic: <call> failed: <esp_err_to_name>`, deletes the
  channel, returns false. Success prints `mic: capture started (SCK %d, WS %d, SD %d, %s slot)`.
- `loop()`: if no channel, retry `mic_init` every 5 s. Read into a 440-sample buffer at the fill offset with
  `i2s_channel_read(chan, buf + fill, bytes_left, &got, 100)`; add `got / 4` to `fill`; on an error or timeout
  discard the partial block (`fill = 0`) and remember the error name. On a full block: remove the mean,
  RMS -> dBFS (`-INFINITY` for zero RMS), track the second's peak `|x|`.
- LED: target duty from the dB map; `float duty = max(target, duty * expf(-20.0f / 300.0f))` per block
  (float state, float literals: integer `-20/300` is 0 and the LED would never fall; instant attack, 300 ms
  decay); `ledcWrite`. Error blink (no channel, or 1 s since the last full block): toggle every 250 ms.
  `ledcAttach` failure is printed once at boot.
- Once per second: `mic: level %.1f peak %.1f dBFS (SCK %d WS %d SD %d, %s slot)` with the last block's level,
  or `mic: no data (%s)` with the remembered error name when blinking.

- [ ] **Step 3: Build without credentials** — `grep -rn "credentials\|alexa" Arduino/mic_test` prints nothing; then
  a clean build with the header moved aside and always restored:

```bash
( d=$(mktemp -d /tmp/claude-1000/s/077253557231/scratchpad/cred.XXXX); mv Arduino/common/credentials.h "$d/"
  trap 'mv "$d/credentials.h" Arduino/common/' EXIT
  pio run -d Arduino/mic_test -t clean >/dev/null && pio run -d Arduino/mic_test )
test -f Arduino/common/credentials.h && echo restored
```

Expected: `SUCCESS`, then `restored`.

- [ ] **Step 4: Variant builds** (Review Focus 2, 3) — each `SUCCESS`:
  `PLATFORMIO_BUILD_FLAGS="-DMIC_SLOT_RIGHT" pio run -d Arduino/mic_test`,
  `PLATFORMIO_BUILD_FLAGS="-DMIC_SCK=40" pio run -d Arduino/mic_test` (builds; on the board it must blink).
  Read the code once against Review Focus 1-3: a zero block gives `-inf`, LED off, no blink; an init
  failure blinks and retries; a timeout discards only the partial block; the decay uses float math.
  The behaviour itself is checked on the board (Final verification), not by a host test: the sketch is a
  deliberately minimal bench tool.

- [ ] **Step 5: `just mic-test`** — recipe as `lights-music` (`exec just pio "$port" mic_test "$@"`), comment
  `# Microphone bench test (onboard LED follows the mic level; no WiFi, no strip): just mic-test <port> [-D flags]`.
  Run: `just mic-test` (no args) — expected: the `just pio` port/sketch list, with `mic_test` among sketches.

- [ ] **Step 6: Docs** — README paragraph: wire the mic, `just mic-test <port>`, talk or clap ~30 cm away and
  the onboard LED brightens and fades; serial level moves with sound; dark with sound -> check wiring, then
  `-DMIC_SLOT_RIGHT`; blinking -> I2S init failed or no data, see serial; `-DMIC_TEST_FLOOR_DB/FULL_DB` to
  tune. CLAUDE.md `mic_test/` entry (one line style of `strip_test/`).

- [ ] **Step 7: Commit**

```bash
git add Arduino/mic_test justfile README.md CLAUDE.md
git commit -m "feat(mic_test): onboard LED follows the INMP441 level; just mic-test"
```

### Final verification (before reviews)

- `pio run -d Arduino/music_3d` and `pio run -d Arduino/mic_test`: `SUCCESS`.
- `/home/garamizo/xmas-lights/.env/bin/pytest -q -m "not slow"` from the worktree (the main checkout's venv: no Python changes on this branch, so its editable install is equivalent; expected all pass).
- Board checks are the owner's (spec "Testing"): bench with `just mic-test` (sound brightens the LED and it
  fades within a second; SD wire pulled: LED off, level `-inf`, no blink; `just mic-test <port> -DMIC_SCK=40`:
  serial names the failing call, 2 Hz blink, a retry line every 5 s; optional: L/R to 3.3 V -> dark with sound,
  `-DMIC_SLOT_RIGHT` -> works again), then
  `just lights-music <port> -DLED_BRIGHTNESS=64 -DMUSIC_DEBUG=1`.
