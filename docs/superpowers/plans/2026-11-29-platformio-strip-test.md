# PlatformIO calibration build + strip test firmware Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build/flash `calibrate_xmas_tree_binary` with PlatformIO via `just pio`, and add a
`test_strips` firmware that walks 50-bulb blocks to check the data GPIO, bulb count and fading.

**Architecture:** One `platformio.ini` per sketch folder with `src_dir = .`, so files (and
`code_table.h`) stay put. `DATA_PIN` / `NUM_LEDS` are `#ifndef` defaults overridable by `-D`
build flags that `just pio` forwards through `PLATFORMIO_BUILD_FLAGS`.

**Tech Stack:** PlatformIO (pioarduino espressif32, Arduino-ESP32 3.3.x), FastLED, just.

**Spec:** `docs/superpowers/specs/2026-11-29-platformio-strip-test-design.md`

## Global Constraints

- Board `nodemcu-32s`, `framework = arduino`, `monitor_speed = 115200`.
- Platform URL (copied from ~/inkboard/platformio.ini):
  `https://github.com/pioarduino/platform-espressif32/releases/download/55.03.31-2/platform-espressif32.zip`
- `lib_deps = fastled/FastLED@3.10.3`; if that version does not build, use the newest 3.x that
  does and pin it exactly in both files.
- Defaults: `DATA_PIN` 13; test firmware `NUM_LEDS` 400, block size 50, 1 s per block.
- `code_table.h` stays at `Arduino/calibrate_xmas_tree_binary/code_table.h`, unedited.
- `just flash` and the other sketches are unchanged.

## Review Focus

- `just pio <sketch>` with no flags: `PLATFORMIO_BUILD_FLAGS` empty, build still uses defaults.
- `NUM_LEDS` not a multiple of 50 (451): last block lights only bulb 450, the previous block
  is cleared.
- Color wrap: after the white pass the next pass is red again, starting at block 0.
- A failing `pio` (bad pin, no board on the port) makes `just pio` exit non-zero.
- `.pio/` build dirs never show up in `git status`.

---

### Task 1: PlatformIO build for the calibration firmware + `just pio`

**Files:**
- Create: `Arduino/calibrate_xmas_tree_binary/platformio.ini`
- Modify: `Arduino/calibrate_xmas_tree_binary/calibrate_xmas_tree_binary.ino:6` (`DATA_PIN`)
- Modify: `justfile` (new `pio` recipe after `flash`), `.gitignore` (`.pio/`)
- Modify: `README.md:24` (step 1), `CLAUDE.md` (layout entry + pipeline step 1)

**Interfaces:**
- Produces: `just pio <sketch> [-DNAME=VALUE ...]` builds and uploads `Arduino/<sketch>` to
  `{{port}}`. Sketches read `DATA_PIN` behind `#ifndef DATA_PIN`.

- [ ] **Step 1: `platformio.ini`**

```ini
; Build: pio run   Flash: just pio calibrate_xmas_tree_binary   Monitor: pio device monitor
[platformio]
src_dir = .

[env:nodemcu-32s]
platform = <platform URL from Global Constraints>
board = nodemcu-32s
framework = arduino
lib_deps = fastled/FastLED@3.10.3
monitor_speed = 115200
```

- [ ] **Step 2: Sketch pin guard.** Replace `#define DATA_PIN 13  // Ribeiros` with
  `#ifndef DATA_PIN` / `#define DATA_PIN 13  // Ribeiros; override with -DDATA_PIN=N` / `#endif`.

- [ ] **Step 3: `.gitignore`** gets a `.pio/` line.

- [ ] **Step 4: Recipe** (after `flash`):

```just
# Build and upload a PlatformIO sketch from Arduino/; extra args are build flags, e.g. `just pio test_strips -DDATA_PIN=5`
pio sketch *flags:
    dir="Arduino/$1"; shift; PLATFORMIO_BUILD_FLAGS="$*" pio run -d "$dir" -t upload --upload-port {{port}}
```

- [ ] **Step 5: Compile**

Run: `pio run -d Arduino/calibrate_xmas_tree_binary`
Expected: `SUCCESS` (first run downloads the Xtensa toolchain and FastLED).
Then `git status --short` shows no `.pio` path.

- [ ] **Step 6: Recipe check with a stub `pio`** (scratch dir, not committed)

```bash
stub=$(mktemp -d); printf '#!/bin/sh\necho "FLAGS=[$PLATFORMIO_BUILD_FLAGS] ARGS=$*"\nexit ${STUB_RC:-0}\n' > $stub/pio; chmod +x $stub/pio
PATH=$stub:$PATH just pio calibrate_xmas_tree_binary
PATH=$stub:$PATH just port=/dev/ttyUSB1 pio test_strips -DDATA_PIN=5 -DNUM_LEDS=451
STUB_RC=3 PATH=$stub:$PATH just pio test_strips; echo "rc=$?"
```

Expected, in order:
`FLAGS=[] ARGS=run -d Arduino/calibrate_xmas_tree_binary -t upload --upload-port /dev/ttyUSB0`,
`FLAGS=[-DDATA_PIN=5 -DNUM_LEDS=451] ARGS=run -d Arduino/test_strips -t upload --upload-port /dev/ttyUSB1`,
then a just error and `rc` non-zero.

- [ ] **Step 7: Docs.** README Installation: the requirements line adds
  [PlatformIO](https://platformio.org/) for the calibration and test firmware (arduino-cli stays
  for `just flash`), and the code block gets `uv tool install platformio  # pio for \`just pio\``
  (or link the VS Code extension's `~/.platformio/penv/bin/pio` onto `PATH`). README step 1 becomes `just pio calibrate_xmas_tree_binary`; CLAUDE.md's
  `calibrate_xmas_tree_binary/` entry says it is a PlatformIO project (`src_dir = .`, flashed with
  `just pio`), pipeline step 1 likewise.

- [ ] **Step 8: Commit** `feat(firmware): PlatformIO build for the calibration sketch, just pio recipe`

### Task 2: `test_strips` firmware

**Files:**
- Create: `Arduino/test_strips/test_strips.ino`, `Arduino/test_strips/platformio.ini`
- Modify: `README.md` (test step before calibration step 1), `CLAUDE.md` (layout entry)

**Interfaces:**
- Consumes: `just pio` (Task 1), same `platformio.ini` shape (header comment names `test_strips`).

- [ ] **Step 1: `platformio.ini`**, same as Task 1 Step 1.

- [ ] **Step 2: `test_strips.ino`.** `#ifndef` defaults `DATA_PIN` 13 and `NUM_LEDS` 400;
  `static_assert(NUM_LEDS > 0, ...)`; `BLOCK` 50, `BLOCK_MS` 1000, `BRIGHTNESS` 255. Same
  `addLeds<WS2811, DATA_PIN, RGB>(...).setCorrection(TypicalLEDStrip)` as the calibration
  sketch. `Serial.begin(115200)`. Colors `{Red, Green, Blue, White}` with names. Loop: for pass
  color `c` and block `b` in `0..ceil(NUM_LEDS/BLOCK)-1`: clear all, light
  `[b*BLOCK, min(NUM_LEDS, (b+1)*BLOCK))`, `show()`, print
  `block 3: bulbs 150-199, red`, `delay(BLOCK_MS)`; after the last block advance `c` mod 4.

- [ ] **Step 3: Compile both configurations**

Run: `pio run -d Arduino/test_strips`
Then: `PLATFORMIO_BUILD_FLAGS="-DDATA_PIN=5 -DNUM_LEDS=451" pio run -d Arduino/test_strips`
Expected: `SUCCESS` both times. Then `PLATFORMIO_BUILD_FLAGS="-DNUM_LEDS=0" pio run -d Arduino/test_strips`
fails on the `static_assert`.

- [ ] **Step 4: Read-through of the loop for Review Focus items 2 and 3** (partial block only
  bulb 450, previous block cleared because every step clears all first; red follows white).

- [ ] **Step 5: Docs.** README: before recording, `just pio test_strips` and watch
  (`pio device monitor -d Arduino/test_strips`): each color pass lights 8 blocks; block 0 starts
  at the first bulb, the last ends at the last physical bulb, no bulb stays dark, white shows
  no yellowing at the far end of a block (50 bulbs lit, so this is not the calibration's all-on
  load); if the count is in doubt rerun with `-DNUM_LEDS=450` and block 8
  must light nothing. Other pins: `just pio test_strips -DDATA_PIN=N`. CLAUDE.md layout gets a
  `test_strips/` entry (PlatformIO, block walker for pin/count/fade).

- [ ] **Step 6: Python suite still passes**

Run: `.env/bin/pytest -q -m "not slow"` (after `just setup` in the worktree)
Expected: all pass.

- [ ] **Step 7: Commit** `feat(firmware): test_strips block walker for pin, bulb count and fading`
