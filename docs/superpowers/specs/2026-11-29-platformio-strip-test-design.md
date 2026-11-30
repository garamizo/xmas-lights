# PlatformIO build for the calibration firmware, plus a strip test firmware

Small change: short design.

## Intent

- Build and flash the moving-camera calibration firmware (`Arduino/calibrate_xmas_tree_binary/`)
  with PlatformIO, the toolchain already installed here and used by ~/inkboard. arduino-cli is
  not installed. Production (`xmas_light_alexa`) and the other legacy sketches stay on
  arduino-cli and `just flash`.
- A new test firmware that checks the hardware before a calibration run: the data GPIO is
  right, the bulb count is right (all 50-bulb strips accounted for), and the color does not
  fade along the strip.

## Goals / non-goals

- Goal: `just pio calibrate_xmas_tree_binary` and `just pio test_strips` build and upload.
- Goal: data pin and (test firmware) bulb count can be changed at build time, no code edit.
- Non-goal: porting `xmas_light_alexa`, `pulsing`, `test_blink`, `calibrate_xmas_tree_colorCode`.
- Anti-goal: moving `code_table.h`. `cli.py:37`, `tests/test_blinkcode.py:7`,
  `tests/test_export.py:28` and `tests/test_cli.py:21` find it at
  `Arduino/calibrate_xmas_tree_binary/code_table.h`.

## Approaches

1. **A `platformio.ini` in each sketch folder with `src_dir = .`** (picked). Files stay put,
   each folder opens in VS Code as a normal PlatformIO project. Cost: ~6 config lines repeated
   in two files.
2. One repo-level `platformio.ini`, sketch chosen by `PLATFORMIO_SRC_DIR` from just. One copy of
   the settings, but the VS Code PlatformIO buttons cannot pick the sketch.
3. Standard PlatformIO layout (`src/main.cpp`, `include/`). Moves `code_table.h`, so CLI,
   tests, README and CLAUDE.md change. Churn for nothing.

## Design

- `Arduino/calibrate_xmas_tree_binary/platformio.ini` and `Arduino/test_strips/platformio.ini`:
  `src_dir = .`, `board = nodemcu-32s`, `framework = arduino`, `lib_deps = fastled/FastLED`
  (pinned to the version the first build is tested with), `monitor_speed = 115200`. Platform:
  the same pinned pioarduino release URL as ~/inkboard (Arduino-ESP32 3.3.x). The cache holds
  only the RISC-V toolchain, so the first classic-ESP32 build downloads the Xtensa one. The
  `.ino` stays an `.ino`, so arduino-cli can still compile the folder.
- Sketches guard `LED_PIN` (default 13, the production pin) with `#ifndef`, and the test
  firmware does the same for `LED_COUNT` (default 400, `static_assert(LED_COUNT > 0)`). The calibration firmware's `NUM_LEDS`
  stays in the generated `code_table.h`; to change it, regenerate the table.
  (Not `DATA_PIN` / `NUM_LEDS`: build flags reach FastLED too, which uses `DATA_PIN` as a
  template parameter and defines `NUM_LEDS` itself.)
- `just pio sketch *flags`: `pio run -d Arduino/<sketch> -t upload --upload-port {{port}}`, extra
  args passed as build flags (`PLATFORMIO_BUILD_FLAGS`, which appends to `build_flags`; take
  `$1`, `shift`, then `$*`, in one shell line), e.g.
  `just pio test_strips -DLED_PIN=5 -DLED_COUNT=450`.
- `.gitignore`: `.pio/` (PlatformIO build dir inside each sketch folder).
- `Arduino/test_strips/test_strips.ino`: all bulbs off except block `b` (bulbs `50b..50b+49`),
  lit for 1 s at full brightness in the pass color; then the next block. After the last block,
  start again at block 0 with the next color. Colors cycle red, green, blue, white (white shows
  voltage-drop fading best). A partial last block (`LED_COUNT` not a multiple of 50) lights only
  the bulbs that exist. Each step prints `block 3: bulbs 150-199, red` on serial.
- README calibration step 1 and CLAUDE.md layout: `just pio calibrate_xmas_tree_binary`, the new
  sketch, and the test-before-calibration step.

## Verification

- `pio run` (compile only) of both sketches with default flags, and of the test firmware with
  `-DLED_PIN=5 -DLED_COUNT=451` (partial last block).
- The `just pio` recipe with a stub `pio` first on `PATH` that echoes its args and env: zero
  and two flags give the right `-d`, port and `PLATFORMIO_BUILD_FLAGS`; a failing `pio` fails
  the recipe.
- `.env/bin/pytest -q -m "not slow"` still passes (code table untouched).
- On the tree (user): flash `test_strips`, watch 8 blocks per color. The firmware only walks
  the configured range, so the check is physical: block 0 starts at the first bulb, the last
  block ends at the last physical bulb, and no bulb is never lit. If the count is in doubt,
  rerun with `-DLED_COUNT=450`: block 8 must light nothing.

## Left to the builder

- FastLED version pin and the exact pioarduino URL (copy inkboard's).
