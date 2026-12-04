# "$@" / $1 in recipes keep argument quoting; paths are relative to the repo root
set positional-arguments

# ESP32 NodeMCU-32S; upload recipes take its serial port as the first argument (no default)
fqbn := "esp32:esp32:nodemcu-32s"
esp32_index := "https://espressif.github.io/arduino-esp32/package_esp32_index.json"
header := "Arduino/xmas_light_alexa/coordinates.h"

default:
    @{{just_executable()}} --list

# Python venv with the calibration library (editable) and dev/notebook extras
setup:
    python3 -m venv .env
    .env/bin/pip install --upgrade pip setuptools wheel
    .env/bin/pip install -e '.[notebook,dev]'

# ESP32 core and libraries for `just flash` (needs arduino-cli on PATH)
setup-arduino:
    arduino-cli core update-index --additional-urls {{esp32_index}}
    arduino-cli core install esp32:esp32 --additional-urls {{esp32_index}}
    arduino-cli lib install FastLED

# Synthetic walk-around video of a blinking tree; optional key=value args out, bulbs, seconds, orbit (defaults in tests/synth.py)
synth *args:
    .env/bin/python tests/synth.py "$@"

# Calibrate a video into <video-stem>_calib/; if the gates pass (or --force) it OVERWRITES the tracked header, synthetic videos too
calibrate video *flags:
    .env/bin/xmas-calibrate --header {{header}} "$@"

# Upload any firmware in Arduino/: `just flash <port> <sketch> [-D flags]`; alone it lists ports and firmwares. PlatformIO sketches go through `just pio`, legacy ones through arduino-cli
flash *args:
    #!/usr/bin/env bash
    set -euo pipefail
    usage() {
      echo "usage: just flash <port> <sketch> [flags]"
      echo "ports:"
      shopt -s nullglob; ports=(/dev/ttyUSB* /dev/ttyACM*)
      if (( ${#ports[@]} )); then printf '  %s\n' "${ports[@]}"; else echo "  none found (board plugged in?)"; fi
      echo "firmwares:"
      for d in Arduino/*/; do d=${d%/}
        if [[ -f $d/platformio.ini ]]; then echo "  ${d#Arduino/}"; else echo "  ${d#Arduino/} (legacy arduino-cli, no flags)"; fi
      done
      echo "flags: run \`just pio\` for the -D flags of the PlatformIO firmwares"
    }
    if [[ $# -eq 0 ]]; then usage; exit 0; fi
    if [[ -f "Arduino/${2-}/platformio.ini" ]]; then exec {{just_executable()}} pio "$@"; fi
    err() { { echo "error: $1"; usage; } >&2; exit 1; }
    if [[ $# -eq 1 ]]; then
      [[ -d "Arduino/$1" ]] && err "missing port (the port comes first)"
      err "missing firmware"
    fi
    [[ -n "$2" && -d "Arduino/$2" ]] || err "no firmware '$2'"
    [[ $# -eq 2 ]] || err "legacy firmware '$2' takes no flags"
    [[ -c "$1" ]] || err "no serial port '$1' (board unplugged? the port comes first)"
    arduino-cli compile --upload -b {{fqbn}} -p "$1" "Arduino/$2"

# Build and upload a PlatformIO sketch: `just pio <port> <sketch> [-D flags]`; alone it lists ports, sketches and flags
pio *args:
    #!/usr/bin/env bash
    set -euo pipefail
    usage() {
      echo "usage: just pio <port> <sketch> [flags]"
      echo "ports:"
      shopt -s nullglob; ports=(/dev/ttyUSB* /dev/ttyACM*)
      if (( ${#ports[@]} )); then printf '  %s\n' "${ports[@]}"; else echo "  none found (board plugged in?)"; fi
      echo "sketches:"
      for f in Arduino/*/platformio.ini; do f=${f%/platformio.ini}; echo "  ${f#Arduino/}"; done
      echo "  (xmas_light_alexa and blink_patterns need Arduino/xmas_light_alexa/credentials.h)"
      echo "flags:"
      echo "  -DLED_PIN=N         data GPIO (default 13)"
      echo "  -DLED_COUNT=N       bulb count (default 450); calibrate_xmas_tree_binary: 1-512, must match coordinates.h"
      echo "  -DLED_BRIGHTNESS=N  1-255, calibrate_xmas_tree_binary and test_strips (default 255), blink_patterns (default 128)"
      echo "  -DLED_GREEN=N, -DLED_RED=N  1-255, calibrate_xmas_tree_binary code colours (default 255)"
    }
    if [[ $# -eq 0 ]]; then usage; exit 0; fi
    port="$1"; sketch="${2-}"; shift; shift || true
    if [[ ! -c "$port" ]]; then
      { echo "error: no serial port '$port' (board unplugged? the port comes first)"; usage; } >&2; exit 1
    fi
    if [[ ! -f "Arduino/$sketch/platformio.ini" ]]; then
      msg="no PlatformIO sketch '$sketch'"; [[ -n "$sketch" ]] || msg="missing sketch"
      { echo "error: $msg"; usage; } >&2; exit 1
    fi
    PLATFORMIO_BUILD_FLAGS="$*" pio run -d "Arduino/$sketch" -t upload --upload-port "$port"

# Flash the calibration-free patterns (twinkle, rainbow, red/green, candy cane): `just blink <port> [-D flags]`
blink *args:
    #!/usr/bin/env bash
    if [[ $# -eq 0 ]]; then exec {{just_executable()}} pio; fi
    port="$1"; shift
    exec {{just_executable()}} pio "$port" blink_patterns "$@"

# All tests (the real-SfM one is slow, ~13 min); pass pytest args, e.g. `just test -m "not slow"`
test *args:
    .env/bin/pytest -q "$@"
