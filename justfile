# "$@" / $1 in recipes keep argument quoting; paths are relative to the repo root
set positional-arguments

# ESP32 NodeMCU-32S; upload recipes take its serial port as the first argument (no default)
fqbn := "esp32:esp32:nodemcu-32s"
esp32_index := "https://espressif.github.io/arduino-esp32/package_esp32_index.json"
header := "Arduino/music_layered/coordinates.h"

default:
    @{{just_executable()}} --list

# Python venv with the calibration library (editable), dev/notebook/music extras and madmom (music tests, live portal, table export)
setup:
    python3 -m venv .env
    .env/bin/pip install --upgrade pip setuptools wheel
    .env/bin/pip install -e '.[notebook,dev,music]'
    # madmom installs from git only, without build isolation, at the commit model_data.h was exported with (music.MADMOM_COMMIT)
    .env/bin/pip install cython numpy
    .env/bin/pip install --no-build-isolation "madmom @ git+https://github.com/CPJKU/madmom@$(sed -n 's/^MADMOM_COMMIT = "\([0-9a-f]*\)"/\1/p' src/xmas_lights/music.py)"
    {{just_executable()}} _env-hash > .env/.setup-stamp

# What `just setup` installs from (pyproject.toml, the setup recipe, the madmom pin); setup stamps .env with it
_env-hash:
    @{ cat pyproject.toml; {{just_executable()}} --show setup; grep '^MADMOM_COMMIT' src/xmas_lights/music.py; } | sha256sum | cut -d' ' -f1

# Recipes that use .env depend on this: it runs `just setup` when .env is missing or its stamp is stale
_env:
    #!/usr/bin/env bash
    set -euo pipefail
    want=$({{just_executable()}} _env-hash)
    if [[ -x .env/bin/python && -f .env/.setup-stamp && "$(cat .env/.setup-stamp)" == "$want" ]]; then exit 0; fi
    echo "python env missing or stale (pyproject.toml, the setup recipe or the madmom pin changed): running just setup" >&2
    {{just_executable()}} setup

# ESP32 core and libraries for `just flash` (needs arduino-cli on PATH)
setup-arduino:
    arduino-cli core update-index --additional-urls {{esp32_index}}
    arduino-cli core install esp32:esp32 --additional-urls {{esp32_index}}
    arduino-cli lib install FastLED

# Synthetic walk-around video of a blinking tree; optional key=value args out, bulbs, seconds, orbit (defaults in tests/synth.py)
synth *args: _env
    .env/bin/python tests/synth.py "$@"

# Calibrate a video into <video-stem>_calib/; if the gates pass (or --force) it OVERWRITES the tracked header, synthetic videos too
calibrate video *flags: _env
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
      for d in Arduino/*/; do d=${d%/}; [[ -f $d/${d#Arduino/}.ino ]] || continue  # common/ holds shared headers
        if [[ -f $d/platformio.ini ]]; then echo "  ${d#Arduino/}"; else echo "  ${d#Arduino/} (legacy arduino-cli, no flags)"; fi
      done
      echo "flags: run \`just pio\` for the -D flags of the PlatformIO firmwares"
    }
    if [[ $# -eq 0 ]]; then usage; exit 0; fi
    if [[ -f "Arduino/${2-}/platformio.ini" ]]; then exec {{just_executable()}} pio "$@"; fi
    err() { { echo "error: $1"; usage; } >&2; exit 1; }
    if [[ $# -eq 1 ]]; then
      [[ -f "Arduino/$1/$1.ino" ]] && err "missing port (the port comes first)"
      err "missing firmware"
    fi
    [[ -n "$2" && -f "Arduino/$2/$2.ino" ]] || err "no firmware '$2'"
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
      echo "  (patterns_3d, patterns_layered, patterns_1d, music_3d, music_portal and music_layered need Arduino/common/credentials.h)"
      echo "flags:"
      echo "  -DLED_PIN=N         data GPIO (default 13)"
      echo "  -DLED_COUNT=N       bulb count (default 450); calibrate_blinker: 1-512, must match coordinates.h"
      echo "  -DLED_BRIGHTNESS=N  1-255, calibrate_blinker, strip_test, music_3d and music_portal (default 255), patterns_1d (default 128), music_layered (default 64)"
      echo "  -DFRONT_DEG=N       patterns_layered, music_layered: front, degrees CCW seen from above from bulb 0's side (default 0)"
      echo "  -DLED_GREEN=N, -DLED_RED=N  1-255, calibrate_blinker code colours (default 255)"
      echo "  -DMIC_SCK=N, -DMIC_WS=N, -DMIC_SD=N  music_3d, music_layered, mic_test: INMP441 microphone GPIOs (default 14, 27, 4)"
      echo "  -DMIC_SLOT_RIGHT    music_3d, music_layered, mic_test: capture the right I2S slot (level stuck near -120 dBFS with the mic wired)"
      echo "  -DMIC_TEST_FLOOR_DB=N, -DMIC_TEST_FULL_DB=N  mic_test: level (dBFS) for LED off / full (default -75, -30)"
      echo "  -DMIC_TEST_LED=N    mic_test: LED GPIO (default LED_BUILTIN, 2)"
      echo "  -DMIC_GAIN_DB=N     music_3d, music_layered: fixed microphone gain in dB (default: automatic gain)"
      echo "  -DSILENCE_DBFS=N    music_3d, music_portal, music_layered: no beats below this input level (default -60)"
      echo "  -DMUSIC_DEBUG=1     music_3d: audio and draw stats on serial once per second"
      echo "  -DMUSIC_FAKE_I2S_FAIL=N  music_3d, music_layered: the first N microphone inits fail (bring-up test)"
      echo "  -DSINRIC_STACK=N    music_layered: Sinric Pro task stack in bytes (default 8192)"
      echo "  -DNO_ALEXA          music_layered: build without Sinric Pro (diagnostic)"
      echo "  -DFAKE_SINRIC_FAIL  music_layered: skip the Sinric start and report it failed (bring-up test)"
      echo "  -DPOWER_LIMIT_MA=N  music_layered: FastLED 5 V power cap in mA (default: none)"
      echo "  -DBURST_GAIN=X      music_layered: explosions' brightness scale (default 1.0)"
      echo "  -DMIN_BURST_STRENGTH=X  music_layered: beats weaker than X (0..1) draw no explosion (default 0: off)"
      echo "  -DSONG_GAP_MS=N, -DSONG_END_MS=N, -DSONG_TEMPO_MS=N, -DSONG_MIN_MS=N, -DSONG_MAX_MS=N, -DSONG_TEMPO_PCT=N"
      echo "                      music_layered: song changes (defaults 2000, 8000, 4000, 20000, 240000, 8)"
      echo "  -DDRAW_PROFILE      music_layered: time patterns, crossfade pairs, bursts and compose at boot, then run"
      echo "  -DFORCE_PAIR=I,J    music_layered: the playlist alternates patterns I and J (fps check of a pair)"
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

# Flash the 3D patterns from the calibrated bulb positions (coordinates.h), with Alexa: `just lights-3d <port> [-D flags]`
lights-3d *args:
    #!/usr/bin/env bash
    if [[ $# -eq 0 ]]; then exec {{just_executable()}} pio; fi
    port="$1"; shift
    exec {{just_executable()}} pio "$port" patterns_3d "$@"

# Flash the layered 3D patterns (warm glow + rotating patterns), with Alexa: `just lights-layered <port> [-D flags]`
lights-layered *args:
    #!/usr/bin/env bash
    if [[ $# -eq 0 ]]; then exec {{just_executable()}} pio; fi
    port="$1"; shift
    exec {{just_executable()}} pio "$port" patterns_layered "$@"

# Flash the music-reactive show (INMP441 microphone, beat tracker, wave show), with Alexa: `just lights-music <port> [-D flags]`
lights-music *args:
    #!/usr/bin/env bash
    if [[ $# -eq 0 ]]; then exec {{just_executable()}} pio; fi
    port="$1"; shift
    exec {{just_executable()}} pio "$port" music_3d "$@"

# Microphone bench test (onboard LED follows the mic level; no WiFi, no strip): `just mic-test <port> [-D flags]`
mic-test *args:
    #!/usr/bin/env bash
    if [[ $# -eq 0 ]]; then exec {{just_executable()}} pio; fi
    port="$1"; shift
    exec {{just_executable()}} pio "$port" mic_test "$@"

# Flash the ESP32 portal (a phone's browser streams its mic over WiFi to the board; no I2S microphone, no Alexa): `just lights-portal <port> [-D flags]`
lights-portal *args:
    #!/usr/bin/env bash
    if [[ $# -eq 0 ]]; then exec {{just_executable()}} pio; fi
    port="$1"; shift
    exec {{just_executable()}} pio "$port" music_portal "$@"

# Flash the layered playlist with Alexa, reacting to the tree's INMP441 mic; monitor page at http://<board ip>/: `just lights-music-layered <port> [-D flags]`
lights-music-layered *args:
    #!/usr/bin/env bash
    if [[ $# -eq 0 ]]; then exec {{just_executable()}} pio; fi
    port="$1"; shift
    exec {{just_executable()}} pio "$port" music_layered "$@"

# Live portal: a phone or laptop mic drives the simulated tree in the browser (music_layered's draw loop, its own C++ on the PC, or the music_3d wave show).
# Record / Play on the page: recordings in ~/.local/share/xmas-lights/recordings, played back through the same pipeline for repeatable tests.
# `just live-portal up [port]` starts it in the background (https on the tailnet, browsers open the mic only on https), `down` stops it. `up` runs `just setup` first if .env is missing or stale.
live-portal action="up" port="8767":
    #!/usr/bin/env bash
    set -euo pipefail
    d=spikes/music_beat; run=$d/.portal; mkdir -p "$run"
    alive() { [[ -s $run/pid ]] && kill -0 "$(cat $run/pid)" 2>/dev/null; }
    [[ "{{action}}" == up ]] && {{just_executable()}} _env
    host=$(tailscale status --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["Self"]["DNSName"].rstrip("."))')
    case "{{action}}" in
      up)
        if alive; then echo "already up (pid $(cat $run/pid)): https://$host:$(cat $run/port)/"; exit 0; fi
        : > "$run/log"  # clear the previous run's "serving on" before waiting for this one
        mkdir -p "$d/certs"
        [[ -s "$d/certs/cert.pem" ]] && openssl x509 -checkend 86400 -noout -in "$d/certs/cert.pem" >/dev/null \
          || tailscale cert --cert-file "$d/certs/cert.pem" --key-file "$d/certs/key.pem" "$host"
        (cd "$d"; setsid nohup ../../.env/bin/python -u live_server.py --cert certs/cert.pem --key certs/key.pem \
          --host "$(tailscale ip -4)" --port {{port}} > .portal/log 2>&1 < /dev/null & echo $! > .portal/pid)
        echo {{port}} > "$run/port"
        for _ in $(seq 60); do
          grep -q "serving on" "$run/log" && { echo "up (pid $(cat $run/pid)): https://$host:{{port}}/"; exit 0; }
          alive || { echo "failed to start:" >&2; cat "$run/log" >&2; exit 1; }
          sleep 0.5
        done
        echo "not answering after 30 s; log: $run/log" >&2; exit 1 ;;
      down)
        if ! alive; then echo "not running"; rm -f "$run/pid"; exit 0; fi
        pid=$(cat "$run/pid"); kill "$pid"
        for _ in $(seq 20); do kill -0 "$pid" 2>/dev/null || { rm -f "$run/pid"; echo "down"; exit 0; }; sleep 0.25; done
        kill -9 "$pid"; rm -f "$run/pid"; echo "down (killed)" ;;
      *) echo "usage: just live-portal [up|down] [port]" >&2; exit 2 ;;
    esac

# Board relay: music_layered's UDP telemetry (port 5140) -> ~/.local/share/xmas-lights/board-log/{events,status}.txt.
# `just board-relay install` writes and starts a systemd user service (survives reboots: the user lingers) that runs
# this checkout's .env; `up`, `down`, `status`, `tail` (both files). Reinstall from the main checkout after a merge.
# The firewall must let the board in once: sudo ufw allow from 192.168.1.0/24 to any port 5140 proto udp
board-relay action="status":
    #!/usr/bin/env bash
    set -euo pipefail
    unit=xmas-board-relay.service; logs=~/.local/share/xmas-lights/board-log
    case "{{action}}" in
      install)
        [[ -x .env/bin/xmas-board-relay ]] || .env/bin/pip install -e . --no-deps -q
        mkdir -p ~/.config/systemd/user
        printf '%s\n' "[Unit]" "Description=xmas-lights board telemetry relay (UDP 5140)" "After=network-online.target" "" \
          "[Service]" "ExecStart=$PWD/.env/bin/xmas-board-relay" "Restart=always" "RestartSec=5" "" \
          "[Install]" "WantedBy=default.target" > ~/.config/systemd/user/$unit
        systemctl --user daemon-reload
        systemctl --user enable --now $unit
        systemctl --user restart $unit
        systemctl --user --no-pager status $unit | head -5 ;;
      up) systemctl --user start $unit ;;
      down) systemctl --user stop $unit ;;
      status) systemctl --user --no-pager status $unit | head -8 ;;
      tail) touch $logs/events.txt $logs/status.txt; exec tail -F $logs/events.txt $logs/status.txt ;;
      *) echo "usage: just board-relay [install|up|down|status|tail]" >&2; exit 2 ;;
    esac

# Render a pattern or the whole playlist (default, 40 s) on the PC into build/preview_<name>.mp4: `just preview [pattern|playlist] [seconds] [--out P] [--fps N] [--front-deg D] [--orbit]`
preview *args: _env
    .env/bin/python -m xmas_lights.firmware_preview "$@"

# Flash the calibration-free patterns (twinkle, rainbow, red/green, candy cane), with Alexa: `just lights-1d <port> [-D flags]`
lights-1d *args:
    #!/usr/bin/env bash
    if [[ $# -eq 0 ]]; then exec {{just_executable()}} pio; fi
    port="$1"; shift
    exec {{just_executable()}} pio "$port" patterns_1d "$@"

# All tests (the real-SfM one is slow, ~13 min); pass pytest args, e.g. `just test -m "not slow"`
test *args: _env
    .env/bin/pytest -q "$@"
