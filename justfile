# "$@" / $1 in recipes keep argument quoting; paths are relative to the repo root
set positional-arguments

# ESP32 NodeMCU-32S on its USB serial port; override with `just port=/dev/ttyUSB1 flash`
fqbn := "esp32:esp32:nodemcu-32s"
port := "/dev/ttyUSB0"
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
    arduino-cli lib install FastLED SinricPro

# Render a synthetic walk-around video of a blinking tree (known geometry, see tests/synth.py)
synth out="data/synth/tree.mp4" bulbs="400" seconds="40" orbit="360":
    .env/bin/python tests/synth.py "$@"

# Calibrate a video: writes <video-stem>_calib/ (report, results) and, when the quality gates
# pass (or with --force), overwrites the tracked header, synthetic videos included
calibrate video *flags:
    .env/bin/xmas-calibrate --header {{header}} "$@"

# Compile and upload a sketch from Arduino/ (default: production firmware, needs credentials.h)
flash sketch="xmas_light_alexa":
    arduino-cli compile --upload -b {{fqbn}} -p {{port}} "Arduino/$1"

# All tests (the real-SfM one is slow, ~13 min); pass pytest args, e.g. `just test -m "not slow"`
test *args:
    .env/bin/pytest -q "$@"
