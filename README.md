# xmas-lights

A Christmas tree whose lights dance to the music in the room. A camera calibration recovers the 3D position of
every bulb, so the patterns can depend on space; a microphone on the tree's ESP32 feeds a beat tracker, so beats
burst out of the patterns and each song gets its own pattern.

https://github.com/user-attachments/assets/9967f27d-aed0-44bf-9881-30e30d4235c8

## What is here

- `Arduino/music_layered`: the tree's firmware: layered 3D patterns, beat explosions, Alexa, a monitor page
  ([firmware](docs/firmware.md)).
- `Arduino/calibrate_blinker` and `src/xmas_lights/`: the calibration: the bulbs blink their numbers, one
  walk-around video gives their 3D positions ([calibration](docs/calibration.md)).
- PC tools: render the patterns to a video, or run the whole show in a browser from a phone's or laptop's
  microphone, to try new patterns and audio processing without the tree ([PC tools](docs/pc-tools.md)).
- `Arduino/strip_test` and `Arduino/mic_test`: bench tests ([hardware](docs/hardware.md)).

Hardware: an ESP32 NodeMCU-32S, 450 WS2811 bulbs (data on GPIO 13) and an INMP441 I2S microphone; wiring and
power in [docs/hardware.md](docs/hardware.md).

## Quick start

Needs Linux, Python 3, [just](https://github.com/casey/just) and [PlatformIO](https://platformio.org/).

```
git clone https://github.com/garamizo/xmas-lights.git
cd xmas-lights
just setup                  # .env venv: the library, dev/music extras, madmom at the pinned commit
uv tool install platformio  # `pio`
just test -m "not slow"     # quick check
```

`just` lists every recipe; `just pio` lists the serial ports, the sketches and every build flag. Copy
`Arduino/common/credentials.example.h` to `credentials.h` in the same folder (gitignored) and fill in the WiFi
and Sinric Pro (Alexa) keys.

1. `just pio /dev/ttyUSB0 calibrate_blinker`, then record one walk-around video of the lit tree.
2. `just calibrate video.mp4` writes `Arduino/music_layered/coordinates.h` when the quality checks pass.
3. `just lights-music-layered /dev/ttyUSB0` flashes the tree's firmware; `http://<board ip>/` shows what it hears.

The calibration walk-around, 8x speed:

https://github.com/user-attachments/assets/fcc6ea52-cfbc-48d6-8321-9e4f76f3b8be

## Licence

The beat tracker uses [madmom](https://github.com/CPJKU/madmom)'s models, which are CC BY-NC-SA 4.0: the firmware
(`Arduino/music_layered/model_data.h`) may be used, shared and adapted for non-commercial purposes only, with
attribution (madmom, CPJKU) and under the same licence. Details in [docs/firmware.md](docs/firmware.md).
