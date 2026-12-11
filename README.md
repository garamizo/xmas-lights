# xmas-lights

A Christmas tree whose lights dance to the music in the room. A camera calibration recovers the 3D position of
every bulb, so the patterns can depend on space; a microphone on the tree's ESP32 feeds a beat tracker, so beats
burst out of the patterns and each song gets its own pattern.

<!-- VIDEO: user-attachments URL goes here (drag media/tree.mp4 into a comment box on github.com, copy the URL) -->
[Watch the tree (with sound)](media/tree.mp4)

What is here:

- `Arduino/music_layered`: the tree's firmware (layered 3D patterns, beat explosions, Alexa, a monitor page).
- `Arduino/calibrate_blinker` and `src/xmas_lights/`: the calibration (blinking bulbs, one walk-around video,
  `just calibrate`).
- PC tools: `just preview` renders the patterns to a video, `just live-portal` runs the whole show in a browser
  from a phone's or laptop's microphone, `just board-relay` keeps the board's telemetry.
- Bench tests: `Arduino/strip_test` and `Arduino/mic_test`.

## Hardware

- ESP32 NodeMCU-32S.
- 450 WS2811 bulbs: 9 strings of 50, data on GPIO 13.
- Power supply for the strings, with power injected every 2 strings (directly from the supply) to avoid voltage
  drop along the daisy chain; otherwise colours shift (the colours that need more voltage suffer most). The
  ESP32, the strings and the supply share one ground. A 220 uF capacitor across the board's VIN and GND
  helps against brownouts. On this tree's supply the firmware runs at brightness 64 of 255 (255 browns out).
- Mind the data direction when connecting the strings: the board drives the input end.
- An INMP441 I2S MEMS microphone, facing the room, away from the LED power supply:

| INMP441 | ESP32 |
| ------- | ----- |
| VDD | 3.3 V |
| GND | GND |
| L/R | GND (left channel) |
| SCK | GPIO 14 |
| WS | GPIO 27 |
| SD | GPIO 4 |

The firmware enables the ESP32's pull-down on SD, so a loose data wire reads silence. Other pins:
`-DMIC_SCK=N`, `-DMIC_WS=N`, `-DMIC_SD=N` (defaults in `Arduino/common/mic_pins.h`).

## Setup

Needs Linux, Python 3, [just](https://github.com/casey/just) and [PlatformIO](https://platformio.org/).

```
git clone https://github.com/garamizo/xmas-lights.git
cd xmas-lights
just setup              # .env venv: the library (editable), dev/music extras, madmom at the pinned commit
uv tool install platformio  # `pio` (or put the VS Code extension's ~/.platformio/penv/bin/pio on PATH)
just test -m "not slow" # quick check; plain `just test` adds the real-SfM test
```

`just` alone lists every recipe. Recipes run from the repository root, so give paths relative to it (or
absolute).

Firmware: `just pio <port> <sketch> [-D flags]` builds and uploads any sketch in `Arduino/` (`just flash` is the
same); `just pio` alone lists the serial ports, the sketches and every flag. The port always comes first; find
it with `ls /dev/ttyUSB* /dev/ttyACM*` or `pio device list` (often `/dev/ttyUSB0`).

The tree firmware needs WiFi and Sinric Pro (Alexa) credentials: get the device's keys on the Sinric Pro
website, copy `Arduino/common/credentials.example.h` to `credentials.h` in the same folder (gitignored) and fill
in `WIFI_SSID`, `WIFI_PASS`, `APP_KEY`, `APP_SECRET` and `LIGHT_ID`.

## Calibration

1. Check the strings with `just pio /dev/ttyUSB0 strip_test` (see "Bench tests").
2. `just pio /dev/ttyUSB0 calibrate_blinker`: every bulb always lit, green = 1, red = 0, 100 ms slots, a
   24-slot word per bulb. `-DLED_PIN=N` for another data pin (default 13).
3. Record one walk-around video of the lit tree (guide below).
4. `just calibrate video.mp4` (add `--force` to write the header despite failed gates).

`just calibrate` writes `<video-stem>_calib/` next to the video: `report.png`, `results.json`, `results.npz`,
`coordinates_snippet.h`, `keyframes/`, `sfm/`. Check `report.png`. It replaces
`Arduino/music_layered/coordinates.h` only when every quality gate passes, or with `--force` (>= 70 % of bulbs
reconstructed (gap fill interpolates the rest), median reprojection error < 2 px at 1080p-equivalent,
>= 270 deg angular coverage, strand continuity). The header's `NUM_LEDS` must equal `LED_COUNT` in
`Arduino/calibrate_blinker/calibrate_blinker.ino` (default 450). Exit codes: 0 ok; 2 quality gate failed
(header untouched, snippet still written); 1 error.

To try the calibration without touching the header, call the CLI directly without `--header`:
`.env/bin/xmas-calibrate video.mp4`.

More bulbs (up to 512): set that `LED_COUNT` and `NUM_LEDS` in `Arduino/music_layered/coordinates.h` to the same
number, then reflash. The blinker computes each bulb's word itself (`blinkcode.h`, the C++ twin of
`src/xmas_lights/blinkcode.py`; a test checks they agree).

### Recording guide

<!-- VIDEO: user-attachments URL for media/calibration.mp4 goes here -->
[The calibration walk-around, 8x speed](media/calibration.mp4)

The room can be dark: camera poses come from the bulbs alone. Expose so the bulb cores keep their colour (green
and red, not clipped white); the detector finds bulbs by hue, so overexposed white cores are only found by their
coloured rim. Hold the phone upright at 1.5-2.5 m and keep the whole tree in frame. Walk slowly, about 60-90 s
per lap, one full lap, ideally a second lap at a different height. Video stabilization off, focus locked.

Camera settings that worked (manual / pro video mode; the detector's colour thresholds were tuned on this
recording, `tree_calib_450.mp4`, the clip above):

| Setting | Value |
|---|---|
| ISO | 200 |
| Shutter speed | 1/600 s |
| White balance | 4000 K |
| Frame rate | 60 fps |
| Resolution | 1080p |
| Zoom | 0.6x (ultra-wide) |

Avoid mirrors or glass doors facing the tree. If lit bulbs bloom into each other or light up nearby ornaments,
flash at lower brightness, e.g. `just pio /dev/ttyUSB0 calibrate_blinker -DLED_BRIGHTNESS=96` (1-255, default
255); too dim and far bulbs drop below the detector's brightness floor. `-DLED_GREEN=N` and `-DLED_RED=N` (1-255,
default 255) set the two code colours, so they look about equally bright on camera. Every bulb is lit on one
channel all the time: the supply must carry that load continuously at the chosen brightness.

### How the calibration works

Code: `src/xmas_lights/` (`track_decode.py`, `blinkcode.py`, `sfm_triangulate.py`, `export.py`, `cli.py`).

**A) Identifying bulbs (correspondence).** Every bulb repeats a 24-slot word of 100 ms slots, each slot green (1)
or red (0): a 4-slot preamble, then its 9-bit index and a parity bit, Manchester coded (1 = green-red,
0 = red-green), so each bit has one green slot. Bulbs are always lit, so the tracker never loses them in a dark
slot. The video pass detects green or red bulbs in each frame, tracks them while the camera moves, reads each
bulb's colour from its own pixels at the slot rate (bulbs are found by hue, saturation and brightness: green and
red masks, closed, as blobs) and decodes the word, so each track carries a bulb index. The slot value is a
colour, not a brightness, so distance and exposure do not change it. Tracking predicts each bulb from the motion
of its neighbours in the current frame, which follows handheld shake, and a detection between two tracks goes to
the clearly closer one. A slot the bulb was not detected in can still be read: preamble slots are known, and
each data bit is sent twice, so one slot of a bit is enough.

**B) Camera poses (Structure-from-Motion).** Sharp keyframes from the walk-around go through pycolmap SfM with
the bulbs as the only features: keypoints are the tracked bulb centroids, a match is the same decoded ID (or the
same undecoded track) in two keyframes. COLMAP recovers the camera pose of each keyframe and shared intrinsics
(focal length, one radial distortion term), bundle-adjusting poses and bulbs together. No room texture is
needed.

**C) Bulb positions (triangulation).** Each decoded bulb is triangulated from its image positions in the
keyframes with known poses, with outlier rejection. Bulbs seen too little are left out and gap-filled along the
strand.

**D) Reorienting the tree.** The patterns use the 3D position (x, y, z) of the bulbs, with z pointing up and the
origin at the base of the tree. Up is the normal of the plane the camera orbited in, signed by the cameras' up
direction; the lowest bulbs sit at z = 0, the median bulb position at x = y = 0, bulb 0 on +x, and the height is
scaled to 100 units so values fit in `int8_t`.

## The tree firmware (music_layered)

`just lights-music-layered /dev/ttyUSB0 [-D flags]` flashes `Arduino/music_layered`. It needs the calibrated
`coordinates.h` and `Arduino/common/credentials.h`.

- A warm glow plus a playlist of layered 3D patterns, crossfading every 30 s while the room is quiet.
- With music, the tree's microphone feeds a beat tracker on the board: beats burst out of the pattern as
  explosions, the pattern holds while a song plays and changes between songs (a gap in the music, a tempo jump,
  or 4 minutes at most).
- Alexa (Sinric Pro) turns it on and off and sets the brightness (Alexa's 100 % = `-DLED_BRIGHTNESS`, default
  64). At boot the tree stays dark until Alexa's stored on/off state arrives (on after 5 s without one, or after
  60 s offline), then ramps up over 3 s.
- `http://<board ip>/` (the address is printed at boot) is a read-only monitor: microphone level, tracker meters
  (activation trace, beat confidence, tempo), the show and the board's numbers; two viewers at once (a third is
  refused). `/log` lists the last 16 boots (reset reason, how far each got, uptime).
- The front of the tree (where the flat patterns face) is the side where bulb 0 is, turned by `FRONT_DEG`
  degrees (`music_layered.ino`, default 0, or `-DFRONT_DEG=N`).

`just pio` lists every flag; the ones most likely needed: `-DLED_PIN=N`, `-DLED_BRIGHTNESS=N`,
`-DMIC_SLOT_RIGHT` (if the microphone level stays near -120 dBFS with the mic wired, or L/R is tied to 3.3 V),
`-DMIC_GAIN_DB=N` (a fixed gain instead of the automatic one), `-DSILENCE_DBFS=N` (no beats below this level,
default -60), `-DMIN_BURST_STRENGTH=X` (weaker beats draw no explosion), `-DPATTERN_SPEED=N` (percent, default
50). Board checks: `docs/music_layered_board_test.md`.

It uses the `min_spiffs` partition table (1.875 MB app slots), so flashing it repartitions the board. Flash runs
at 80 MHz in DIO mode, since the tracker reads its tables from flash every hop.

**Beat tracking** is "madmom lite": one of [madmom](https://github.com/CPJKU/madmom)'s online beat networks
(network 7 of `beats_lstm`, weights rounded to 8 bits) and its online DBN beat tracker, ported to C++
(`Arduino/music_layered/beat_tracker.cpp`) at 22 kHz; host tests compare every stage with madmom.

**Licence:** madmom's models are CC BY-NC-SA 4.0. The weights and tables in `Arduino/music_layered/model_data.h`
derive from them, so this firmware may be used, shared and adapted for non-commercial purposes only, with
attribution (madmom, CPJKU) and under the same licence.

**Regenerating the tables** (only after changing the exporter). madmom installs from git only, pinned to the
commit recorded in `model_data.h` (`music.MADMOM_COMMIT`); `just setup` installs it. By hand:

```
.env/bin/pip install cython setuptools numpy
.env/bin/pip install --no-build-isolation \
  "madmom @ git+https://github.com/CPJKU/madmom@27f032e8947204902c675e5e341a3faf5dc86dae"
.env/bin/xmas-music-export --header Arduino/music_layered/model_data.h --golden tests/data/music_golden.npz
```

`--golden` also runs the spike's reference code in `spikes/music_beat/` (the live portal and `beatlab.py`). The
output is deterministic: `test_regenerates_byte_for_byte` (skipped without madmom at the pinned commit) checks
it.

### Board telemetry

`music_layered` sends a status line every 10 s (WiFi signal, free memory, frame rate, Alexa state, pattern,
microphone) and an event line whenever something happens (boot and its reset reason, the dark-boot decision,
Alexa commands, Sinric and WiFi connects and drops, microphone init failures and restarts, music, pattern
changes) over UDP to the home PC. A relay there dates them and appends them to
`~/.local/share/xmas-lights/board-log/status.txt` and `events.txt`, with its own `relay silent` / `relay heard`
lines when the board goes quiet.

```bash
just board-relay install     # systemd user service; survives reboots (reinstall from the main checkout after a merge)
just board-relay tail        # follow both files
sudo ufw allow from 192.168.1.0/24 to any port 5140 proto udp   # once, so the board's lines get in
```

The board sends to `192.168.1.131` (`-DLOG_HOST`); a DHCP reservation for the PC keeps that address.

## PC tools

The PC builds of the firmware need the FastLED source once: `pio pkg install -d Arduino/music_layered`.

**Preview.** `just preview` renders the playlist on the PC to `build/preview_playlist.mp4` (`just preview fire
10`: one pattern for 10 s; `just preview playlist 400`: the whole show; `--front-deg D`, `--orbit`).

**Live portal** (no board needed): `just live-portal up` (and `just live-portal down` to stop it; an optional
port follows, default 8767) serves a page on the tailnet where a phone's or laptop's microphone drives a
simulated tree in the browser. It runs the same beat pipeline in Python (`spikes/music_beat/live_server.py` and
`live.html`; the C++ is tested against it) and shows the beat confidence (contrast, regularity, strength) and
the mode (beats, calm, quiet, stopped), so you can try music, speech and silence, new patterns and new audio
processing before flashing. Its "layered" show is music_layered's own C++ draw loop, compiled for the PC
(`Arduino/music_layered/host/live_frames.cpp`, with a pattern-speed slider); the page draws the Python "wave"
show until that build is ready or if it fails. Record saves the microphone on the server
(`~/.local/share/xmas-lights/recordings`) and Play replays a recording or one of the sample songs through the
same pipeline. It needs madmom and soxr (`just setup` installs both) and a `tailscale cert` for https, which the
recipe fetches into the gitignored `spikes/music_beat/certs/` (on some machines `tailscale cert` needs `sudo` or
`sudo tailscale set --operator=$USER` once). Open the printed `https://<machine>.ts.net:8767/` URL and allow the
microphone.

**Synthetic video.** `just synth` renders a walk-around video of a blinking tree with known geometry
(`data/synth/tree.mp4`). Override any of `out=`, `bulbs=`, `seconds=`, `orbit=` (degrees), e.g.
`just synth seconds=60 orbit=270`. It renders the bulbs in the code colours (green = 1, red = 0) as clipped
white cores with a coloured glow: the detector finds them by that rim, the harder case than a real video exposed
per the recording guide. Calibrate it with the CLI above, since `just calibrate` would overwrite the real header.
Without `--header` the CLI assumes 450 bulbs, so other `bulbs=` counts always fail the reconstructed gate.

## Bench tests

**Strip test.** `just pio /dev/ttyUSB0 strip_test` lights one 50-bulb block at a time for 1 s (all other bulbs
off), then the next block; every pass through the blocks uses the next colour (red, green, blue, white). Watch
the serial log with `pio device monitor -d Arduino/strip_test` (`block 3: bulbs 150-199, red`).

- Data pin: nothing lights on a wrong pin. Try another with `-DLED_PIN=5` (default 13); a pin that cannot drive
  LEDs (e.g. input-only GPIO 34-39) fails the build.
- Bulb count: the firmware only walks the bulbs it is built for (default 450, 9 blocks), so check it on the
  tree: block 0 starts at the first bulb, the last block ends at the last physical bulb, and no bulb stays dark.
  If in doubt, rerun with `-DLED_COUNT=500`: block 9 must light nothing.
- Fading: in the white pass, the far end of a block should not turn yellow or dim. Only 50 bulbs are lit at
  once, so this is not the calibration's all-on load.
- Colour clip (for tuning the calibration colours): build with the calibration brightness,
  `-DLED_BRIGHTNESS=N`, and film one full 32 s cycle (red, green, blue, white) from before the first block,
  camera resting still, room lit as for calibration, tree about half the frame.

**Microphone test** (USB power, no strip): `just mic-test /dev/ttyUSB0` flashes `Arduino/mic_test`, which lights
the board's onboard LED with the microphone level. Talk or clap about 30 cm away: the LED brightens and fades out
over about a second, and `pio device monitor -d Arduino/mic_test` prints the level once per second (it should
move by tens of dB between silence and a clap). Dark with sound: check the wiring (SD unplugged reads `-inf`),
then try `-DMIC_SLOT_RIGHT`. Blinking at 2 Hz: the I2S init failed (wrong pin; retried every 5 s) or no data
arrives; serial says which. If the LED is always dark or always full, move its range with
`-DMIC_TEST_FLOOR_DB=N` (default -75, LED off) and `-DMIC_TEST_FULL_DB=N` (default -30, full). It takes the same
`-DMIC_SCK/WS/SD` flags as the tree firmware.
