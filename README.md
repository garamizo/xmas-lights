# xmas-lights

Animates a Christmas tree with colorful geometric patterns. A camera calibration recovers the 3D
position of every bulb, so the patterns can depend on space.

## Installation

Needs Linux, Python 3, [just](https://github.com/casey/just) and, for flashing,
[PlatformIO](https://platformio.org/) (`just pio`: production, calibration, test and pattern firmware).
[arduino-cli](https://arduino.github.io/arduino-cli/) is only for the legacy sketches. `just flash` uploads either
kind (PlatformIO ones via `just pio`); `just flash` alone lists the serial ports and every firmware.

```
git clone https://github.com/garamizo/xmas-lights.git
cd xmas-lights
just setup              # .env venv: calibration library (editable), dev/notebook/music extras, madmom
just setup-arduino      # optional: ESP32 core and FastLED for the legacy `just flash` sketches
uv tool install platformio  # `pio` for `just pio` (or put the VS Code extension's ~/.platformio/penv/bin/pio on PATH)
just test -m "not slow" # quick check; plain `just test` adds the real-SfM test (~6 min in all)
```

`just` alone lists every recipe. Recipes run from the repository root, so give paths relative to
it (or absolute).

## Usage

0. Check the hardware with `just pio /dev/ttyUSB0 strip_test` (see "Strip test" below).
1. `just pio /dev/ttyUSB0 calibrate_blinker` (every bulb always lit, green = 1, red = 0,
   100 ms slots, 24-slot word per bulb). A
   PlatformIO project (`platformio.ini` in the sketch folder); build flags go after the sketch
   name, e.g. `just pio /dev/ttyUSB0 calibrate_blinker -DLED_PIN=5` (default pin 13).
   `just pio` alone lists the serial ports, the PlatformIO sketches and the flags.
2. Record one walk-around video of the lit tree (guide below).
3. `just calibrate video.mp4` (add `--force` to write the header despite failed gates).
4. Get device info at the Sinric Pro website.
5. Copy `Arduino/common/credentials.example.h` to `credentials.h` in the same folder
   (gitignored) and fill in `WIFI_SSID`, `WIFI_PASS`, `APP_KEY`, `APP_SECRET` and `LIGHT_ID`.
6. `just lights-3d /dev/ttyUSB0` (the production firmware `Arduino/patterns_3d`; `-DLED_PIN=N` works here too).
   Alexa turns it on/off and sets the brightness; without WiFi or internet the patterns still run.
   `just lights-layered /dev/ttyUSB0` flashes `Arduino/patterns_layered` instead (warm glow plus rotating
   patterns); `just preview` renders it on the PC to `build/preview_playlist.mp4` (`just preview fire 10`:
   one pattern for 10 s; `just preview playlist 400`: the whole show). The front of the tree (where the
   flat patterns face) is the side where bulb 0 is (the calibration puts it on +x), turned by
   `FRONT_DEG` degrees (a constant in `patterns_layered.ino`, default 0, or `-DFRONT_DEG=N`).
   `just lights-music /dev/ttyUSB0` flashes the music show instead (needs a microphone; see "Music show"
   below).

The board's serial port is always the first argument of `just pio` and `just flash`; there is no
default. Find it with `ls /dev/ttyUSB* /dev/ttyACM*` or `pio device list` (often `/dev/ttyUSB0`).

`just calibrate` writes `<video-stem>_calib/` next to the video: `report.png`, `results.json`,
`results.npz`, `coordinates_snippet.h`, `keyframes/`, `sfm/`. Check `report.png`. It replaces
`Arduino/patterns_3d/coordinates.h` only when every quality gate passes, or with `--force`
(>= 70 % of bulbs reconstructed (gap fill interpolates the rest), median reprojection error < 2 px at 1080p-equivalent, >= 270 deg
angular coverage, strand continuity). The header's `NUM_LEDS` must equal
`LED_COUNT` in `Arduino/calibrate_blinker/calibrate_blinker.ino` (default 450).
Exit codes: 0 ok; 2 quality gate failed (header untouched, snippet still written); 1 error.

To try the calibration without touching the header, call the CLI directly without `--header`:
`.env/bin/xmas-calibrate video.mp4`.

More bulbs (up to 512): set that `LED_COUNT` and `NUM_LEDS` in `Arduino/patterns_3d/coordinates.h`
to the same number, then reflash. The firmware computes each bulb's blink word itself
(`blinkcode.h`, the C++ twin of `src/xmas_lights/blinkcode.py`; a test checks they agree).

### Strip test

`Arduino/strip_test` lights one 50-bulb block at a time for 1 s (all other bulbs off), then the
next block; every pass through the blocks uses the next color (red, green, blue, white). Watch the
serial log with `pio device monitor -d Arduino/strip_test` (`block 3: bulbs 150-199, red`).

- Data pin: nothing lights on a wrong pin. Try another with `just pio /dev/ttyUSB0 strip_test -DLED_PIN=5`
  (default 13); a pin that cannot drive LEDs (e.g. input-only GPIO 34-39) fails the build.
- Bulb count: the firmware only walks the bulbs it is built for (default 450, 9 blocks), so
  check it on the tree: block 0 starts at the first bulb, the last block ends at the last
  physical bulb, and no bulb stays dark. If in doubt, rerun with `-DLED_COUNT=500`: block 9 must
  light nothing.
- Fading: in the white pass, the far end of a block should not turn yellow or dim. Only 50 bulbs
  are lit at once, so this is not the calibration's all-on load.
- Colour clip (for tuning the calibration colours): build with the calibration brightness,
  `just pio /dev/ttyUSB0 strip_test -DLED_BRIGHTNESS=N`, and film one full 32 s cycle (red,
  green, blue, white) from before the first block, camera resting still, room lit as for
  calibration, tree about half the frame. One block is lit at a time, so it does not show the
  all-bulb load either.

### Lights without calibration

Until the calibration is done, `just lights-1d /dev/ttyUSB0` flashes `Arduino/patterns_1d`:
twinkle, rainbow, red/green blink and a candy-cane chase, 30 s each, all following the bulb
index only. Takes the same `-DLED_PIN`, `-DLED_COUNT` and `-DLED_BRIGHTNESS` flags as `just pio`;
brightness defaults to 128 because candy cane lights half the bulbs full white. It also answers
Alexa (on/off, brightness; Alexa's 100 % is `LED_BRIGHTNESS`) with the same Sinric Pro device and
`Arduino/common/credentials.h` as the production firmware (steps 4–5 above), so that file
must exist to build it. Without WiFi or internet the patterns still run.

### Music show

`just lights-music /dev/ttyUSB0` flashes `Arduino/music_3d`: an I2S microphone on the ESP32 listens to
the room and the tree follows the music, with no PC or phone in the loop. On every beat a small burst
lights around a random bulb; on every downbeat a colour band rises from the base (one Christmas colour
per bar: red, green, gold, ice blue). Unsure beats burst more faintly. When the beats are unsure (speech,
noise) or the room is quiet, the tree turns to a calm show: steady warm white that breathes a slow
colour band with the loudness. When the music stops suddenly, the stop gate holds for 1 s of quiet (so a
short break in the song does not trigger it), then the show fades to warm white within a quarter second
(about 1.2 s after the stop) and returns as soon as the music does. It needs the calibrated `coordinates.h`, and answers Alexa
(on/off, brightness) with the same Sinric Pro device and `Arduino/common/credentials.h` as the other
firmwares. It uses the `min_spiffs` partition table (1.875 MB app slots), so flashing it repartitions the
board; flashing another firmware afterwards puts its own table back.

Microphone: an INMP441 I2S MEMS breakout. Mount it facing the room, away from the LED power supply.

| INMP441 | ESP32 |
| ------- | ----- |
| VDD | 3.3 V |
| GND | GND |
| L/R | GND (left channel) |
| SCK | GPIO 14 |
| WS | GPIO 27 |
| SD | GPIO 4 |

The firmware enables the ESP32's pull-down on SD, so a loose data wire reads silence (warm white).

Test the microphone on the bench first (USB power, no strip): `just mic-test /dev/ttyUSB0` flashes
`Arduino/mic_test`, which lights the board's onboard LED with the microphone level. Talk or clap about 30 cm
away: the LED brightens and fades out over about a second, and `pio device monitor -d Arduino/mic_test` prints the
level once per second (it should move by tens of dB between silence and a clap). Dark with sound: check the
wiring (SD unplugged reads `-inf`), then try `-DMIC_SLOT_RIGHT`. Blinking at 2 Hz: the I2S init failed (wrong
pin; retried every 5 s) or no data arrives; serial says which. If the LED is always dark or always full, move
its range with `-DMIC_TEST_FLOOR_DB=N` (default -75, LED off) and `-DMIC_TEST_FULL_DB=N` (default -30, full).
The test takes the same `-DMIC_SCK/WS/SD` flags as the show.

Show flags (`music_3d`; after the port, as for `just pio`):

- `-DMIC_SCK=N`, `-DMIC_WS=N`, `-DMIC_SD=N`: other microphone pins (default 14, 27, 4; set in `Arduino/common/mic_pins.h`);
  `-DLED_PIN=N` (default 13), `-DLED_BRIGHTNESS=N` (Alexa's 100 %, default 255).
- `-DMIC_SLOT_RIGHT`: capture the right I2S slot instead of the left. Use it if, with the microphone
  wired, the `-DMUSIC_DEBUG=1` level stays near -120 dBFS (the board's left-slot mapping is off), or if
  the INMP441's L/R pin is tied to 3.3 V.
- `-DMIC_GAIN_DB=N`: a fixed microphone gain in dB instead of the automatic gain (which aims at
  -20 dBFS within -20..+40 dB).
- `-DSILENCE_DBFS=N`: below this input level (default -60) there are no beats.
- `-DMUSIC_DEBUG=1`: once per second on serial (`pio device monitor -d Arduino/music_3d`): hop time
  (mean/max), I2S overruns, DMA buffers missed to a late interrupt, overload sleeps (`yields`: the audio
  task sleeps a tick when it falls behind, so core 0's watchdog is fed), discontinuities, level, gain,
  tempo, beats and downbeats, the audio task's unused stack, the draw loop's frame rate, p99 and max frame
  interval, the p95 age of a beat when first shown, and the free heap now and its minimum since boot
  (read it after "Connected to SinricPro"). The boot lines (always printed) give the pins, the gain
  mode, the largest free heap block and the beat tracker's size, the app partition and the free heap.
- `-DMUSIC_FAKE_I2S_FAIL=N`: the first N microphone inits fail (bring-up: the tree stays warm white
  and retries every 5 s).

Flash runs at 80 MHz in DIO mode (`platformio.ini`), since the tracker reads its tables from flash every
hop. If the hop time is too high on the board (`-DMUSIC_DEBUG=1`: mean hop near 10 ms, overload sleeps
counting up), try QIO, which only some modules support: change `board_build.flash_mode = dio` to `qio` in
`Arduino/music_3d/platformio.ini` and flash again. If the board then does not boot, put `dio` back and
flash again (the serial bootloader is in ROM, so a wrong flash mode never bricks the board).

**Live portal** (no board needed): `just live-portal up` (and `just live-portal down` to stop it; an optional port follows, default 8767) serves a page on the tailnet where a phone's or
laptop's microphone drives a simulated tree in the browser. It runs the same beat pipeline in Python
(`spikes/music_beat/live_server.py` and `live.html`; the C++ is tested against it) and shows the beat
confidence (contrast, regularity, strength) and the mode (beats, calm, quiet, stopped), so you can try
music, speech and silence before flashing. Its "layered" show is music_layered's own C++ draw loop, compiled
for the PC (`Arduino/music_layered/host/live_frames.cpp`); that build needs the FastLED source
(`pio pkg install -d Arduino/patterns_layered` once) and the page draws the Python "wave" show until it is
ready or if it fails. Record saves the microphone on the server (`~/.local/share/xmas-lights/recordings`) and
Play replays a recording or one of the sample songs through the same pipeline. It needs madmom and soxr (`just setup` installs both) and a `tailscale cert` for
https, which the recipe fetches into the gitignored `spikes/music_beat/certs/` (on some machines
`tailscale cert` needs `sudo` or `sudo tailscale set --operator=$USER` once). Open the printed
`https://<machine>.ts.net:8767/` URL and allow the microphone.

Beat tracking is "madmom lite": one of [madmom](https://github.com/CPJKU/madmom)'s online beat networks
(`beats_lstm_8`, weights rounded to 8 bits) and its online DBN beat tracker, ported to C++
(`Arduino/music_3d/beat_tracker.cpp`); host tests compare every stage with madmom.

**Licence:** madmom's models are CC BY-NC-SA 4.0. The weights and tables in
`Arduino/music_3d/model_data.h` derive from them, so this firmware may be used, shared and adapted for
non-commercial purposes only, with attribution (madmom, CPJKU) and under the same licence.

**Regenerating the tables** (only after changing the exporter). madmom installs from git only, pinned to
the commit recorded in `model_data.h` (`music.MADMOM_COMMIT`); `just setup` installs it. By hand:

```
.env/bin/pip install cython setuptools numpy
.env/bin/pip install --no-build-isolation \
  "madmom @ git+https://github.com/CPJKU/madmom@27f032e8947204902c675e5e341a3faf5dc86dae"
.env/bin/xmas-music-export --header Arduino/music_3d/model_data.h --golden tests/data/music_golden.npz
```

`--golden` also runs the spike's reference code in `spikes/music_beat/` (the live portal and `beatlab.py`).
The output is deterministic: `test_regenerates_byte_for_byte` (skipped without madmom
at the pinned commit) checks it.

### Music show with the layered playlist (music_layered)

`just lights-music-layered /dev/ttyUSB0` flashes `Arduino/music_layered`: the layered playlist (`patterns_layered`)
with Alexa, reacting to the music through the tree's own INMP441 microphone (wiring and `-DMIC_*` flags as in
"Music show"; no phone and no browser microphone). It needs `Arduino/common/credentials.h`. Explosions follow the
beats, the pattern holds while a song plays and changes between songs. Open `http://<board ip>/` (the address is
printed at boot) for a read-only monitor: mic level, tracker meters, show and board numbers; two viewers at once
(a third is refused), `/log` shows the boot list. Board checks: `docs/music_layered_board_test.md`.

### Board telemetry (music_layered)

`music_layered` sends a status line every 10 s (WiFi signal, free memory, frame rate, Alexa state, pattern) and an
event line whenever something happens (boot and its reset reason, the dark-boot decision, Alexa commands, Sinric
and WiFi connects and drops, microphone init failures and restarts, music, pattern changes) over UDP to the home PC. A relay there dates
them and appends them to `~/.local/share/xmas-lights/board-log/status.txt` and `events.txt`, with its own
`relay silent` / `relay heard` lines when the board goes quiet.

```bash
just board-relay install     # systemd user service; survives reboots (reinstall from the main checkout after a merge)
just board-relay tail        # follow both files
sudo ufw allow from 192.168.1.0/24 to any port 5140 proto udp   # once, so the board's lines get in
```

The board sends to `192.168.1.131` (`-DLOG_HOST`); a DHCP reservation for the PC keeps that address. At boot the
tree stays dark until Alexa's stored on/off state arrives (on after 5 s without one, or after 60 s offline).

### Live portal on the ESP32

`just lights-portal /dev/ttyUSB0` flashes `Arduino/music_portal`: the same beat tracker and wave show as the
music show, but the audio comes from a phone's (or laptop's) browser microphone, streamed to the board over
WiFi, instead of the I2S microphone. The board serves the page itself and runs the tracker on the stream;
the page shows the tracker's numbers and the board's own. No wiring besides the LEDs, no Alexa; it needs
`Arduino/common/credentials.h` for `WIFI_SSID` and `WIFI_PASS` (the Sinric keys are unused). Flags as for
`just pio`: `-DLED_PIN=N`, `-DLED_BRIGHTNESS=N`, `-DSILENCE_DBFS=N` (the microphone and `-DMUSIC_DEBUG` flags
do not apply). Uses the same `min_spiffs` partition table and non-commercial model licence as the music show.

1. Give the board a DHCP reservation in the router, so its address stays the same.
2. Flash it and watch serial (`pio device monitor -d Arduino/music_portal`): once on WiFi it prints
   `music_portal: open http://<ip>/ ...`.
3. Browsers open the microphone only on https or localhost, and the board serves plain http. On the phone,
   in Chrome, open `chrome://flags/#unsafely-treat-insecure-origin-as-secure`, add `http://<board ip>`
   (the address as in the serial line), set the flag to Enabled and relaunch Chrome. Do this once; it only
   holds while the board's address stays the same.
4. Open `http://<board ip>/` and press "Start microphone". One browser streams at a time: a second one takes
   the board over, and the first shows "another browser took over" until you press "Start microphone" there
   again. When the stream stops the tree fades to warm white.

The "board" panel under the spectrum shows the board's numbers, refreshed about 4 times a second: hop mean
and max ms (tracker time per 10 ms of audio, of the slower of its two halves, which run on the two cores;
the mean must stay well under 10; it includes the network
load, since lwIP's tcpip and WiFi tasks on core 0 pre-empt the tracker while ~90 KB/s of audio arrive, so
it is an upper bound when compared with the music show's), heap free, minimum and largest block, free
stack (the tighter of the two tracker tasks), discontinuities and full resets (gaps in the stream and tracker restarts
after them), fps and draw p99/max ms (the LED loop), event age p95 (a beat's age when first shown), overruns
(hops dropped because the tracker fell behind; expect 0), queue peak, stale hops (more than 1 s late, dropped),
sends skipped (stats the board had no time to send), ring overflow (telemetry records lost), RSSI, lateness
max (how late a hop arrived against the stream's clock), uptime, shed (samples the page dropped to catch up)
and the board backlog seen by the browser (audio sent but not yet processed, in ms).

This tests the network path, the tracker and the show on the real board. It does not test the I2S
microphone path (`audio_task.cpp`): that stays with the music show on the board.

### Synthetic video

`just synth` renders a walk-around video of a blinking tree with known geometry
(`data/synth/tree.mp4`). Override any of `out=`, `bulbs=`, `seconds=`, `orbit=` (degrees), e.g.
`just synth seconds=60 orbit=270`. It renders the bulbs in the code colours (green = 1, red = 0) as
clipped white cores with a coloured glow: the detector finds them by that rim, the harder case than a real
video exposed per the recording guide. Calibrate it with the CLI above, since `just calibrate` would overwrite the real header. Without
`--header` the CLI assumes 450 bulbs, so other `bulbs=` counts always fail the reconstructed gate.

### Recording guide

The room can be dark: camera poses come from the bulbs alone. Expose so the bulb cores keep their
colour (green and red, not clipped white); the detector finds bulbs by hue, so overexposed white
cores are only found by their coloured rim. Flash the binary calibration sketch. Hold the phone
upright at 1.5-2.5 m and keep the whole tree in frame. Walk slowly, about 60-90 s per lap, one full
lap, ideally a second lap at a different height. Video stabilization off, focus locked.

Camera settings that worked (manual / pro video mode; the detector's colour thresholds were tuned on
this recording, `tree_calib_450.mp4`):

| Setting | Value |
|---|---|
| ISO | 200 |
| Shutter speed | 1/600 s |
| White balance | 4000 K |
| Frame rate | 60 fps |
| Resolution | 1080p |
| Zoom | 0.6x (ultra-wide) |

Avoid mirrors or glass doors facing the tree. If lit bulbs bloom into each other or light up nearby ornaments, flash at lower brightness, e.g.
`just pio /dev/ttyUSB0 calibrate_blinker -DLED_BRIGHTNESS=96` (1-255, default 255);
too dim and far bulbs drop below the detector's brightness floor. `-DLED_GREEN=N` and `-DLED_RED=N`
(1-255, default 255) set the two code colours, so they look about equally bright on camera. Every
bulb is lit on one channel all the time: the supply must carry that load continuously at the chosen
brightness. Videos recorded with the older green/off sketch must be recorded again.

## How the calibration works

Code: `src/xmas_lights/` (`track_decode.py`, `blinkcode.py`, `sfm_triangulate.py`, `export.py`, `cli.py`).

### A) Identifying bulbs (correspondence)

Every bulb repeats a 24-slot word of 100 ms slots, each slot green (1) or red (0): a 4-slot
preamble, then its 9-bit index and a parity bit, Manchester coded (1 = green-red, 0 = red-green),
so each bit has one green slot. Bulbs are always lit, so the tracker never loses them in a dark
slot. The video pass detects green or red bulbs in each frame, tracks them while the camera moves,
reads each bulb's colour from its own pixels at the slot rate (bulbs are found by hue, saturation and
brightness: green and red masks, closed, as blobs) and decodes the word, so each track carries a bulb index. The slot value is a colour, not a
brightness, so distance and exposure do not change it. Tracking predicts each bulb from the motion of
its neighbours in the current frame, which follows handheld shake, and a detection between two tracks
goes to the clearly closer one. A slot the bulb was not detected in can still be read: preamble
slots are known, and each data bit is sent twice, so one slot of a bit is enough.

### B) Camera poses (Structure-from-Motion)

Sharp keyframes from the walk-around go through pycolmap SfM with the bulbs as the only features:
keypoints are the tracked bulb centroids, a match is the same decoded ID (or the same undecoded
track) in two keyframes. COLMAP recovers the camera pose of each keyframe and shared intrinsics
(focal length, one radial distortion term), bundle-adjusting poses and bulbs together. No room
texture is needed.

### C) Bulb positions (triangulation)

Each decoded bulb is triangulated from its image positions in the keyframes with known poses,
with outlier rejection. Bulbs seen too little are left out and gap-filled along the strand.

### D) Reorienting the tree

The blink pattern equations use the 3D position (x, y, z) of the bulbs, with z pointing up and
the origin at the base of the tree. Up is the normal of the plane the camera orbited in, signed by
the cameras' up direction; the lowest bulbs sit at z = 0, the median bulb position at x = y = 0, and the
height is scaled to 100 units so values fit in `int8_t`.

### Legacy calibration (static videos)

The first version used several videos from static points of view.
`Arduino/calibrate_xmas_tree_colorCode` shows each bulb's index as 6 base-3 color digits
(red = 0, green = 1, blue = 2), 500 ms per digit; `notebooks/bundle_adjust_tree.ipynb`
(`core.py`, `ba.py`) decodes them, estimates view poses from essential matrices, triangulates,
refines everything with bundle adjustment, and prints the `cartesian` array to copy into
`Arduino/patterns_3d/coordinates.h`.

## Blinking Pattern

The tree color hue changes over time and along the angle parameter of the cylindrical coordinate. In addition, this color hue is "masked" by a geometrical pattern that periodically alternate in shape. See `Arduino/patterns_3d/coordinates.h` for the pattern classes.

**Background Colors:**

The color of each bulb is defined by its Hue, Saturation, and Value (HSV). The Saturation and Value are kept at maximum while the Hue is a function of

`hue := 127 + 127 * sin(Kt*time + Kq*angle)`

where `Kt`, `Kq`, and `angle` are the time constant, angle constant, and angle parameter of the bulb in cylindrical coordinates. 

**Mask Pattern:**

For each bulb, the brightness state is defined as

`bright := sin(Kt*time + Kc*coord)`

Where `Kt`, `Kc`, and `coord` are the time constant, parameter constant, and coordinate of bulb. The bulb is off if `bright` is less than 0, otherwise it has the `hue` defined previously.

Different parameter constant and coordinates are used depending on the pattern type:

| Pattern | Function of parameter |
| ------- | ----------- |
| Radial  | Angle, cylindrical |
| Waterfall | Z |
| Circles | Radius, Y-axis cylindrical |
| Ray | Angle, Y-axis cylindrical | 

## Physical Implementation

**Materials:**

- 6 LED strips
- Microcontroller (ESP32 NodeMCU-32S)
- Power supply, 12V/6A and 5V (Computer supply, ATX)
- Christmas tree (1.9 m tall, 0.84 m diameter of base)

**Important Remarks:**

- Add a power connection (directly from the power supply) every 2 LED strips to avoid voltage drop along daisy-chain. Otherwise color hue is distorted (colors that needs more voltage are more affected).
- Mind the data wire end when connecting to the microcontroller. Use the ~~female~~ end.
- The microcontroller, the LED strips, and the power supply must all share the same ground voltage.
- Jump start the ATX power supply connecting green pin to ground (see [Instructables](https://www.instructables.com/id/How-to-power-up-an-ATX-Power-Supply-without-a-PC/))
- Newer implementation of the blinking pattern equations replace trigonometric functions and floating point math by modulo functions and integer math

**Software Challenges:**
- Arduino has low math processing capabilities. Use Teensy or ESP32 for higher update rates.
- Avoid calculation of bulb coordinates on Arduino. `just calibrate` pre-calculates them and writes them into `coordinates.h`.

