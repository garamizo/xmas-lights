# Calibration

1. Check the strings with `just pio /dev/ttyUSB0 strip_test` (see [bench tests](hardware.md#bench-tests)).
2. `just pio /dev/ttyUSB0 calibrate_blinker`: every bulb always lit, green = 1, red = 0, 100 ms slots, a
   24-slot word per bulb. `-DLED_PIN=N` for another data pin (default 13).
3. Record one walk-around video of the lit tree ([recording guide](#recording-guide)).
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

## Recording guide

The calibration walk-around, 8x speed:

https://github.com/user-attachments/assets/fcc6ea52-cfbc-48d6-8321-9e4f76f3b8be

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

## How the calibration works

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

## Synthetic video

`just synth` renders a walk-around video of a blinking tree with known geometry
(`data/synth/tree.mp4`). Override any of `out=`, `bulbs=`, `seconds=`, `orbit=` (degrees), e.g.
`just synth seconds=60 orbit=270`. It renders the bulbs in the code colours (green = 1, red = 0) as clipped
white cores with a coloured glow: the detector finds them by that rim, the harder case than a real video exposed
per the recording guide. Calibrate it with `.env/bin/xmas-calibrate` (no `--header`), since `just calibrate` would overwrite the real header.
Without `--header` the CLI assumes 450 bulbs, so other `bulbs=` counts always fail the reconstructed gate.
