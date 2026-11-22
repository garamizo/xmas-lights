# xmas-lights

## Usage

Shortcuts: `just` lists recipes (`setup`, `setup-arduino`, `synth [bulbs=N ...]`, `calibrate VIDEO`, `flash [SKETCH]`, `test`).

1. Flash `Arduino/calibrate_xmas_tree_binary` (green on, 100 ms slots, 24-slot word per bulb).
2. Record one walk-around video of the lit tree (guide below).
3. Run `xmas-calibrate video.mp4 --header Arduino/xmas_light_alexa/coordinates.h`
4. Get device info at Sinric Pro website
5. Update credentials file `Arduino/xmas_light_alexa/credentials.h`
6. Flash `Arduino/xmas_light_alexa`

`xmas-calibrate VIDEO [--header PATH] [--force]` writes `<video-stem>_calib/` next to the video:
`report.png`, `results.json`, `results.npz`, `coordinates_snippet.h`, `keyframes/`, `sfm/`. Check
`report.png`. The header is only replaced when every quality gate passes, or with `--force` (>= 90 % of bulbs
reconstructed, median reprojection error < 2 px at 1080p-equivalent, >= 270 deg angular
coverage, strand continuity). The header's bulb count must match the firmware's `NUM_LEDS`.

Exit codes: 0 ok; 2 quality gate failed (header untouched, snippet still written); 1 error.

If you change the blink code, regenerate the firmware table:
`python -m xmas_lights.blinkcode Arduino/calibrate_xmas_tree_binary/code_table.h 400`

### Recording guide

Lit room. Flash the binary calibration sketch. Hold the phone upright at 1.5-2.5 m and keep
the whole tree in frame. Walk slowly, about 60-90 s per lap, one full lap, ideally a second
lap at a different height. If the phone allows: 60 fps, video stabilization off, exposure and
focus locked. Avoid mirrors or glass doors facing the tree.

### Legacy calibration (static videos)

1. Program tree controller with `Arduino/calibrate_xmas_tree_colorCode`
2. Record 5+ videos of the tree from different static POVs
3. Run `notebooks/bundle_adjust_tree.ipynb`
4. Copy `const int8_t cartesian` into `Arduino/xmas_light_alexa/coordinates.h`

## Installation

Clone the repository
```
git clone https://github.com/garamizo/xmas-lights.git
cd xmas-lights
```
Create and activate environment
```
python3 -m venv .env
```
On Ubuntu
```
. .env/bin/activate
```
On Windows
```
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser  # give permission
.env\Scripts\Activate.ps1
```
Update pip and build tools
```
pip install --upgrade pip setuptools wheel
pip install -e '.[notebook,dev]'
```
Tests: `.env/bin/pytest -q` (the real-SfM test is marked `slow`, ~13 min; `-m "not slow"` skips it).

Verify installation
```
python -c "import xmas_lights; print(xmas_lights.__version__)"
```

Animates a Christmas tree with colorful geometric patterns.

## Calibration of Tree Bulb Positions

The 3D positions of the bulbs are calculated via a calibration step to blink the tree in a space-dependent pattern. This calibration involves recording multiple videos of the tree in different points of view. By blinking the bulbs in a known pattern, the position of each bulb can be triangulated.

Each bulb have a unique blinking pattern, allowing correspondence of the bulb among all the videos (A). Then the position of the bulbs, pose of the video-recording cameras, and the camera optical properties are calculated together via Bundle Adjustment (B, C). Finally, a reference frame is redefined at the base of the tree (D) for use by the tree blinking equations.

### A) Identifying Bulbs on Images (Correspondence)

Each bulb blinks in a unique pattern so that their corresponding image frame locations can be identified on any video. The pattern is a sequence of 6 colors, which could be red, green, or blue, and that when represented as a ternary number (red=0, green=1, blue=2), uniquely form numbers between 0 to `NUM_BULBS`-1.

See `src/xmas_lights/core.py` (`filter_frames`, `digits_from_frame`, `xy_from_image`) for source code.

### B) Calculating 3D Position of Bulbs (Bundle Adjustment Initialization)

1. Estimate the pose of each view relative to view 0 (`cv2.findEssentialMat`, `cv2.recoverPose`)
2. Triangulate the bulbs from every pair of views and take the median (`cv2.triangulatePoints`)

### C) Refining 3D Position of Bulbs (Bundle Adjustment)

The results of step B can be improved by estimating the 3D position of bulbs, camera poses, and camera optical parameters simultaneously in a nonlinear optimization problem. The minized function is the reprojection error of the bulbs into the image frames. The step B initialization is necessary as an initial guess to the optimization problem.

### D) Reorienting Tree

The blink pattern equations use the 3D position (x, y, z) of the bulbs, with z pointing up and the origin at the base of the tree. The notebook takes the largest principal axis (PCA) of the bulbs as z, flips it so the tree is wider at the bottom, puts the lowest bulbs at z = 0, and scales the height to 100 units so values fit in `int8_t`.

## Blinking Pattern

The tree color hue changes over time and along the angle parameter of the cylindrical coordinate. In addition, this color hue is "masked" by a geometrical pattern that periodically alternate in shape. See `Arduino/xmas_light_alexa/coordinates.h` for the pattern classes.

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
- Avoid calculation of bulb coordinates on Arduino. The calibration notebook pre-calculates them and prints C++ code for `coordinates.h`.

