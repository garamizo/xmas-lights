# CLAUDE.md

Christmas-tree LED controller plus a camera-based calibration that recovers the 3D position
of every bulb, so the firmware can draw space-dependent patterns.

## Layout

- `Arduino/` — ESP32 (FastLED, WS2811) sketches.
  - `calibrate_xmas_tree_colorCode/` — calibration blinker: each bulb shows its index as
    base-3 digits (hue red/green/blue), `ENCODER_DELAY_MS` (500 ms) per digit, preceded by
    one all-off frame. 400 bulbs (8 strips x 50) -> 6 digits; one cycle = 7 x 500 ms.
  - `xmas_light_alexa/` — production firmware (Sinric Pro / Alexa). Reads bulb positions
    from `coordinates.h` (`const int8_t cartesian[NUM_LEDS][3]`). `credentials.h` is
    gitignored.
  - `xmas_light/`, `pulsing/`, `test_blink/`, `calibrate_xmas_tree/` — older sketches.
- `src/xmas_lights/` — current Python calibration library (installed editable, `pip install -e .`).
  - `core.py` — video decode: `read_video`, `select_frames` (finds the last full cycle via
    global brightness transitions), `filter_frames` (averages the frames of each digit),
    `digits_from_frame` (hue -> digit), `xy_from_image` (per-ID blob centroid),
    `init_camera_pose` (pairwise essential matrix), `solve_pose_graph`,
    `init_world_positions` (triangulation), `filt_sequence_inliers`.
  - `ba.py` — PyTorch LBFGS bundle adjustment (`torch_least_squares`,
    `ba_residuals_batch`; params = poses of views 1..N-1 as rotvec+t, bulb points, one
    shared focal length; view 0 is the origin).
- `notebooks/bundle_adjust_tree.ipynb` — the end-to-end calibration driver; prints the
  `cartesian` array to paste into `coordinates.h`.
- `src/model_tree/`, `src/calibrate_camera/`, `src/generate_blink_pattern/` — legacy
  (2020–2023) scripts, MATLAB, and notebooks. Not used by the current pipeline.

## Calibration pipeline (current)

1. Flash `calibrate_xmas_tree_colorCode`.
2. Record several videos, each from a **static** viewpoint (tripod-like), into
   `data/Xmas Tree 2025/*.mp4` (`data/` is gitignored, not in the repo).
3. Run the notebook: per video, decode one cycle pixel-wise (assumes no camera motion
   within the cycle) -> 2D point per bulb ID -> pairwise poses relative to view 0 ->
   triangulate -> bundle adjustment -> outlier pass -> PCA reorientation (z up, height 1)
   -> int8 coordinates.

## Conventions and gotchas

- Image coordinates: frames are RGB (converted from OpenCV BGR in `read_video`).
- Observations are `(num_views, num_bulbs, 2)` arrays with NaN for unseen bulbs.
- Camera intrinsics start from a guess (`f = 0.673 * h`, principal point at image center)
  and only `f` is refined in BA.
- No test suite. Verify changes by running the notebook on real recordings.
- Python >= 3.12 is needed (`core.py` uses nested quotes inside an f-string).

## Setup

```
python3 -m venv .env && . .env/bin/activate
pip install --upgrade pip setuptools wheel
pip install -e .
```
