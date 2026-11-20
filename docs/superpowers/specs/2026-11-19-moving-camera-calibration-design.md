# Moving-camera bulb calibration — design

Date: 2026-11-19 · Branch: `feat/moving-camera`

## Intent

Make bulb-position calibration easier for the person setting up the tree. Today they flash
the color-code sketch, record 5–8 videos each from a still viewpoint, and run a notebook
cell by cell. After this change they flash a new calibration sketch, walk around the tree
once or twice filming with a phone in a normally lit room, and run one command that writes
the bulb coordinates into the firmware header.

## Goals

- One continuous handheld video, camera moving around the tree, is the only input.
- One command: `xmas-calibrate VIDEO [--header PATH]` produces the `cartesian` array (and
  `height`, `diameter`) in the same units and convention as today, plus a visual report
  the user can check at a glance.
- Accuracy at least as good as the 2025 still-viewpoint pipeline (see Acceptance).
- Clear, actionable failure messages ("walk slower", "keep the whole tree in frame",
  "turn on room lights") instead of stack traces.

## Non-goals

- Dark-room calibration (the room is lit; background texture is relied on).
- Real-time or on-device processing; a GUI or phone app.
- Changing the production light patterns in `xmas_light_alexa.ino`.
- Removing the old pipeline: `calibrate_xmas_tree_colorCode`, `core.py`, `ba.py` and
  `notebooks/bundle_adjust_tree.ipynb` stay as they are.

## Anti-goals (failure even if it technically works)

- The user must tune thresholds per recording, or edit Python to run it.
- It needs a tripod, printed markers, a measured tape, or a GPU.
- It silently writes wrong coordinates: any low-confidence result must be reported, and a
  run that fails acceptance checks must not overwrite the header without saying so.

## Constraints and facts from the current code

- 400 bulbs (8 strips x 50), WS2811 via FastLED on an ESP32, data pin 13
  (`Arduino/calibrate_xmas_tree_colorCode/calibrate_xmas_tree_colorCode.ino`).
  `FastLED.show()` for 400 LEDs takes ~12 ms, so the strip can update at most ~80 Hz.
- Current decoding (`core.select_frames`, `filter_frames`, `digits_from_frame`) is
  pixel-wise over a 3.5 s cycle and assumes a still camera. It cannot be reused for a
  moving camera.
- `core.read_video` loads every frame into memory. A 2-minute 1080p video is ~22 GB as
  RGB arrays, so the new pipeline must stream frames.
- `Arduino/xmas_light_alexa/coordinates.h` is not just the array: it has `#define NUM_LEDS`,
  `const float height`, `const float diameter`, the `cartesian` array (lines 7–409), and
  then the pattern classes (`AngularPattern`, `LinearPattern`, `ExplosionPattern`). A
  writer must replace only the array and the two constants and keep everything else.
- Coordinate convention (from the notebook): z up, base at z = 0, height scaled to 100
  units, x/y centered on the tree axis, values rounded to `int8_t`.
- Python 3.12 environment; `pycolmap` 4.x ships CPU wheels for cp312 / manylinux.
- Phones often record variable frame rate (VFR). Frame times must come from the container
  timestamps (`CAP_PROP_POS_MSEC`), not `index / fps`.

## Approaches considered

- **A. Background SfM first, then bulbs (chosen).** COLMAP (via `pycolmap`) recovers camera
  poses and intrinsics from keyframes, using the lit room and the tree's branches. Bulbs are
  tracked and ID-decoded purely in 2D, then triangulated against the known poses. Uses a
  proven tool for the hardest part; adds one dependency; requires a textured, lit room.
- **B. Bulbs only.** Extend today's essential-matrix + PnP + `ba.py` chain over many frames,
  using decoded bulbs as the only landmarks. No new dependency and works in the dark, but
  400 points on one compact object are weak anchors, opposite sides share few bulbs, drift
  accumulates around the loop, and it is the most custom code to tune.
- **C. Custom joint system.** Own background feature tracking plus bulbs in one bundle
  adjustment. Most control, most work; only worth it if A is not accurate enough.

The user picked A.

## Design

### 1. Blink code (new firmware sketch)

New sketch `Arduino/calibrate_xmas_tree_binary/calibrate_xmas_tree_binary.ino`; same
`NUM_STRIPS`, `NUM_LED_PER_STRIP`, `DATA_PIN` defines as the color-code sketch.

All bulbs share one clock and one word layout, so the whole tree changes state at the same
instants. Each bulb is either ON (one fixed primary color at `BRIGHTNESS`) or OFF.

- Slot duration `SLOT_MS`, default 100 ms (3 frames at 30 fps, 6 at 60 fps).
- Word = 24 slots, repeated forever:
  - Preamble, 4 slots: `ON ON ON OFF` for every bulb.
  - 10 Manchester bits: b0..b8 = bulb index, LSB first; b9 = even parity over b0..b8.
    Bit 1 = `ON OFF`, bit 0 = `OFF ON`.
- Word length: 2.4 s at 100 ms slots.
- Properties the decoder relies on:
  - A bulb is never OFF for more than 2 consecutive slots, so 2D tracks can bridge gaps.
  - Every bulb is ON exactly half of the data slots, so a per-track ON/OFF threshold is
    the track's median intensity (no global threshold).
  - Preamble slot 3 is OFF for every bulb and slots 0–2 are ON for every bulb, while data
    slots are ~50 % ON across the tree. This global signature gives framing and clock phase.
- Timing in firmware comes from `millis()`: `slot = (millis() / SLOT_MS) % 24`, and the
  strip is redrawn only when `slot` changes.
- ON color: one primary channel at full brightness, like today's sketch lights every bulb
  in one full primary. White would roughly triple current draw during the all-ON preamble
  and could brown out the supply. Default: green, because phone sensors are most
  sensitive to it; it is a `#define` so it can be changed.
- The code layout is defined once in Python (`blinkcode.py`) and mirrored by hand in the
  sketch; the spec above is the source of truth for both.

### 2. Pipeline (Python package `xmas_lights`, new modules)

```
video ─┬─> frame stream (timestamps) ─> detect blobs ─> 2D tracks + per-frame intensity
       │                                                 │
       │                                     clock + framing recovery (all tracks)
       │                                                 │
       │                                     per-track word decode -> bulb ID per track
       │
       └─> keyframes ─> pycolmap SfM ─> camera poses + intrinsics
                                 │
               observations (ID, x, y) at registered keyframes
                                 │
            per-bulb robust triangulation + refinement (poses fixed)
                                 │
          orient (up from camera tilt, PCA fallback) -> scale -> int8 -> header + report
```

Modules (names are a proposal; the builder may adjust):

- `blinkcode.py` — constants, `encode(id) -> 24 slot states`, `decode(slot_bits) -> id |
  None`.
- `video.py` — streaming frame iterator yielding `(index, t_ms, frame)`; optional downscale
  to a max height (default 1080).
- `tracking.py` — blob detection, frame-to-frame association, coasting, intensity sampling.
- `decode.py` — clock/framing recovery and per-track ID decoding.
- `sfm.py` — keyframe selection, pycolmap reconstruction, export of poses/intrinsics.
- `triangulate.py` — per-bulb robust triangulation and refinement.
- `export.py` — normalization, `coordinates.h` writer, report figure, results file.
- `cli.py` — `xmas-calibrate` entry point (`[project.scripts]` in `pyproject.toml`).

### 3. Bulb tracking (2D)

- Detection per frame: bright compact blobs (local maxima of brightness above the local
  background by a margin; area limits scaled by image diagonal, as `xy_from_image` does
  today). Lamps, windows and reflections are allowed through here; they are rejected later
  because they do not follow the blink clock.
- Association: predicted position + gated nearest-neighbor or Hungarian assignment.
  Prediction must account for camera motion: estimate a frame-to-frame image motion
  (e.g. a homography/affine from matched detections or LK optical flow near the tree)
  and apply it to every track.
- Coasting: a track not detected (bulb OFF) continues on prediction for at least 3 slot
  durations, then ends.
- Intensity sampling: every frame, every live track records the peak brightness in a small
  window at its (detected or predicted) position, whether or not a blob was detected.
  Decoding uses these samples, not the detections.

### 4. Clock recovery and ID decoding

- Global clock: build `g(t)` = fraction of live tracks above their own median intensity per
  frame. Fit slot period (search ±3 % around `SLOT_MS`) and phase by correlating `g(t)`
  with the expected word template (1, 1, 1, 0, then ~0.5). Uses frame timestamps, so VFR is
  handled.
- Per track: for each slot, take the median of samples whose timestamps fall in the middle
  50 % of the slot (rolling shutter and the 12 ms strip update blur the edges). ON/OFF by
  the track's median. Read every complete word the track spans; reject words with invalid
  Manchester pairs or bad parity.
- Accept a track's ID only if at least 2 complete words decode to the same ID and no valid
  word disagrees. Tracks that never produce a valid word (lamps, reflections) are dropped.
- Conflicts: two tracks alive at the same time with the same ID at different positions →
  keep the one with more agreeing words; drop both on a tie.

### 5. Camera poses (SfM)

- Keyframes: about 200–300 frames spread evenly in time; within each window pick the
  sharpest (variance of Laplacian). Saved as JPEGs in the work dir.
- pycolmap: SIFT features, sequential matching with enough overlap, plus explicit matching
  between the first and last segments of the video so the loop around the tree closes.
  One shared camera (`single_camera`), `SIMPLE_RADIAL` model by default; builder may
  switch to `OPENCV` if residuals justify it.
- Keep the largest model. If it registers less than ~70 % of keyframes, or the camera path
  covers less than ~270° around the tree, stop with a message describing the likely fix.

### 6. Triangulation

- Observations: at each registered keyframe, for each accepted track that has an actual
  detection (not coasted, bulb ON) in that frame → `(ID, x, y)`.
- Undistort to normalized coordinates with the COLMAP camera model.
- Per bulb: RANSAC over view pairs with enough baseline angle, inliers by reprojection
  threshold scaled to resolution (~4 px at 1080p); refine the 3D point over inliers with a
  robust (Huber) least squares, poses fixed. Record views used, inlier ratio and RMS
  reprojection error.
- Bulbs with fewer than 3 inlier views are "missing". Missing bulbs are filled by
  interpolating strand neighbours by index (as `filt_sequence_inliers` does) and flagged.

### 7. Orientation, scaling and output

- Up direction: the mean camera "up" vector (phone held upright, image -y) from the SfM
  poses, refined by PCA of the bulbs if the two disagree by more than ~15°. Fallback to
  the notebook's PCA + "wider at the bottom" rule.
- Base at z = 0 (low quantile of bulb z), height scaled to 100 units, x/y centered on the
  tree axis, rounded to `int8_t`. Heading about z stays arbitrary, as today.
- `height` = max z after scaling; `diameter` = 2 x the 95th-percentile radius of the bottom
  20 % of bulbs.
- Header writer (`--header PATH`): replace only the `height` and `diameter` constants and the
  `cartesian` array body; keep everything else byte-for-byte; write `PATH.bak` first.
  Without `--header`, write `coordinates_snippet.h` in the work dir.
- Report `report.png`: 3D bulbs from two or three angles colored by index, top-down camera
  path, per-bulb views/error, list of missing or suspect bulbs. Also `results.json`/`.npz`
  with raw 3D points, per-bulb stats, and cameras.
- If acceptance checks (below) fail, still write the snippet and report, but do not modify
  `--header` unless `--force` is given; say why.

### 8. CLI and work directory

`xmas-calibrate VIDEO [--header PATH] [--work-dir DIR] [--slot-ms 100] [--num-bulbs 400]
[--max-height 1080] [--force]`

- Work dir defaults to `<video-stem>_calib/` next to the video; it caches tracks, decoded
  IDs, keyframes and the SfM model, so a rerun skips finished stages.
- Prints a short summary: bulbs reconstructed / total, median reprojection error, missing
  bulbs, where the files went.

### 9. Recording guide (README)

Lit room. Flash the binary calibration sketch. Hold the phone upright at 1.5–2.5 m and
keep the whole tree in frame. Walk slowly, about 60–90 s per lap, one full lap, ideally a
second lap at a different height. If the phone allows: 60 fps, video stabilization off,
exposure and focus locked.

## Acceptance

- Synthetic: all 400 IDs round-trip through encode/decode; word invariants hold (max 2 OFF
  slots in a row; preamble slot 3 OFF and slots 0–2 ON for all IDs).
- Synthetic: clock recovery finds period and phase within one frame for 30 and 60 fps,
  with VFR timestamp jitter and ±1 % clock mismatch.
- Synthetic video (blinking dots under a moving projective camera over a textured
  background, plus non-blinking bright distractors): ≥ 95 % of visible IDs decoded, 0 wrong
  IDs accepted.
- Synthetic triangulation with noisy known cameras recovers points within noise bounds.
- Header writer on a copy of the real `coordinates.h`: only the array and two constants
  change; the pattern classes are unchanged.
- Real recording (the user's tree): ≥ 90 % of bulbs reconstructed without interpolation,
  median reprojection error < 2 px at 1080p, strand continuity holds (consecutive bulbs no
  farther apart than ~3x the median spacing, except at strip joins), and the user confirms
  patterns look right on the tree.
- Runtime: a 2-minute 1080p video finishes in under ~15 min on this CPU-only machine.

## Testing

Add `pytest` (dev extra) and a `tests/` directory with the synthetic tests above. Real-data
validation needs a new recording by the user; no 2025 videos are on this machine, so there is
no regression baseline beyond the acceptance checks.

## Risks

- Phone video stabilization warps frames and breaks the rigid camera model. Mitigation:
  recommend turning it off; detect via high SfM residuals and say so.
- Blinking bulbs create unstable SIFT features. COLMAP's RANSAC should cope; if not, mask
  detected bulb blobs out of the keyframes before feature extraction.
- Rolling shutter: a transition can land mid-frame. Mitigated by sampling the middle of
  each slot.
- Dense bulbs near the tree center may cause track swaps. Mitigated by the 2-word
  agreement rule, conflict handling, and RANSAC triangulation.

## Left to the builder

Exact detector and tracker parameters, motion model, keyframe count, matching overlap,
camera model choice, report layout, and internal module boundaries — within the
constraints and acceptance criteria above.
