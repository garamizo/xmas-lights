# Moving-camera bulb calibration — design

Date: 2026-11-19 · Branch: `feat/moving-camera`

## Intent

Make bulb-position calibration easier for the person setting up the tree. Today they flash
the color-code sketch, record 5–8 videos each from a still viewpoint, and run a notebook
cell by cell. After this change they flash a new calibration sketch, walk around the tree
filming with a phone in a normally lit room, and run one command that writes the bulb
coordinates into the firmware header.

## Goals

- One continuous handheld video, camera moving around the tree, is the only input.
- One command: `xmas-calibrate VIDEO [--header PATH]` produces the `cartesian` array (and
  `height`, `diameter`) in the same units and convention as today, plus a visual report
  the user can check at a glance.
- Built-in quality checks decide whether the header is updated; a bad run never silently
  overwrites good coordinates.
- Clear, actionable failure messages ("walk slower", "keep the whole tree in frame",
  "turn on room lights") instead of stack traces.

## Non-goals

- Dark-room calibration (the room is lit; background texture is relied on).
- Real-time or on-device processing; a GUI or phone app.
- Changing the production light patterns in `xmas_light_alexa.ino`.
- Removing the old pipeline: `calibrate_xmas_tree_colorCode`, `core.py`, `ba.py` and
  `notebooks/bundle_adjust_tree.ipynb` stay as they are.
- Joint bundle adjustment of bulbs together with camera poses (v1 keeps SfM poses fixed;
  see Risks).
- A quantitative comparison with the 2025 pipeline: no 2025 videos or ground truth are on
  this machine. Quality is judged by the checks in §9.

## Anti-goals (failure even if it technically works)

- The user must tune thresholds per recording, or edit Python to run it.
- It needs a tripod, printed markers, a measuring tape, or a GPU.
- It silently writes wrong coordinates.

## Constraints and facts from the current code

- 400 bulbs (8 strips x 50), WS2811 via FastLED on an ESP32, data pin 13
  (`Arduino/calibrate_xmas_tree_colorCode/calibrate_xmas_tree_colorCode.ino`).
  `FastLED.show()` for 400 LEDs takes ~12 ms, so the strip can update at most ~80 Hz.
- Current decoding (`core.select_frames`, `filter_frames`, `digits_from_frame`) is
  pixel-wise over a 3.5 s cycle and assumes a still camera. It cannot be reused for a
  moving camera.
- `core.read_video` loads every frame into memory and returns frames only (no timestamps).
  A 2-minute 1080p video is ~22 GB as RGB arrays, so the new pipeline must stream frames.
- `Arduino/xmas_light_alexa/coordinates.h` is not just the array: `#define NUM_LEDS 400`,
  `const float height`, `const float diameter`, the `cartesian[NUM_LEDS][3]` array
  (lines 7–409), then the pattern classes (`AngularPattern`, `LinearPattern`,
  `ExplosionPattern`). `xmas_light_alexa.ino` also defines `NUM_LEDS 400`. A writer must
  replace only the array body and the two constants and keep everything else.
- Coordinate convention (notebook "Normalize" cell): mean-centered, rotated by the PCA
  eigenvectors with the largest-variance axis as z, sign flipped so the tree is wider at
  the bottom, z shifted so the 0.1 % quantile is 0, scaled so the 0.1–99.9 % quantile
  range is 1, then x100 and rounded to `int8_t`.
- Python 3.12; `pycolmap` 4.x ships CPU wheels for cp312 manylinux. Relevant API:
  `extract_features`, `match_sequential` (`SequentialPairingOptions`),
  `match_image_pairs` (`ImportedPairingOptions.match_list_path`), `incremental_mapping`,
  `camera_mode=CameraMode.SINGLE`, camera models `SIMPLE_RADIAL` / `OPENCV`.
- Phones often record variable frame rate (VFR). Frame times must come from container
  presentation timestamps, validated (§3).

## Approaches considered

- **A. Background SfM first, then bulbs (chosen).** COLMAP (via `pycolmap`) recovers camera
  poses and intrinsics from keyframes, using the lit room and the tree's branches. Bulbs are
  tracked and ID-decoded purely in 2D, then triangulated against the known poses. Uses a
  proven tool for the hardest part; adds one dependency; requires a textured, lit room.
- **B. Bulbs only.** Extend today's chain (pairwise essential matrices relative to view 0,
  triangulation, then joint pose/point/focal optimization in `ba.py`) to many frames, using
  decoded bulbs as the only landmarks. No new dependency and works in the dark, but 400
  points on one compact object are weak anchors, opposite sides share few bulbs, drift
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
- 9 ID bits: the protocol supports at most 512 bulbs; the tooling rejects larger counts.
- Word length: 2.4 s at 100 ms slots.
- Invariants (verified for all 400 IDs by Codex; also covered by tests):
  - Every word is unique, and every bulb's longest OFF run is 2 slots, cyclically.
  - Every word has 13 ON and 11 OFF slots (3 preamble + 10 data ON).
  - Preamble slots 0–2 are ON and slot 3 is OFF for every bulb. Each bulb's own preamble
    therefore gives a known ON and a known OFF reference every word.
- Timing comes from `millis()`: `slot = (millis() / SLOT_MS) % 24`; the strip is redrawn
  only when `slot` changes.
- ON color: one primary channel at full brightness, like today's sketch lights every bulb
  in one full primary. White would roughly triple current draw during the all-ON preamble
  and could brown out the supply. Default green (phone sensors are most sensitive to it);
  a `#define` to change it.
- **Single source of truth:** Python (`blinkcode.py`) generates
  `Arduino/calibrate_xmas_tree_binary/code_table.h`, a packed table of the 24-slot words
  for every ID (400 x 3 bytes) plus `NUM_LEDS`, `SLOT_MS` and `WORD_SLOTS`. The sketch only
  reads the table, so the encoding is never hand-mirrored in C++. A test checks the
  committed table matches the Python encoder.

### 2. Pipeline overview

```
video ─> single decode pass (validated timestamps)
          ├─> blob detection ─> 2D tracks + per-frame intensity samples
          │        └─> clock + framing recovery ─> per-track ID decode
          └─> keyframe JPEGs (index/timestamp manifest)
                   └─> pycolmap SfM ─> poses + intrinsics
                                 │
    observations (ID, x, y) at registered keyframes, ON-coverage check (add keyframes)
                                 │
       per-bulb robust triangulation (all candidate tracks per ID) + geometric checks
                                 │
     orientation (camera-path plane) -> normalization -> strip-aware gap fill -> gates
                                 │
                       header / snippet + report + results
```

Modules (names are a proposal; the builder may adjust): `blinkcode.py`, `video.py`,
`tracking.py`, `decode.py`, `sfm.py`, `triangulate.py`, `orient.py`, `export.py`,
`cli.py` (`xmas-calibrate` via `[project.scripts]` in `pyproject.toml`).

### 3. Video input

- Decode the video exactly once, streaming. Every frame gets `(index, t_ms)`; keyframes are
  written as JPEG during the same pass and recorded in a manifest
  `index -> t_ms -> filename`. No seeking, so observations and poses cannot misalign.
- Timestamps: read presentation timestamps (OpenCV FFmpeg backend `CAP_PROP_POS_MSEC`, or
  PyAV if OpenCV's backend does not provide them). Require finite, strictly increasing
  values; otherwise stop with an actionable error ("re-export the video at constant frame
  rate").
- Optional downscale to a max height (default 1080). All pixel thresholds are specified at
  1080p and scale with resolution.

### 4. Bulb tracking (2D)

- Detection per frame: bright compact blobs (local maxima of brightness above the local
  background by a margin; area limits scaled by image diagonal). Lamps, windows and
  reflections pass here; non-blinking ones are rejected by decoding, and blinking
  reflections are handled in §7.
- Prediction uses **local** motion, not one global warp: each track's displacement is
  predicted from the motion of nearby detected bulbs and nearby LK-tracked features within
  a radius (median), since bulbs and background sit at different depths. Prediction
  uncertainty grows with every coasted frame.
- Association: gated assignment (Hungarian) on predicted positions. If a detection falls
  inside two tracks' gates, or a track's gate holds two detections with similar cost, the
  association is ambiguous: end the affected tracks and start new ones (prefer fragments
  over swaps).
- Coasting: a track not detected continues on prediction for up to 3 slot durations, then
  ends. Longer occlusions produce a new track; fragments of the same bulb are merged later
  by ID, not in 2D.
- Intensity sampling: every frame, every live track records peak brightness in a small
  window at its (detected or predicted) position. Samples taken while coasting are marked;
  a coasted sample whose window contains a different track's detection is discarded.

### 5. Clock recovery and ID decoding

- Per-track levels: from each track's samples, estimate an OFF level and an ON level by
  two-class clustering (e.g. 1-D 2-means / Otsu), and a contrast
  `(ON - OFF) / noise`. Tracks below a minimum contrast are not used for the clock and are
  not decoded. (A full-track median is not a valid threshold: words are 13 ON / 11 OFF.)
- Global clock: per frame, compute the fraction of high-contrast tracks currently ON.
  Fit slot period (search ±3 % around `SLOT_MS`) and phase over the whole recording by
  matching the preamble template only (slots 0–2 fully ON, slot 3 fully OFF); data slots
  carry no weight because their ON fraction varies by slot (144–256 of 400). Use frame
  timestamps, so VFR is handled. Require at least 3 complete words and a clear correlation
  peak (best phase beats the next-best phase by a margin); otherwise stop with "clock not
  found". Dropped frames are missing samples (erasures), not errors.
- Timing accuracy requirement: predicted slot boundaries stay within 10 ms of truth across
  the whole recording. Slot samples use only frames in the middle 50 % of the slot.
- Per track, per complete word: re-estimate ON/OFF levels from that word's own preamble
  (slots 0–2 ON, slot 3 OFF), which tracks exposure changes. Each slot value is the median
  of its samples; a slot with no valid sample is an erasure. Reject the word on any
  erasure, invalid Manchester pair, or bad parity.
- Track ID: decode every complete word. Accept the track's ID if at least 1 valid word
  decodes and no valid word disagrees; record the number of agreeing words as confidence.
  If valid words disagree, split the track at the boundary between them and decode the
  pieces separately (likely swap).
- An ID is attached only to the frames of the span its words cover (plus the coasting
  margin), not to the whole track.
- Multiple tracks with the same ID are kept as candidates; the 3D stage resolves them
  (§7). No choice by word count.

### 6. Camera poses (SfM)

- Keyframes: about 200–300, spread over the video. Within each time window pick the
  sharpest frame (variance of Laplacian). Spacing is jittered so that keyframe times do not
  lock to a fixed slot phase.
- Matching: `match_sequential` (overlap ~10), plus explicit pairs via
  `match_image_pairs`: an all-pairs set over a sparse subset (every ~5th keyframe), which
  links laps at different heights and closes the loop without vocabulary-tree detection.
- Mapping: `incremental_mapping` with `CameraMode.SINGLE`, `SIMPLE_RADIAL` by default; the
  builder may switch to `OPENCV` if residuals justify it.
- Model checks: no model → "not enough texture or too fast"; several models → keep the
  largest and report how many keyframes were left out; < 70 % of keyframes registered →
  stop with advice. Angular coverage is checked after orientation (§8).
- ON-coverage: after decoding, for each ID count registered keyframes where some candidate
  track is detected ON. For IDs with fewer than 3 such views or less than the minimum
  baseline angle, add frames where they are ON (preferring frames near registered ones),
  register them by continuing the existing model, and recount. IDs still short are
  reported.
- Pin a tested `pycolmap` version in `pyproject.toml`; a small integration test runs the
  SfM stage on a few synthetic or bundled images to catch API changes.

### 7. Triangulation

- Observations: at each registered keyframe, each candidate track with an actual detection
  (not coasted) inside its decoded span → `(ID, track, x, y)`.
- Residuals are measured in **distorted pixel coordinates**: project candidate 3D points
  through the full COLMAP camera model and compare with the raw detection. Thresholds are
  in pixels at 1080p (inlier ~4 px).
- Per ID: RANSAC over observation pairs whose rays meet at ≥ 5°; candidate points must have
  positive depth in every inlier view. Refine over inliers with Huber least squares, poses
  fixed. Validity: ≥ 3 inlier views, max inlier ray angle ≥ 10°, positive depth everywhere,
  point covariance (from the Jacobian) below a limit. Failures make the ID "missing".
- Reflections and duplicate candidates: if inliers from different candidate tracks support
  two separate 3D points, prefer the point inside the tree hull (near the bulb cloud's
  axis and close to its strand neighbours by index). If neither is clearly better, mark the
  ID "ambiguous" (treated as missing for the gates) and list it in the report.

### 8. Orientation, normalization and output

- Up axis: normal of the plane fitted to the SfM camera centers (the walk path is roughly
  horizontal; two laps at different heights stay parallel). Sign from the mean image-up
  vector (image -y) of the cameras. Cross-check with the bulbs' largest PCA axis; if they
  differ by more than 15°, warn and keep the camera-path axis.
- Tree axis: vertical line through the median x/y of reconstructed bulbs. Angular coverage:
  the camera centers' azimuth span around this axis must be ≥ 270°, else a gate failure
  with "walk all the way around".
- Normalization matches the notebook rules: z = 0 at the 0.1 % quantile of reconstructed
  bulb z; scale so the 0.1–99.9 % z range is 100 units; x/y centered on the tree axis.
  Heading about z stays arbitrary, as today.
- Gap fill (only after normalization, never used for scaling or orientation): missing IDs
  are linearly interpolated from the nearest reconstructed neighbours by index **within
  the same 50-bulb strip**, for gaps of up to 3 bulbs. Gaps at a strip end copy the nearest
  reconstructed bulb in that strip. Longer gaps or a strip with no reconstructed bulb are
  filled the same way but flagged; they always count as missing for the gates.
  Reconstructed and filled counts are reported separately.
- `height` = max z after rounding; `diameter` = 2 x the 95th-percentile radius of the bottom
  20 % of reconstructed bulbs (a new definition; the notebook did not compute it).
- Report `report.png`: 3D bulbs from three angles colored by index (filled bulbs marked),
  top-down camera path, per-bulb views and error, list of missing, filled and ambiguous
  IDs. `results.json` + `results.npz`: raw and normalized points, per-bulb stats, cameras,
  gate results.

### 9. Gates, header writing and exit codes

Structural validation (always enforced, `--force` cannot bypass):
- `--num-bulbs` ≤ 512 and equal to `NUM_LEDS` parsed from the target header.
- Exactly one finite XYZ row per ID; every value within [-128, 127] before conversion
  (out of range is an error, never clamped silently).
- The header contains exactly one `cartesian` array and one each of the `height` and
  `diameter` constants in the expected form; otherwise refuse to edit it.

Quality gates (`--force` may bypass, and the summary says so):
- ≥ 90 % of IDs reconstructed (not filled, not ambiguous).
- Median reprojection error < 2 px at 1080p.
- Camera azimuth coverage ≥ 270°.
- Strand continuity: within each strip, consecutive reconstructed bulbs are no farther
  apart than 3x the median consecutive spacing, for ≥ 95 % of pairs.

Writing:
- Always write `coordinates_snippet.h`, the report and results to the work dir.
- With `--header PATH` and all gates passing (or `--force`): write the new content to a
  temp file in the same directory, `fsync`, copy the original to `PATH.bak`, then
  `os.replace` the temp file onto `PATH`. Only the array body and the two constants
  change; the rest is byte-for-byte identical (verified before replacing).
- Exit codes: 0 success; 2 quality gate failed (snippet written, header untouched);
  1 error (bad input, structural validation failure, SfM or clock failure).

### 10. CLI and work directory

`xmas-calibrate VIDEO [--header PATH] [--work-dir DIR] [--slot-ms 100] [--num-bulbs 400]
[--max-height 1080] [--force]`

- Work dir defaults to `<video-stem>_calib/` next to the video. It caches stage outputs so
  a rerun skips finished work.
- Cache contract: each stage writes its outputs plus a `stage.json` with a fingerprint of
  its inputs (video size, mtime and a hash of the first and last MB; relevant CLI options;
  package version; upstream stage fingerprints). A stage is reused only if its fingerprint
  matches and its completion marker exists (written last, after the outputs). Any mismatch
  reruns that stage and everything downstream.
- Prints a short summary: reconstructed / filled / ambiguous / total, median reprojection
  error, gate results, where files went, exit status.

### 11. Recording guide (README)

Lit room. Flash the binary calibration sketch. Hold the phone upright at 1.5–2.5 m and
keep the whole tree in frame. Walk slowly, about 60–90 s per lap, one full lap, ideally a
second lap at a different height. If the phone allows: 60 fps, video stabilization off,
exposure and focus locked. Avoid mirrors or glass doors facing the tree.

## Testing and acceptance

Development tests (`pytest`, new dev extra, `tests/`):
- Blink code: all IDs round-trip; invariants hold; out-of-range IDs and counts > 512 are
  rejected; the committed `code_table.h` equals the generated table (golden vectors for the
  firmware).
- Decoder on synthetic intensity traces: correct IDs with noise, exposure drift, dropped
  frames, partial words; low-contrast and constant-light traces rejected; flipped bits
  rejected by parity.
- Clock recovery on synthetic timestamps at 30 and 60 fps, VFR jitter, ±1 % clock mismatch:
  slot boundaries within 5 ms over a 3-minute recording; no clock reported when the
  preamble is absent.
- Synthetic video: blinking dots at several depths under a moving projective camera over
  a textured background, with constant-light distractors, a mirrored (blinking) copy of
  part of the tree, branch occlusions and close bulb pairs. ≥ 95 % of visible IDs decoded,
  0 wrong IDs in the final 3D result, mirrored copies resolved or marked ambiguous.
- Triangulation with noisy known cameras: points within noise bounds; low-angle and
  negative-depth cases rejected.
- Orientation: known tilt, sign and handedness recovered, including after int8 rounding.
- Header writer on a copy of the real `coordinates.h`: only the array and two constants
  change; structural failures and write failures leave the original untouched.
- Cache: changed options or video invalidate downstream stages; an interrupted stage is
  rerun.
- pycolmap integration smoke test (§6).

Release validation (manual, by the user):
- One real walk-around recording passes all quality gates.
- Runtime under ~15 min for a 2-minute 1080p video on this CPU-only machine.
- After flashing, the patterns look right on the tree.

## Risks

- Phone video stabilization warps frames and breaks the rigid camera model. Mitigation:
  recommend turning it off; high SfM residuals trigger a hint.
- Blinking bulbs create unstable SIFT features. COLMAP's RANSAC should cope; if not, mask
  detected bulb blobs out of the keyframes before feature extraction.
- Fixed SfM poses: systematic pose errors pass straight into bulb positions. Gates catch
  gross failures; joint refinement is a possible follow-up.
- Rolling shutter: a transition can land mid-frame. Mitigated by sampling the middle of
  each slot.

## Left to the builder

Exact detector and tracker parameters, neighbourhood radius for local motion, keyframe
count and jitter, matching overlap, camera model choice, report layout, and internal module
boundaries, within the constraints, gates and tests above.
