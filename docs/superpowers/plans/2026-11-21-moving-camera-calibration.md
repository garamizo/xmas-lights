# Moving-Camera Bulb Calibration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `xmas-calibrate VIDEO [--header PATH] [--force]` turns one handheld walk-around video of the tree (flashing a new binary blink sketch) into the `cartesian` array, `height` and `diameter` of `coordinates.h`, plus a report.

**Architecture:** One streaming pass over the video tracks bulb blobs in 2D, samples their brightness and saves keyframes. A global clock is fitted from all tracks, and each track's ID is decoded from its Manchester words. pycolmap reconstructs camera poses from the keyframes. Bulbs are triangulated against those fixed poses, oriented with the camera-path plane, normalized, gap-filled per strip, gated, and written into the header.

**Tech Stack:** Python 3.12, numpy, scipy, opencv-python, matplotlib, pycolmap 4.2.1, pytest; Arduino/FastLED for the sketch.

**Spec:** `/home/garamizo/xmas-lights-moving-camera/docs/superpowers/specs/2026-11-19-moving-camera-calibration-design.md` (read it with this plan).

## Global Constraints

- Work in `/home/garamizo/xmas-lights-moving-camera` on `feat/moving-camera`. Never touch the main checkout.
- Setup once: `python3 -m venv .env && .env/bin/pip install -e '.[notebook,dev]'`. Tests: `.env/bin/pytest -q`.
- Leave the old pipeline alone: `core.py`, `ba.py`, `notebooks/bundle_adjust_tree.ipynb` and `Arduino/calibrate_xmas_tree_colorCode/`.
- Blink code: `SLOT_MS = 100`, `WORD_SLOTS = 24`, preamble `ON ON ON OFF`, then 10 Manchester bits: b0..b8 = ID LSB first, b9 = even parity over b0..b8. Bit 1 = `ON OFF`, bit 0 = `OFF ON`. At most 512 bulbs.
- All pixel thresholds are for 1080p. Frames taller than 1080 px are downscaled to 1080 (fixed).
- Coordinate convention: z up; z = 0 at the 0.1 % quantile of reconstructed bulb z; the 0.1–99.9 % z range is 100 units; x/y centered on the tree axis; heading arbitrary; values are `int8_t`.
- Strips are 50 bulbs (`NUM_LED_PER_STRIP = 50`).
- Pixel errors (`BulbFit.rms_px`, the 2 px gate, report) are stored and compared as 1080p-equivalent pixels: raw px × 1080 / image height.
- Bulb count: with `--header H`, the count is `NUM_LEDS` of H, and it must equal `NUM_LEDS` in the firmware table `H.parent.parent / "calibrate_xmas_tree_binary" / "code_table.h"`; both are checked before the video is opened. Without `--header`, the count is 400.
- Expected external failures (OpenCV open/read, pycolmap exceptions, file I/O) are translated to `CalibrationError` at the module that calls them.
- Exit codes: 0 success; 2 quality gate failed (snippet written, header untouched); 1 error.
- Every user-facing failure raises `CalibrationError(message)` with an actionable message. The CLI prints the message, not a traceback.
- New modules only: `blinkcode.py`, `track_decode.py`, `sfm_triangulate.py`, `export.py`, `cli.py`. `CalibrationError` lives in `xmas_lights/__init__.py`.

## Review Focus

1. **The video starts or ends mid-word, or a track starts mid-word.** Expected: partial words are skipped, not misdecoded. Test: `test_decode_track_skips_partial_words` (Task 4).
2. **The phone recording is 4K, 60 fps or variable frame rate.** Expected: it is downscaled to 1080 p and decodes the same, and non-increasing timestamps give a clear error. Tests: `test_read_frames_downscales_and_timestamps`, `test_read_frames_rejects_bad_timestamps` (Task 3), and `test_fit_clock_vfr_60fps` (Task 4).
3. **The target header has a different `NUM_LEDS`, or was hand-edited into an unexpected shape.** Expected: the tool refuses to write and leaves the file byte-identical, even with `--force`. Tests: `test_update_header_rejects_bad_structure` and `test_cli_count_mismatch_not_forced` (Tasks 6 and 7).
4. **The walk did not go all the way around.** Expected: exit code 2, header untouched, snippet and report written. Test: `test_cli_half_orbit_exit_2` (Task 7).
5. **A decoded bulb is never seen ON in a registered keyframe, or a reflection repeats an ID.** Expected: the bulb is "missing" or "ambiguous", nothing crashes, and it shows in the report. Tests: `test_triangulate_missing_and_ambiguous` (Task 5) and `test_gap_fill_rules` (Task 6).

---

## File map

| File | Responsibility |
|---|---|
| `src/xmas_lights/__init__.py` | add `CalibrationError` |
| `src/xmas_lights/blinkcode.py` | code constants, `encode`, `decode`, `code_table_h`, `python -m` table generator |
| `Arduino/calibrate_xmas_tree_binary/calibrate_xmas_tree_binary.ino` + `code_table.h` | the blink sketch and generated table |
| `src/xmas_lights/track_decode.py` | `read_frames`, `detect_blobs`, `scan_video` (tracking + keyframes), `fit_clock`, `decode_track`, `assign_ids` |
| `src/xmas_lights/sfm_triangulate.py` | `run_sfm`, `observations`, `triangulate` |
| `src/xmas_lights/export.py` | `orient`, `normalize`, `coverage_deg`, `gap_fill`, `evaluate_gates`, `to_int8`, `tree_dims`, `parse_num_leds`, `update_header`, `write_header_atomic`, `snippet`, `save_outputs` |
| `src/xmas_lights/cli.py` | `main(argv) -> int` |
| `tests/synth.py` | synthetic scene and video generator shared by the tests |
| `tests/test_*.py` | one test file per module |
| `pyproject.toml`, `README.md`, `CLAUDE.md` | deps, entry point, recording guide |

---

### Task 1: Blink code, firmware table and sketch

**Files:**
- Modify: `pyproject.toml` (add `"pycolmap==4.2.1"` to dependencies; `dev = ["pytest"]` extra; `[project.scripts] xmas-calibrate = "xmas_lights.cli:main"`; `[tool.pytest.ini_options] markers = ["slow: real SfM end-to-end"]`), `src/xmas_lights/__init__.py`
- Create: `src/xmas_lights/blinkcode.py`, `Arduino/calibrate_xmas_tree_binary/calibrate_xmas_tree_binary.ino`, `Arduino/calibrate_xmas_tree_binary/code_table.h` (generated), `tests/test_blinkcode.py`

**Interfaces:**
- Produces:
  - `xmas_lights.CalibrationError(Exception)`
  - `blinkcode.SLOT_MS: int = 100`, `WORD_SLOTS: int = 24`, `PREAMBLE: tuple = (1, 1, 1, 0)`, `MAX_BULBS: int = 512`
  - `encode(bulb_id: int) -> np.ndarray`: shape (24,), dtype bool, slot 0 = first preamble slot. Raises `ValueError` outside `0 <= id < 512`.
  - `decode(slots: Sequence[bool]) -> int | None`: 24 slots aligned to the preamble. Returns None for a wrong preamble, an invalid Manchester pair, or bad parity.
  - `code_table_h(num_bulbs: int) -> str`: C header text. Raises `ValueError` if `num_bulbs > 512`.
  - CLI: `python -m xmas_lights.blinkcode OUT_PATH [NUM_BULBS]` (default 400) writes the table.

- [ ] **Step 1: Set up the worktree env and write the failing tests** in `tests/test_blinkcode.py`:
  - `test_roundtrip_all_ids`: `decode(encode(i)) == i` for i in 0..511.
  - `test_invariants`: for every i < 400, `encode(i)[:4]` equals `[1,1,1,0]`; `encode(i).sum() == 13`; the longest cyclic OFF run (over the word concatenated with itself) is ≤ 2; all 400 words are distinct.
  - `test_bit_layout`: `encode(1)[4:6]` equals `[1,0]` (b0 = 1); `encode(0)[4:24]` equals `[0,1]*10` (all bits 0, parity 0); for `encode(3)`, b9 = parity of two ones = 0, so `[22:24] == [0,1]`.
  - `test_decode_rejects`: flipping any single data slot of `encode(5)` gives None; a wrong preamble gives None.
  - `test_range_errors`: `encode(-1)`, `encode(512)` and `code_table_h(513)` raise `ValueError`.
  - `test_committed_table_matches`: the text of `Arduino/calibrate_xmas_tree_binary/code_table.h` equals `code_table_h(400)`.

- [ ] **Step 2: Run** `.env/bin/pytest tests/test_blinkcode.py -q`. Expected: FAIL (module missing).

- [ ] **Step 3: Implement `blinkcode.py`.** Table packing: `const uint8_t CODE_TABLE[NUM_LEDS][3]`. Bit `s % 8` of byte `s // 8` is slot `s`. The header also defines `NUM_LEDS`, `SLOT_MS` and `WORD_SLOTS` and carries a comment that it is generated and must not be edited. Add `CalibrationError` to `__init__.py`. Generate `code_table.h` with the module CLI.

- [ ] **Step 4: Write the sketch.** Copy the defines from the colorCode sketch (`DATA_PIN 13`, `BRIGHTNESS 255`, WS2811 RGB, `TypicalLEDStrip`). Add `#include "code_table.h"`, `#define CODE_COLOR CRGB(0, 255, 0)`, and add a comment explaining why green and not white (current draw during the all-ON preamble). In `loop()`: `uint8_t slot = (millis() / SLOT_MS) % WORD_SLOTS;`. Redraw only when `slot` changes: LED i is `CODE_COLOR` if `(CODE_TABLE[i][slot >> 3] >> (slot & 7)) & 1`, else black, then `FastLED.show()`. No other logic.

- [ ] **Step 5: Run** `.env/bin/pytest tests/test_blinkcode.py -q`. Expected: all pass. arduino-cli is not installed, so the user compiles and flashes the sketch (listed in the final report).

- [ ] **Step 6: Commit** `feat: binary Manchester blink code, generated firmware table and sketch`.

---

### Task 2: Camera poses with pycolmap

**Files:**
- Create: `src/xmas_lights/sfm_triangulate.py`, `tests/test_sfm.py`

**Interfaces:**
- Consumes: `CalibrationError`. Keyframes arrive as `list[tuple[int, float, str]]` (frame index, t_ms, file name); Task 3's `Scan.keyframes` produces exactly this. This task runs before tracking so SfM feasibility is known early.
- Produces:
  - `@dataclass Cameras`: `camera: pycolmap.Camera`, `poses: dict[int, np.ndarray]` (frame index → (3,4) cam_from_world), `n_keyframes: int`.
  - `run_sfm(keyframes: list[tuple[int, float, str]], image_dir: Path, work_dir: Path) -> Cameras`.
  - `camera_centers(cams: Cameras) -> np.ndarray (M,3)` and `camera_ups(cams: Cameras) -> np.ndarray (M,3)` (world direction of image -y), both in sorted frame order.

- [ ] **Step 1: Write the failing tests** in `tests/test_sfm.py`:
  - `test_run_sfm_smoke`: render 40 images of a textured box (three noise-textured faces, using `cv2.warpPerspective` per face) from cameras on a 90° arc. Run `run_sfm`. At least 80 % of the images are registered, and the relative camera-center distances match the truth up to scale (Procrustes with scale, error < 5 %).
  - `test_run_sfm_too_few`: 5 blank images → `CalibrationError` whose message contains "texture".

- [ ] **Step 2: Run** `.env/bin/pytest tests/test_sfm.py -q`. Expected: FAIL.

- [ ] **Step 3: Implement `run_sfm`** with the pycolmap 4.2.1 API:
  - `extract_features(db, image_dir, image_names=[...], camera_mode=CameraMode.SINGLE, reader_options=ImageReaderOptions(camera_model="SIMPLE_RADIAL"))`.
  - `match_sequential(db, pairing_options=SequentialPairingOptions(overlap=10))`.
  - `match_image_pairs(db, pairing_options=ImportedPairingOptions(match_list_path=...))` listing all pairs among every 5th keyframe.
  - `incremental_mapping(db, image_dir, work_dir / "sparse")`. Pick the model with the most registered images.
  - Poses come from `image.cam_from_world().matrix()`.
  - If the model's mean reprojection error exceeds 2 px, print a hint to turn off video stabilization.
  - Errors (any pycolmap exception is also wrapped as `CalibrationError` with the same advice):
    - No model → "not enough texture or the camera moved too fast".
    - Fewer than 70 % registered → the same advice plus the percentage.
    - More than one model → log how many keyframes were left out.

- [ ] **Step 4: Run** `.env/bin/pytest tests/test_sfm.py -q`. Expected: pass.

- [ ] **Step 5: Commit** `feat: keyframe SfM with pycolmap`.

---

### Task 3: Video reading, blob detection, tracking and keyframes

**Files:**
- Create: `src/xmas_lights/track_decode.py`, `tests/synth.py`, `tests/test_tracking.py`

**Interfaces:**
- Consumes: `CalibrationError`, `blinkcode.encode`, `SLOT_MS`, `WORD_SLOTS`.
- Produces (`track_decode.py`):
  - `read_frames(path: str | Path, max_height: int = 1080) -> Iterator[tuple[int, float, np.ndarray]]`: yields `(index, t_ms, bgr)`. Uses `CAP_PROP_POS_MSEC` after each `read()`. Raises `CalibrationError` if a timestamp is non-finite or not strictly increasing ("re-export the video at constant frame rate"), or if the file cannot be opened.
  - `detect_blobs(gray: np.ndarray) -> np.ndarray`: (K, 2) float xy of bright compact blobs, as local maxima above the local background (a top-hat or blurred-difference margin). Area limits scale with the image diagonal.
  - `@dataclass Track`: `frames: np.ndarray[int]`, `t_ms: np.ndarray[float]`, `xy: np.ndarray (F,2)`, `detected: np.ndarray[bool]`, `intensity: np.ndarray[float]` (NaN = discarded sample).
  - `@dataclass Scan`: `tracks: list[Track]`, `frame_t_ms: np.ndarray` (one per frame), `keyframes: list[tuple[int, float, str]]` (frame index, t_ms, file name in the keyframe dir), `image_size: tuple[int, int]` (w, h after downscale).
  - `scan_video(path, keyframe_dir: Path, n_keyframes: int = 250, seed: int = 0) -> Scan`: a single streaming pass.
- Produces (`tests/synth.py`):
  - `@dataclass Scene`: `points: np.ndarray (N,3)`, `K: np.ndarray (3,3)`, `size: (w,h)`, `poses: list[np.ndarray (3,4)]` (cam_from_world per frame), `t_ms: np.ndarray`, `word_offset_ms: float`.
  - `make_scene(n_bulbs=100, seconds=30.0, fps=30.0, orbit_deg=360.0, size=(960, 540), seed=0) -> Scene`: bulbs on a cone (height 2, base radius 0.7, ID order spiralling up like a strand). The camera orbits at radius 3 and height 1, looking at the axis with a slight random wobble, and is upright (image -y close to world +z).
  - `render_video(scene, path, distractor=True, mirror=False, room=False) -> None`: writes a constant-frame-rate mp4 (`mp4v`); VFR is tested on traces and by monkeypatching timestamps, not through the container. Background: a far textured plane by homography, or with `room=True` four noise-textured walls and a floor (only planes whose corners are all in front of the camera are drawn) so SfM has texture all around an orbit. Each bulb is a Gaussian dot, ON or OFF from `encode(id)` at `slot = floor((t - word_offset_ms) / SLOT_MS) % 24`. Optional extras: one constant bright distractor dot, and with `mirror=True` a blinking copy of 10 bulbs reflected in a vertical plane.

- [ ] **Step 1: Write the failing tests** in `tests/test_tracking.py`:
  - `test_read_frames_downscales_and_timestamps`: a 2 s, 1920x1440 synthetic video gives frames 1080 px high, with increasing `t_ms` within 1 ms of `i * 1000/30`.
  - `test_read_frames_rejects_bad_timestamps`: monkeypatch `cv2.VideoCapture.get` to return a repeated timestamp. Expect `CalibrationError` whose message contains "constant frame rate".
  - `test_detect_blobs_finds_dots`: 20 Gaussian dots on a noise background give 20 detections within 1 px; a flat image gives 0.
  - `test_scan_tracks_bulbs_through_off_slots`: `make_scene(n_bulbs=40, seconds=10, orbit_deg=40)` (`word_offset_ms` fixed so the video holds ≥ 3 complete words) rendered with a distractor. At least 90 % of bulbs that are always in view have one track covering at least 80 % of the frames. Track positions are within 2 px of the truth projection on detected frames.
  - `test_scan_keyframes_not_phase_locked`: 250 keyframes from a 60 s scene. Their slot phases `((t - offset) / SLOT_MS) % 24` cover all 24 values. Every keyframe file exists.

- [ ] **Step 2: Run** `.env/bin/pytest tests/test_tracking.py -q`. Expected: FAIL.

- [ ] **Step 3: Implement.**
  - **Tracker:**
    - Prediction uses local motion: the median displacement of detections matched in the previous frame within a radius (default 80 px at 1080p), or of LK-tracked corners when too few are nearby.
    - The gate grows with each coasted frame.
    - Assignment uses Hungarian matching on the gated cost.
    - Ambiguous associations end the affected tracks. Ambiguous means a detection inside two gates, or two detections in one gate within 20 % cost of each other.
    - A track coasts at most 3 × `SLOT_MS` of time, then ends.
  - **Intensity:** every frame, every live track samples the peak gray value in a 5×5 window (at 1080p) at its position. A coasted sample whose window contains another track's detection becomes NaN.
  - **Keyframes:**
    - Window length = estimated duration / `n_keyframes`.
    - Each window boundary gets uniform random jitter of ±30 % of the window length (`numpy.random.default_rng(seed)`).
    - Keep the sharpest frame (variance of Laplacian) per window and write it as JPEG quality 95 when the window closes.
    - Name files `f{index:06d}.jpg`.

- [ ] **Step 4: Run** `.env/bin/pytest tests/test_tracking.py -q`. Expected: pass.

- [ ] **Step 5: Commit** `feat: streaming bulb tracking with keyframe capture`.

---

### Task 4: Clock recovery and ID decoding

**Files:**
- Modify: `src/xmas_lights/track_decode.py`
- Create: `tests/test_decode.py`

**Interfaces:**
- Consumes: `Track`, `Scan`, `blinkcode.*`.
- Produces:
  - `@dataclass Clock`: `period_ms: float` and `t0_ms: float` (start of some word's slot 0). Methods: `slot_of(t_ms) -> np.ndarray[int]` (absolute slot index, word k starts at slot 24k), `slot_frac(t_ms) -> np.ndarray[float]` (position within the slot, 0..1).
  - `track_levels(intensity: np.ndarray) -> tuple[float, float, float]`: returns `(off, on, contrast)`. Uses 1-D two-class Otsu over the finite samples; `contrast = (on - off) / noise`, where noise is the pooled within-class standard deviation.
  - `fit_clock(tracks: list[Track], min_contrast: float = 4.0) -> Clock`:
    - Search a period within ±3 % of `SLOT_MS` and a phase.
    - Score = mean over frames in preamble slots of `|on_frac - template|` turned into agreement `1 - mean_abs_err`, where `on_frac` is the per-frame ON fraction of high-contrast tracks and the template is slot 0–2 → 1, slot 3 → 0 (data slots ignored).
    - Raise `CalibrationError("clock not found: ...")` if fewer than 3 complete words are covered, or the best score does not beat the best **distinct** peak by a margin. The distinct peak is the best phase at least 2 slots (cyclic) from the winner, and the margin is `best - runner_up ≥ 0.2`.
  - `decode_track(track: Track, clock: Clock) -> list[tuple[int, int | None]]`:
    - Returns `(window_start_slot, id_or_None)` for every 24-slot window fully inside the track's span, stepped by 24 slots from the track's first complete slot (windows need not align to a word start). Each window is rotated by its known clock phase (`window_start_slot % 24`) so the preamble comes first, then decoded; a bulb's words repeat, so any 24 consecutive slots hold the whole word.
    - Slot value = median of the samples in the middle 50 % of the slot (`0.25 ≤ slot_frac < 0.75`).
    - Threshold = midpoint of that word's preamble ON (slots 0–2) and OFF (slot 3) levels.
    - A slot without samples is an erasure, which makes the word None.
  - `@dataclass DecodedTrack`: `track: Track`, `bulb_id: int`, `t0_ms: float`, `t1_ms: float` (the span covered by its valid words, widened by 3 × `SLOT_MS`), `n_words: int`.
  - `assign_ids(tracks: list[Track], clock: Clock, num_bulbs: int, min_contrast: float = 4.0) -> list[DecodedTrack]`: skip tracks with `track_levels` contrast < `min_contrast` before decoding. Accept a track if it has ≥ 1 valid word, all valid words agree, and the id < `num_bulbs`. Reject it if the words disagree. Several tracks may share an ID.

- [ ] **Step 1: Write the failing tests** in `tests/test_decode.py`. Build synthetic tracks directly: intensity from `encode(id)` sampled at frame times, ON = 200 and OFF = 30, plus Gaussian noise of σ 5.
  - `test_track_levels_not_median`: levels from a full 13 ON / 11 OFF word are within 10 of (30, 200). A full-track median threshold would fail; this pins the per-word rule.
  - `test_fit_clock_30fps`: 200 tracks, 3 minutes, true period ±1 % off nominal (run both signs), random t0. Recovered slot boundaries are within 5 ms of the truth over the whole 3 minutes.
  - `test_fit_clock_perfect_signal_plateau`: noiseless 30 fps traces still yield a clock (neighbouring 1 ms phases score the same; that must not trigger "clock not found").
  - `test_fit_clock_vfr_60fps`: same at 60 fps, with frame times jittered by ±4 ms and 2 % of frames dropped (trace-level VFR).
  - `test_fit_clock_rejects_no_preamble`: tracks with random blinking → `CalibrationError` containing "clock not found".
  - `test_decode_track_exposure_drift`: ON/OFF levels ramp ×0.5 over the track. All complete words decode correctly.
  - `test_decode_track_skips_partial_words`: a track spanning 1.3 words (starting mid-word) decodes exactly one 24-slot window correctly; a track spanning only 20 slots returns no windows.
  - `test_decode_dense_scene_floor`: `make_scene(n_bulbs=100, seconds=60, orbit_deg=360)` through `scan_video`, `fit_clock` and `assign_ids`: ≥ 75 % of bulbs get at least one accepted track and 0 accepted tracks carry a wrong ID (regression floor for fragmentation; the 90 % gate is judged on real footage).
  - `test_decode_track_parity_and_erasure`: one flipped data slot → that word is None; removing the samples of one slot → None.
  - `test_assign_ids_rules`: a constant-light track is rejected. A valid-looking word at 5 % of normal amplitude (contrast < 4) is rejected. A track whose two words decode to 7 and 9 is rejected. Two tracks both decoding 7 are both kept.
  - `test_end_to_end_synthetic_video`: run `scan_video`, `fit_clock` and `assign_ids` on the 10 s fixture of `test_scan_tracks_bulbs_through_off_slots` with a distractor. Expect ≥ 95 % of IDs visible for ≥ 2 full words decoded, 0 tracks with a wrong ID (checked against the nearest truth projection), and no distractor track accepted.

- [ ] **Step 2: Run** `.env/bin/pytest tests/test_decode.py -q`. Expected: FAIL.

- [ ] **Step 3: Implement** the interfaces above. For the clock, search phase on a 1 ms grid over one word for each candidate period (0.1 % steps), then refine with `scipy.optimize.minimize_scalar` on the period.

- [ ] **Step 4: Run** `.env/bin/pytest tests/test_decode.py tests/test_tracking.py -q`. Expected: pass.

- [ ] **Step 5: Commit** `feat: global clock recovery and per-track Manchester ID decoding`.

---

### Task 5: Triangulation

**Files:**
- Modify: `src/xmas_lights/sfm_triangulate.py`
- Create: `tests/test_triangulate.py`

**Interfaces:**
- Consumes: `Cameras`, `DecodedTrack`.
- Produces:
  - `observations(decoded: list[DecodedTrack], frame_indices: Iterable[int]) -> dict[int, list[tuple[int, int, float, float]]]`: for each bulb id, `(frame_index, track_number, x, y)` for each frame in `frame_indices` where that track was detected (not coasted) and `t0_ms ≤ t ≤ t1_ms`.
  - `@dataclass BulbFit`: `status: str` (`"ok" | "missing" | "ambiguous"`), `n_views: int`, `rms_px: float` (1080p-equivalent), `max_angle_deg: float`.
  - `triangulate(obs, cams: Cameras, num_bulbs: int) -> tuple[np.ndarray (num_bulbs,3) with NaN, list[BulbFit]]`.

- [ ] **Step 1: Write the failing tests** in `tests/test_triangulate.py`. Use 30 synthetic cameras on a 120° arc, a `SIMPLE_RADIAL` camera with k = 0.05, projection with `camera.img_from_cam`, 0.5 px noise, and 10 % outlier observations moved by 30 px.
  - `test_triangulate_accuracy`: 100 points recovered within 0.01 of their 3-unit scene size; `rms_px < 1.0` for all; status `"ok"`.
  - `test_triangulate_rejects_weak_geometry`: one point seen by 3 cameras 1° apart → `"missing"`. Observations for a point behind the cameras (projected by hand as `K @ (X/z)` with negative z, since `img_from_cam` rejects them) → `"missing"`.
  - `test_triangulate_missing_and_ambiguous`: an id with no observations → `"missing"` with NaN. An id whose observations come from two tracks consistent with two points 0.5 apart, each with ≥ 3 views → `"ambiguous"` with NaN.
  - `test_observations_respects_span_and_detection`: coasted frames and frames outside `[t0_ms, t1_ms]` are excluded.

- [ ] **Step 2: Run** `.env/bin/pytest tests/test_triangulate.py -q`. Expected: FAIL.

- [ ] **Step 3: Implement.**
  - **RANSAC:** over observation pairs whose rays meet at ≥ 5°, solved by DLT on rays from `camera.cam_from_img` (returns (N,2) normalized points; append 1 for the ray). Inliers have a reprojection error ≤ 4 px × (image height / 1080), measured in distorted pixels via `img_from_cam`, and positive depth.
  - **Refinement:** `scipy.optimize.least_squares(loss="huber", f_scale=1.0)` over the inliers, with poses fixed.
  - **Validity:** ≥ 3 inlier views, max ray angle ≥ 10°, positive depth everywhere, and the largest standard deviation from `(JᵀJ)⁻¹·σ²` below 2 % of the scene scale. The scene scale is the median distance between camera centers.
  - **Ambiguous:** after removing the winner's inliers, a second RANSAC finds another point with ≥ 3 inliers more than 10 × that standard deviation away.

- [ ] **Step 4: Run** `.env/bin/pytest tests/test_triangulate.py -q`. Expected: pass.

- [ ] **Step 5: Commit** `feat: robust per-bulb triangulation with geometric validity checks`.

---

### Task 6: Orientation, normalization, gap fill, gates and header writing

**Files:**
- Create: `src/xmas_lights/export.py`, `tests/test_export.py`

**Interfaces:**
- Consumes: points and `BulbFit` from Task 5; `camera_centers`, `camera_ups`.
- Produces:
  - `orient(points: np.ndarray, centers: np.ndarray, ups: np.ndarray) -> tuple[np.ndarray (3,3) R_tree_from_world, str | None warning]`:
    - The up axis is the normal of a least-squares plane through `centers`, signed toward the mean of `ups`.
    - Warn if it is more than 15° from the bulbs' largest PCA axis, and keep the camera axis.
  - `normalize(points_world: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]`: returns tree-unit points (NaN rows preserved) and the full world→tree similarity as a (4,4) matrix, which is then applied to the camera centers. `orient` and `normalize` raise `CalibrationError("too few bulbs reconstructed ...")` below 10 finite points, or when the 0.1–99.9 % z range is ~0.
  - `coverage_deg(centers_tree: np.ndarray) -> float`: 360 minus the largest gap between the sorted camera-center azimuths around the z axis.
  - `gap_fill(points: np.ndarray, per_strip: int = 50) -> tuple[np.ndarray, np.ndarray filled_mask, np.ndarray flagged_mask]`: implements spec §8. Linear interpolation inside a strip for gaps ≤ 3. A strip end copies the nearest bulb. Longer gaps, or a strip with nothing reconstructed, are filled the same way but flagged. A strip with nothing reconstructed uses the global median.
  - `evaluate_gates(fits: list[BulbFit], points_tree: np.ndarray, coverage: float, per_strip: int = 50) -> list[tuple[str, bool, str]]`: the four quality gates of spec §9, with the exact thresholds 90 %, 2 px, 270° and 3× / 95 %.
  - `tree_dims(cart: np.ndarray, reconstructed: np.ndarray[bool]) -> tuple[float, float]`: `height = max z` of the rounded `cart`; `diameter = 2 × 95th-percentile radius of the bottom 20 % of reconstructed bulbs` (filled bulbs excluded).
  - `to_int8(points: np.ndarray) -> np.ndarray[int8]`: rounds. Raises `CalibrationError` on non-finite values or values outside [-128, 127].
  - `parse_num_leds(text: str) -> int`.
  - `update_header(text: str, cart: np.ndarray[int8], height: float, diameter: float) -> str`:
    - Replaces only the `const float height = ...;` and `const float diameter = ...;` values and the body of `const int8_t cartesian[NUM_LEDS][3] = { ... };`.
    - Raises `CalibrationError` unless each of the three occurs exactly once and `len(cart) == parse_num_leds(text)`.
    - Asserts that the text outside the replaced spans is byte-identical.
    - Rows are formatted like today: `    {x, y, z},` with no comma after the last row.
  - `snippet(cart, height, diameter) -> str`.
  - `write_header_atomic(path: Path, text: str) -> None`: temp file in the same directory, `fsync`, copy the original to `path.with_suffix(path.suffix + ".bak")`, then `os.replace`. Any `OSError` removes the temp file and raises `CalibrationError`; the original is never modified before `os.replace`.

- [ ] **Step 1: Write the failing tests** in `tests/test_export.py`:
  - `test_orient_recovers_tilt`: a cone of points plus cameras on a circle, all rotated by a random rotation. The recovered z is within 2° of the cone axis, pointing from base to apex. After `normalize` and `to_int8`, the base is at z ∈ [-1, 1], the top z is in [99, 101], and x/y are centered within 2 units.
  - `test_orient_warns_on_disagreement`: tilting the cameras' plane by 30° returns a warning string.
  - `test_tree_dims_ignores_filled`: a filled bottom strip of repeated far-out points does not change `diameter`.
  - `test_orient_too_few_points`: 5 finite points → `CalibrationError`.
  - `test_coverage_deg`: centers at azimuths 0..180 → about 180; a full circle → > 350.
  - `test_gap_fill_rules`: a gap of 2 is interpolated and not flagged; a gap of 5 is filled and flagged; a missing strip end copies its neighbour; an all-NaN strip is flagged; nothing leaks across the 50-bulb boundary.
  - `test_gates`: build cases that pass and fail each gate, including strand continuity with one jump of 10× the median spacing in 49 pairs (still ≥ 95 % → pass) and one with 5 jumps (fail).
  - `test_to_int8_range`: a value of 128.4 raises; NaN raises; -128 passes.
  - `test_update_header_real_file`: on the real `Arduino/xmas_light_alexa/coordinates.h` text with a new 400-row array, everything from `class AngularPattern` to the end is byte-identical, and the `height`/`diameter` values changed.
  - `test_update_header_rejects_bad_structure`: a header with `NUM_LEDS 399`, two `cartesian` arrays, or a missing `diameter` raises `CalibrationError`.
  - `test_write_header_atomic`: the `.bak` equals the old content and the new file equals the new text. If the temp write, `os.fsync`, the backup copy or `os.replace` is monkeypatched to raise `OSError`, a `CalibrationError` is raised, the original file is unchanged and no temp file is left.

- [ ] **Step 2: Run** `.env/bin/pytest tests/test_export.py -q`. Expected: FAIL.

- [ ] **Step 3: Implement** the interfaces above.

- [ ] **Step 4: Run** `.env/bin/pytest tests/test_export.py -q`. Expected: pass.

- [ ] **Step 5: Commit** `feat: orientation, normalization, gap fill, quality gates and safe header writer`.

---

### Task 7: CLI, report and end-to-end tests

**Files:**
- Create: `src/xmas_lights/cli.py`, `tests/test_cli.py`
- Modify: `src/xmas_lights/export.py` (add `save_outputs`)

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `export.save_outputs(out_dir: Path, r: dict) -> None`. `r` keys: `cart` (int8 N×3), `height`, `diameter`, `points_world` (N×3 raw, NaN), `points_tree` (N×3 float, before fill), `fits` (list[BulbFit]), `filled`, `flagged` (bool N), `centers_tree` (M×3), `camera_params` (pycolmap model name + params), `poses` (frame index → 3×4), `gates`. Writes `coordinates_snippet.h`, `report.png`, `results.json` and `results.npz`.
    - `report.png` (matplotlib, Agg backend): bulbs from 3 azimuths colored by index, filled bulbs marked with `x`, a top-down camera path, a bar chart of views and error per bulb, and text listing the missing, filled and ambiguous IDs plus the gate results.
    - `results.json`: per-bulb status, views, rms, filled and flagged flags, the gates, and the camera model and params.
    - `results.npz`: `points_world`, `points_tree`, `cart`, `centers_tree`, `pose_frames`, `poses`.
  - `cli.main(argv: list[str] | None = None) -> int` with argparse `VIDEO [--header PATH] [--force]`.
    - Output dir `<video-stem>_calib/` next to the video, cleared at start; keyframes go in `keyframes/`.
    - Bulb count per Global Constraints (header vs firmware table, checked before opening the video). Must be ≤ 512.
    - Order: scan → clock → ids → SfM → observations on registered keyframes → triangulate → orient → normalize → coverage → gap fill → int8 → gates → outputs → header.
    - Print one summary block: reconstructed / filled / ambiguous / total, median rms, each gate ✓/✗, output paths, exit status.
    - `CalibrationError` → print the message to stderr, return 1. A gate failure without `--force` → return 2 and leave the header untouched. `--force` never bypasses `CalibrationError`.

- [ ] **Step 1: Write the failing tests** in `tests/test_cli.py`.
  - Stub `run_sfm` with monkeypatch on `xmas_lights.cli.run_sfm`. The stub returns `Cameras` built from the synthetic scene's true poses for the keyframe indices it is given, with a `SIMPLE_RADIAL` camera and k = 0.
  - Each test builds a tmp tree `Arduino/xmas_light_alexa/coordinates.h` (the real file with `#define NUM_LEDS` set to the scene's bulb count) and `Arduino/calibrate_xmas_tree_binary/code_table.h` = `code_table_h(n_bulbs)`.
  - `test_cli_full_orbit_writes_header`: `make_scene(n_bulbs=100, seconds=30, orbit_deg=360)` rendered with a distractor. Expect:
    - `main([video, "--header", h])` returns 0, and `h.bak` exists.
    - ≥ 90 % of the bulbs have status ok.
    - After the best rotation about z, the header positions match the truth (normalized the same way) within 3 units for 95 % of the bulbs.
    - The pattern classes in the header are unchanged.
  - `test_cli_half_orbit_exit_2`: `orbit_deg=150`. Returns 2, the header is byte-identical, and `coordinates_snippet.h`, `report.png` and `results.json` exist. With `--force` it returns 0 and the header changes.
  - `test_cli_count_mismatch_not_forced`: header `NUM_LEDS` 401 with a 100-bulb firmware table → returns 1 even with `--force`, before the video is opened (pass a nonexistent video path); the header is unchanged.
  - `test_cli_sfm_failure_message`: `run_sfm` stubbed to raise `CalibrationError("not enough texture ...")` → returns 1; stderr contains "texture" and no "Traceback".
  - `test_cli_real_sfm_handoff` (`@pytest.mark.slow`, no stub): `make_scene(n_bulbs=50, seconds=20, orbit_deg=120)` rendered with `room=True`, run without `--header`. Returns 2 (coverage gate) or 0; ≥ 80 % of bulbs ok; positions match the truth within 5 units after a similarity alignment. This proves real SfM output, estimated intrinsics and the keyframe-name → frame mapping line up with the decoded tracks.

- [ ] **Step 2: Run** `.env/bin/pytest tests/test_cli.py -q`. Expected: FAIL.

- [ ] **Step 3: Implement** `cli.py` and `save_outputs`.

- [ ] **Step 4: Run the full suite** `.env/bin/pytest -q`. Expected: all pass.

- [ ] **Step 5: Commit** `feat: xmas-calibrate CLI with report, gates and end-to-end tests`.

---

### Task 8: Docs

**Files:**
- Modify: `README.md` (new "Usage" first: flash `calibrate_xmas_tree_binary`, record, run `xmas-calibrate video.mp4 --header Arduino/xmas_light_alexa/coordinates.h`, exit codes, `report.png`; the recording guide from spec §11 verbatim in substance; the old static-video notebook flow kept as "Legacy calibration"), `CLAUDE.md` (layout gets the new modules and sketch; the pipeline section describes the new flow; tests are `.env/bin/pytest -q`; regenerate `code_table.h` with `python -m xmas_lights.blinkcode` after changing the code)

- [ ] **Step 1: Edit both files.**
- [ ] **Step 2: Run** `.env/bin/pytest -q` and `.env/bin/xmas-calibrate --help`. Expected: tests pass, and the help shows `VIDEO`, `--header` and `--force`.
- [ ] **Step 3: Commit** `docs: moving-camera calibration usage and recording guide`.

---

## Manual release validation (user, after the plan)

1. Flash `Arduino/calibrate_xmas_tree_binary`.
2. Record one walk-around following the README guide.
3. Run `xmas-calibrate` on the recording. Expected: exit 0, all gates pass, and under ~15 min for a 2-minute 1080p video.
4. Flash `xmas_light_alexa` and check that the patterns look right on the tree.
