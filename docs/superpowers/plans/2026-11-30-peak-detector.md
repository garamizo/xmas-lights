# Peak + Colour Bulb Detector Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the connected-component blob detector with a brightness-peak detector that keeps only bulb-coloured (green-glow) peaks, so calibration survives lit rooms and bad exposure.

**Architecture:** `_detect_blobs` in `src/xmas_lights/track_decode.py` takes the BGR frame: top-hat peaks on a lightly blurred gray image, a green-glow ring test, non-maximum suppression over the eligible peaks, and a merged flag from the shape of each peak's bright core. `scan_video` passes the BGR frame; tracking, sampling and decoding are unchanged. The synthetic renderer draws bulbs in the sketch's green so every pipeline test keeps exercising the real detector.

**Tech Stack:** Python 3, NumPy, OpenCV (`cv2`), SciPy `cKDTree`, pytest.

**Spec:** `docs/superpowers/specs/2026-11-30-peak-detector-design.md`

## Global Constraints

- Work in `/home/garamizo/xmas-lights/.worktrees/peak-detector` on `feat/peak-detector`; never touch the main checkout.
- Pixel constants are for 1080p and scale with `a = min(h, w) / 1080`; areas with `a²`.
- `_detect_blobs(bgr)` is stateless: its output depends on its input only.
- Same result for a frame and its transpose (portrait).
- Merged contract unchanged: merged detection keeps its position, its intensity sample is NaN; `Scan.merged_fraction` and the CLI "merged blobs" line keep their meaning; no edits to `sfm_triangulate.py` or `cli.py`.
- Colour test is tied to the sketch's `CODE_COLOR CRGB(0, 255, 0)`; comment both places.
- Never subclass cv2 native types.
- No tracking changes (tentative tracks, gates, stitching are out of scope).
- Scan must not get meaningfully slower than `master` on the real video.
- Tests: `.env/bin/pytest -q` (all, including `slow`); `-m "not slow"` while iterating.

## Review Focus

1. Camera white balance warm or cool: a green bulb filmed with R boosted 1.3x must still pass the colour test (test in Task 2).
2. Close-up bulb whose saturated core is a large plateau: one detection, not flagged merged (test in Task 2).
3. Peak within a few pixels of the image border: ring sampling clipped, no crash, still detected (test in Task 2).
4. 540p input (synthetic videos): ring radii and NMS scale down; synthetic bulbs pass the colour test (covered by Task 1's helper test and the pipeline tests).
5. A bulb parked next to another for whole words (overlap longer than a word): must never produce a wrong ID (Task 3).

---

### Task 1: Worktree setup and green synthetic bulbs

**Files:**
- Modify: `tests/synth.py` (`render_video`, new helper `bulb_bgr`)
- Modify: `tests/test_tracking.py:171-185` (`test_reappearing_bulb_outside_coast_gate_stays_one_track` video)
- Test: `tests/test_tracking.py`

**Interfaces:**
- Produces: `bulb_bgr(light: np.ndarray, background: np.ndarray | None = None) -> np.ndarray` in `tests/synth.py`. `light` is a float (H, W) map of bulb light (the sum of `_add_dot` Gaussians); `background` an optional float (H, W) neutral gray image. Returns a uint8 BGR (H, W, 3) frame: G = background + light + green halo, R = B = background + `CORE_RB` × light, everything clipped to 0..255. The halo is green-only glow around each bulb whose ring strength must not collapse for narrow dots: a real bulb's glow is several pixels wide whatever its core size, so derive the halo with a fixed pixel width (scaled with the frame's short side, about 4 px at 1080p) and a gain relative to the local peak of `light`, not as a plain blur of `light` (a plain blur of a sigma-1.2 dot leaves ring G−R ≈ 3, Codex review). Constants `CORE_RB` (start 0.4: a saturated core turns whitish) and the halo constants live in `synth.py`; the implementer may revise the renderer freely as long as the validation test below passes.
- Later tasks build every test image with `bulb_bgr`.

- [ ] **Step 1: Set up the worktree environment**

Run: `python3 -m venv .env && .env/bin/pip install -q --upgrade pip setuptools wheel && .env/bin/pip install -q -e '.[notebook,dev]'`
Then: `.env/bin/pytest -q -m "not slow"`
Expected: all pass (baseline on the unchanged code; note the count).

- [ ] **Step 2: Write the failing test `test_bulb_bgr_ring_is_green`** in `tests/test_tracking.py`

Parametrized over every bulb shape later tests use: (frame 540x960, amp 230, sigma 1.5), (1080x1920, amp 150, sigma 1.2), (1080x1920, amp 150, sigma 2), (1080x1920, amp 100, sigma 1.5), (1080x1920, amp 1600 clipped, sigma 3.5), (1080x1920, amp 2000 clipped, sigma 4). One dot at the frame centre via `_add_dot`, rendered through `bulb_bgr(light, background=np.full(shape, 40.0))`. Assert: over the ring of radius 3-7 px scaled by `min(h, w) / 1080`, mean(G) − mean(R) ≥ 40 (twice the detector's starting `COLOUR_MIN`); a pixel 40 px away equals (40, 40, 40). For the 540p shape also: the centre pixel's G ≥ 200.

- [ ] **Step 3: Run it to verify it fails**

Run: `.env/bin/pytest -q tests/test_tracking.py::test_bulb_bgr_ring_is_green`
Expected: FAIL (ImportError: `bulb_bgr`).

- [ ] **Step 4: Implement `bulb_bgr` and use it in `render_video`**

`render_video` keeps building the planes into a gray `img`, but adds bulb, mirror and distractor dots into a separate float `light` map, then writes `bulb_bgr(light, img)` instead of `GRAY2BGR`. The halo blur uses `cv2.GaussianBlur`. Tune `CORE_RB`/`HALO_*` only as far as the test needs. In `test_reappearing_bulb_outside_coast_gate_stays_one_track`, write `bulb_bgr(img)` instead of `cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR)`; motion, timing and assertions unchanged.

- [ ] **Step 5: Run the new test and the suite on the OLD detector**

Run: `.env/bin/pytest -q -m "not slow"`
Expected: all pass, including the new test. The old detector reads gray (≈ 0.59 G + 0.3 R + 0.11 B), so green bulbs still clear its margin; if a pipeline test fails here, raise `CORE_RB` before moving on — Task 1 must not depend on the new detector.

- [ ] **Step 6: Commit**

```bash
git add tests/synth.py tests/test_tracking.py
git commit -m "test: synthetic bulbs render green with a glow halo, like the calibration sketch"
```

---

### Task 2: Peak + colour detector

**Files:**
- Modify: `src/xmas_lights/track_decode.py` (constants block at lines 17-28, `detect_blobs`, `_detect_blobs` at 60-92, the call in `scan_video` at 281)
- Modify: `Arduino/calibrate_xmas_tree_binary/calibrate_xmas_tree_binary.ino` (comment next to `CODE_COLOR`; find the file with `grep -l CODE_COLOR Arduino/calibrate_xmas_tree_binary/*`)
- Test: `tests/test_tracking.py` (replace `test_detect_blobs_finds_dots`, `test_detect_blobs_same_in_portrait`, `test_detect_blobs_brightness_spread_not_merged`, `test_detect_blobs_flags_merged`)

**Interfaces:**
- Consumes: `bulb_bgr` (Task 1).
- Produces: `_detect_blobs(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]` — `(K, 2)` float `(x, y)` centroids and `(K,)` bool merged; `detect_blobs(bgr: np.ndarray) -> np.ndarray` — centroids only. `scan_video` calls `_detect_blobs(bgr)`.
- Constants (1080p values, scaled by `a`): `PEAK_R_PX = 3` (candidate local-max radius: kept small so a brighter neutral peak can only hide a bulb closer than 3 px, which is indistinguishable anyway; spacing between bulbs is NMS's job, after colour), `NMS_PX = 16`, `PEAK_MARGIN = 40` (top-hat), `PEAK_FLOOR` (stateless brightness floor on the blurred gray, start 40; the brightness-spread test's amp-100 sigma-1.5 dots blur to ≈ 55, so it bounds the floor from above), `RING_PX = (3, 7)`, `COLOUR_MIN = 20` (mean G − mean R over the ring). Keep `TOPHAT_PX`, `MERGE_AREA`, `MERGE_AXIS`, `MERGE_SHAPE_MIN_AREA`, `MERGE_K` (now applied to each peak's core). Remove `MARGIN`, `MIN_AREA`, `MAX_AREA` after grepping that nothing else uses them.

Algorithm, in this order (the order is the spec's fix for a neutral peak suppressing a bulb):

```
gray = BGR2GRAY(bgr); g = GaussianBlur(gray, sigma=max(0.5, a)); top = g - _background(g)
cand = (g == dilate(g, square 2r+1)) & (top >= PEAK_MARGIN) & (g >= PEAK_FLOOR)   # r = round(PEAK_R_PX * a)
peaks = centroid of each connected component of cand        # plateau -> one point
keep peaks whose ring (RING_PX * a, clipped at the border) has mean(G) - mean(R) >= COLOUR_MIN
NMS over the kept peaks: brightest g first; drop peaks within NMS_PX * a of a kept one;
    peaks of equal g within NMS_PX * a of each other become one detection at their mean
merged: core = pixels connected to the peak with top >= top[peak] / 2, inside a window of +-NMS_PX*a;
    merged = core area > MERGE_AREA * median core area of the MERGE_K nearest peaks
             or (core area >= MERGE_SHAPE_MIN_AREA * a^2 and core axis ratio > MERGE_AXIS)
```

Use a `cKDTree` for NMS and nearest peaks; no dense distance matrices.

- [ ] **Step 1: Write the failing detector tests** in `tests/test_tracking.py`, all images built with `bulb_bgr` at 1080x1920 unless noted:
  - `test_detect_blobs_finds_dots`: 20 dots (amp 150, sigma 2) on noise N(50, 5) → 20 found, each within 1 px of truth both ways; a uniform 80 frame → `(0, 2)`.
  - `test_detect_blobs_same_in_portrait`: 30 dots (sigma 1.2) plus two equal-amplitude dots at (500, 510) and (510, 500); detections of the frame and of its transpose agree to 1e-6 after swapping x/y, and the equal pair yields exactly one detection.
  - `test_detect_blobs_brightness_spread_not_merged`: the existing 200-dot grid with 16x amplitude spread and sigma 1.5-3.5 → 200 found, `merged.mean() < 0.02`.
  - `test_detect_blobs_flags_merged`: isolated dots at (500, 300) and (1300, 700); an equal pair at (900, 500)/(903, 500) (one local maximum) and an unequal pair 230/180 at (1100, 300)/(1105, 300) → 4 detections, both pairs merged, isolated ones not.
  - `test_detect_blobs_colour`: a neutral bright dot (all channels equal, amp 230) at (400, 400) is rejected; a green dot at (800, 400) is kept; a neutral amp-230 dot 12 px from a green amp-135 dot at (1200, 600)/(1212, 600) → the green one is found; the same pair 6 px apart at (1500, 600)/(1506, 600) → the green one is found (inside the old 8 px candidate window, Codex review).
  - `test_detect_blobs_cap_tip_single`: a bulb (amp 230, sigma 2) with a dimmer green blob (amp 90, sigma 2) 9 px away → one detection, not merged.
  - `test_detect_blobs_warm_white_balance`: the dots of `finds_dots` with R multiplied by 1.3 (clipped) → still 20 found.
  - `test_detect_blobs_saturated_plateau`: one close-up bulb (amp 2000, sigma 4, clipped to 255, a wide plateau) among 10 normal dots → 11 found, none merged.
  - `test_detect_blobs_border`: dots at (3, 500) and (1916, 1077) → both found, no exception.

- [ ] **Step 2: Run them to verify they fail**

Run: `.env/bin/pytest -q tests/test_tracking.py -k detect_blobs`
Expected: FAIL (the old detector takes gray and has no colour test).

- [ ] **Step 3: Implement the detector** per the algorithm and constants above; `scan_video` passes `bgr`; comment the `CODE_COLOR` tie in both `track_decode.py` (at `COLOUR_MIN`) and the sketch.

- [ ] **Step 4: Run the detector tests and the fast suite**

Run: `.env/bin/pytest -q -m "not slow"`
Expected: all pass. If `brightness_spread` misses dim dots, lower `PEAK_FLOOR` (it must stay stateless); if `flags_merged` or `cap_tip_single` fail, adjust the core rule's thresholds, not the tests. Record the final constant values in the commit message.

- [ ] **Step 5: Commit**

```bash
git add src/xmas_lights/track_decode.py tests/test_tracking.py Arduino/calibrate_xmas_tree_binary/
git commit -m "feat(track): peak + colour bulb detector replaces connected components"
```

---

### Task 3: Controlled overlap test (known identities)

**Files:**
- Test: `tests/test_decode.py` (new test `test_parked_overlap_never_decodes_wrong_id`)
- Modify only if the test fails: `src/xmas_lights/track_decode.py` (merged-rule thresholds from Task 2)

**Interfaces:**
- Consumes: `bulb_bgr`, `_add_dot` (synth), `encode`, `scan_video`, `fit_clock`, `assign_ids` (unchanged).

- [ ] **Step 1: Write the test**

A 960x540, 30 fps video written frame by frame. All bulbs share one word phase (`slot = floor((t − offset) / SLOT_MS) % WORD_SLOTS` with a single random `offset`, as the firmware's global slot does); `WORD_MS = WORD_SLOTS * SLOT_MS` (2400 ms) — derive every duration from it. 8 static bulbs on a grid ≥ 60 px apart, IDs 1-8, plus bulb A and bulb B with IDs that differ in at least 3 of the 9 data bits (pick them in the test with an assert on the bit count, both < 64). B is static at (480, 270), amp 180. A starts at (380, 270), moves right at 2 px/frame until it is 2 px from B, parks there for `2 * WORD_MS` (4800 ms), then moves on right at 2 px/frame. While parked, A's amplitude ramps linearly 230 → 120, so which bulb dominates a both-ON slot changes over time (this is how a mix can form a parity-valid third ID). Static bulbs and B: amp 230/180, sigma 1.5, rendered with `bulb_bgr`. The video runs at least 3 words before and after the parked span. Scan, fit the clock, `assign_ids(..., num_bulbs=64)`.
Assertions:
  - the parked span contains at least 2 complete aligned word windows (assert on the clock: `fit_clock` slots inside the span);
  - every accepted `DecodedTrack` has `bulb_id` equal to the true bulb nearest its detections (majority over its detected frames in `[t0_ms, t1_ms]`), and no accepted ID lies outside {1..8, A, B};
  - simultaneous mixing only: for each frame in the parked span where A and B are both ON, every detection within 4 px of B has NaN intensity (merged) or belongs to a track with no accepted ID covering that frame. Frames where only one of them is ON are not constrained (a single emitter there is a legitimate isolated bulb);
  - IDs 1-8 are all accepted (the static bulbs prove the clock and the pipeline worked).

- [ ] **Step 2: Run it**

Run: `.env/bin/pytest -q tests/test_decode.py::test_parked_overlap_never_decodes_wrong_id`
Expected: PASS. If it fails on a wrong ID or an un-erased both-ON detection, tighten the merged rule (Task 2 constants) until it passes and Task 2's tests still pass; never relax the assertions. If no threshold satisfies both, stop and report to the user.

- [ ] **Step 3: Commit**

```bash
git add tests/test_decode.py src/xmas_lights/track_decode.py
git commit -m "test: parked overlapping bulbs never decode to a wrong ID"
```

---

### Task 4: Real-video acceptance, full suite, results in the spec

**Files:**
- Modify: `docs/superpowers/specs/2026-11-30-peak-detector-design.md` (append "## Acceptance results")
- Scratch only (not committed): measurement script in the session scratchpad.

- [ ] **Step 1: Measure on the real video**

With a scratch script importing the worktree's `xmas_lights`, on `/home/garamizo/Videos/tree_calib_bright36_full.mp4`: draw detections (merged in a second colour) on frames 150, 600, 1050 and 818 (preamble slot 3, all OFF); report detections per frame (5/50/95 percentiles over the video), merged fraction, `fit_clock` result, and `scan_video` wall time vs the main checkout's `master` (run master's from `/home/garamizo/xmas-lights` with its own `.env`; the two runs share nothing but the input video).
Expected: frame 818 ≤ ~20 detections; normal frames mark nearly every lit bulb including dim ones (check the overlays by eye and send them to the user); clock found; scan time not meaningfully above master's.
If frame 818 or dim bulbs fail: try the spec's other stateless floor rules (floor relative to the frame's bright peaks; ring-prominence test) and re-run Task 2's tests; if none meets the criteria, stop and report the measurements to the user.

- [ ] **Step 2: Run the full suite once on the final head**

Run: `.env/bin/pytest -q`
Expected: all pass, including the `slow` real-SfM test (~13 min). Note the count and commit hash.

- [ ] **Step 3: Record results and commit**

Append "## Acceptance results" to the spec: the numbers from Step 1, the final constants, the suite result with its commit hash.

```bash
git add docs/superpowers/specs/2026-11-30-peak-detector-design.md
git commit -m "docs: peak detector acceptance results on the real video"
```
