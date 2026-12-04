# Two-colour blink code (red / green) Implementation Plan

> **Renamed 2026-12-03:** `test_strips` → `strip_test`, `calibrate_xmas_tree_binary` → `calibrate_blinker`, `xmas_light_alexa` → `patterns_3d`, `blink_patterns` → `patterns_1d` (`just blink` → `just lights-1d`). Paths below use the old names.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Bulbs show bit 1 green and bit 0 red, always lit; the pipeline detects both colours and reads each slot as the bulb's ring colour, so tracks no longer coast through dark slots.

**Architecture:** Firmware swaps black for red. In `src/xmas_lights/track_decode.py` the detector finds peaks on max(R, G) and accepts a green or a red ring; one shared ring-selection function feeds both the detector and a new colour sampler that replaces the gray-intensity sample; the contrast gates run on a word-normalised signal so slow brightness and white-balance drift do not reject tracks. The steady-light rule goes. `tests/synth.py` renders the new code.

**Tech Stack:** Python 3 (numpy, OpenCV, scipy, pytest), ESP32 Arduino via PlatformIO (FastLED 3.10.3).

**Spec:** `docs/superpowers/specs/2026-12-01-two-colour-code-design.md` (read it first; section numbers below refer to it).

## Global Constraints

- Word unchanged: 24 slots of `SLOT_MS` 100, preamble 1110, 9 ID bits + parity, Manchester. `blinkcode.py` and `code_table.h` are not touched.
- Bit 1 = green = high colour value; bit 0 = red = low. `decode` and the preamble template need no change.
- A missing bulb is better than a wrong one. No brightness-dependent slot value.
- One decoder: green/OFF recordings are not supported after this change.
- Pixel constants are for 1080p and scale with `a = min(h, w) / 1080`, as now.
- Firmware override macros are `LED_`-prefixed (`LED_PIN`, `LED_BRIGHTNESS`, new `LED_GREEN`, `LED_RED`): build flags also reach FastLED. (The spec's `GREEN_LEVEL` / `RED_LEVEL` are these two.)
- Provisional constants until Task 8 measures them: `RED_MIN = 0.35`, `MIN_RING_LIGHT = 40`, firmware `LED_GREEN = 255`, `LED_RED = 255`. Each gets the comment `# provisional: replaced from the test_strips clip (plan Task 8)` (`//` in C).
- Tests: `.env/bin/pytest -q -m "not slow"` per task; the full `.env/bin/pytest -q` (slow SfM test included, ~13 min) before the final review.

## Review Focus

1. A frame whose exposure spans a colour switch shows a yellow bulb: it fails both colour tests, the track coasts one frame and must not split or decode wrong — Task 4 `test_static_camera_tracks_every_bulb`. At the preamble's green->red edge every bulb switches together, so a steady lamp at another depth can again be the only motion anchor for a frame — Task 6 `test_synchronized_switch_ignores_lamp_at_other_depth`.
2. Steady red lights (standby LEDs) beside red bulbs: they pass the red test but must not raise the red floor or decode — Task 3 `test_detect_blobs_steady_red_lights_do_not_hide_red_bulbs`.
3. A bright warm-white lamp whose core saturates white: its ring stays warm, both tests fail — Task 3 `test_detect_blobs_rejects_warm_and_yellow`.
4. Preamble slots light every bulb one colour, so the other class is empty: the per-class floor must skip an empty class without warnings or NaN — Task 3 `test_detect_blobs_single_colour_frames`.
5. A close-up bulb whose white core fills the normal ring, in either colour: detected and its colour read from the wider ring — Task 4 `test_colour_sample_close_up`.

---

### Task 0: Worktree setup

- [ ] **Step 1:** In `.worktrees/two-colour`: `git merge master` (brings `blink_patterns`, the bulb lab, the `just flash` changes; no conflicts expected in `src/` or `tests/`).
- [ ] **Step 2:** `python3 -m venv .env && .env/bin/pip install --upgrade pip setuptools wheel && .env/bin/pip install -e '.[notebook,dev]'` (its own venv, so tests import this worktree's `src`).
- [ ] **Step 3:** `.env/bin/pytest -q -m "not slow"` → all pass (baseline). Note: the main checkout's `.env` and this one are separate; synthetic videos go to pytest tmp dirs, nothing shared.

### Task 1: Step-0 clip tooling (test_strips brightness flag + throwaway analysis script)

**Files:**
- Modify: `Arduino/test_strips/test_strips.ino:17` (`#define BRIGHTNESS 255` → `#ifndef LED_BRIGHTNESS` / `#define LED_BRIGHTNESS 255` / `#endif` plus the same `static_assert` 1..255 as the calibration sketch; `setBrightness(LED_BRIGHTNESS)`)
- Modify: `justfile` flag help line for `-DLED_BRIGHTNESS` (now "calibrate_xmas_tree_binary, test_strips, blink_patterns" — check what master's line says after the merge)
- Modify: `README.md` "Strip test" section: one line on recording the colour clip (below), and that it lights one block at a time so it does not show the all-bulb load
- Create (not committed): `.superpowers/strip_colours.py` (gitignored scratch)

- [ ] **Step 1:** Edit the sketch; `cd Arduino/test_strips && pio run` and `pio run -e nodemcu-32s` with `PLATFORMIO_BUILD_FLAGS=-DLED_BRIGHTNESS=128` → both build.
- [ ] **Step 2:** Write `.superpowers/strip_colours.py VIDEO`. The clip is filmed with the camera resting still (Step 4), so lights keep their pixel positions. Peaks: local maxima of blurred max(R, G, B) with top-hat ≥ `PEAK_MARGIN` (import `_background`, `_ring` from `track_decode`). A peak position present in ≥ 90% of all frames (within 3 px) is a **room light**; every other peak is a **bulb**, labelled with its frame's block colour (the dominant channel over that frame's bulb peaks; white = all three within 20%). **Background** = 2000 random ring positions per colour pass at least 30 px from any peak. For bulbs per colour, room lights and background print the 1st, 5th, 50th, 95th, 99th percentile and max of: green score G − R and red score (R − max(G, B)) / R (second-least quadrant, as the detector), ring mean G + R, ring c = (G − R) / (G + R); for bulbs also blurred core peak per channel and on gray, ring mean R, G, B, and the fraction of cores with any channel ≥ `SATURATED`. Room lights are sampled in every frame, whatever block is lit. No tests (throwaway).
- [ ] **Step 3:** Commit sketch, justfile, README: `feat(test_strips): LED_BRIGHTNESS override for the colour measurement clip`.
- [ ] **Step 4:** Tell the owner what to record (spec section 0: `just pio <port> test_strips -DLED_BRIGHTNESS=<calibration level>`, calibration room and room lights as for calibration, the calibration camera resting still (not handheld), tree ~half the frame, start before the first block, ≥ 32 s). Continue with Task 2 meanwhile; Task 8 needs the clip.

### Task 2: Synthetic red bulbs

**Files:**
- Modify: `tests/synth.py` (`bulb_bgr`, header comment)
- Test: `tests/test_tracking.py` (`test_bulb_bgr_ring_is_green` → `test_bulb_bgr_ring_colour`)

**Interfaces:**
- Produces: `bulb_bgr(light, background=None, red=None) -> uint8 BGR`. `light` = green bulb light (as now), `red` = optional float (H, W) red bulb light. Red bulbs mirror green: R = bg + red + halo(red), G and B get `CORE_RB` × clipped red peak. Existing callers unchanged.

- [ ] **Step 1: Failing test.** Parametrize the existing test over `colour in ("green", "red")` × the same six shapes. For red, the dot goes in `red=` and the ring assertion is `(R.mean() - max(G.mean(), B.mean())) / R.mean() >= 0.45` (above provisional `RED_MIN` 0.35); green keeps `G - R >= 25`. The 40 px pixel stays `[40, 40, 40]`; for 540p the centre's own channel ≥ 200.
- [ ] **Step 2:** Run `.env/bin/pytest -q tests/test_tracking.py -k ring_colour` → red cases FAIL (no `red` parameter).
- [ ] **Step 3:** Implement; header comment says bulbs glow green (bit 1) or red (bit 0).
- [ ] **Step 4:** Run → PASS; `-m "not slow"` suite still passes (no other caller changed).
- [ ] **Step 5:** Commit `test: synthetic bulbs can glow red`.

### Task 3: Detector accepts green or red

**Files:**
- Modify: `src/xmas_lights/track_decode.py` (constants block, `_ring_green` → `_ring_quads` + `_colour_scores`, `_detect_blobs`)
- Modify: `scripts/bulblab_methods.py` only where it calls `T._ring_green` (keep the lab importing; switch it to `_colour_scores(...)[0]`)
- Test: `tests/test_tracking.py` (`_frame` gains `red=()`, a list of red dots)

**Interfaces:**
- Produces (Task 4 relies on these):
  - `_ring_quads(plane: np.ndarray, xy: np.ndarray, a: float) -> np.ndarray` — (K, 4) mean of `plane` (H, W) over each ring quadrant at scale `a`, off-image pixels not voting, NaN for an empty quadrant. Same quadrant layout as today's `_ring`.
  - `_colour_scores(bgr, xy, a, val) -> tuple[np.ndarray, np.ndarray, np.ndarray]` — (green, red, scale) per point. green = second-least quadrant of G − R; red = second-least quadrant of (R − max(G, B)) / R, the ratio taken per quadrant as mean(R − max(G, B)) / mean(R) (0 where mean R is 0). Second-least falls back to least when fewer than two finite quadrants (as now). Rings at `a × scale` with scale 1; where neither score passes and `val >= SATURATED`, retry at 2 then 4 and keep the first scale where one passes; `scale` (int, 1/2/4) is the ring the returned scores came from.
  - Constants: `RED_MIN = 0.35` (provisional), `COLOUR_MIN = 20` unchanged, new `FLOOR_SKIP = 4`.

- [ ] **Step 1: Failing tests** in `tests/test_tracking.py`:
  - `test_detect_blobs_red`: 10 red dots amp 230 sigma 2 at random positions → all found, < 1 px.
  - `test_detect_blobs_rejects_warm_and_yellow`: green amp 230 at (800, 400) and red amp 230 at (1200, 400) are found; a warm-white lamp (channels B, G, R = 0.5, 0.8, 1.0 × amp 230, sigma 2, added as a neutral-style dot per channel) at (400, 400), the same lamp saturated (amp 2000, sigma 4) at (400, 800), and a yellow bulb (equal green and red light, amp 115 each, i.e. a colour switch mid-exposure) at (1600, 400) → exactly the two bulbs found. (`_frame` needs a per-channel dot: add `warm=()` taking (x, y, amp, sigma, (b, g, r)).)
  - `test_detect_blobs_steady_red_lights_do_not_hide_red_bulbs`: 20 red bulbs amp 160 plus 2 red lights amp 3000 sigma 6 → all 20 bulbs found (today's rule fails it: the lights' gray ≈ 148 sets a floor ≈ 104 over bulbs at ≈ 92).
  - `test_detect_blobs_single_colour_frames`: 20 green only; 20 red only → each 20 found, no `RuntimeWarning` (`pytest.warns` not raised: use `warnings.catch_warnings(); simplefilter("error")`).
  - `test_detect_blobs_dim_red_beside_bright_green`: 20 green amp 230 and 20 red amp 120 (dimmer on gray) → all 40 found (per-class floor).
  - Existing detector tests parametrized where cheap: `test_detect_blobs_close_up_white_core` over colour (red glow added to R instead of G).
- [ ] **Step 2:** Run `-k detect_blobs` → new tests FAIL.
- [ ] **Step 3: Implement.** In `_detect_blobs`: candidate image = blurred `np.maximum(R, G)` (replaces `g` everywhere it means "the bulbs' channel", including `_suppress`'s valley line); scores via `_colour_scores`; classes `is_g = green >= COLOUR_MIN`, `is_r = red >= RED_MIN` (exclusive in practice: one needs G > R, the other R > G; if both, green wins); brightness floor per class: today's rule (wide close-ups excluded from the reference unless the class has nothing else) with the class's `FLOOR_SKIP` brightest peaks dropped before the `FLOOR_PCTL` percentile; a class with ≤ `FLOOR_SKIP` peaks gets no floor (an empty class too); suppression key `[max(green / COLOUR_MIN, red / RED_MIN), val]`. Update the constants block comments (both colours, the CODE colour tie to the sketch's `LED_GREEN` / `LED_RED`). Delete `_ring_green`.
- [ ] **Step 4:** Run `.env/bin/pytest -q -m "not slow"` → all pass (synthetic videos are still green/OFF here; the detector still finds green).
- [ ] **Step 5:** Commit `feat(track): detector finds green or red bulbs, per-colour brightness floor`.

### Task 4: Colour sampler, merged flag, red/green synthetic videos

The renderer switch and the sampler land together: either alone breaks the pipeline tests.

**Files:**
- Modify: `src/xmas_lights/track_decode.py` (`Track`, `_Live`, `scan_video` sampling, delete `_sample`)
- Modify: `src/xmas_lights/sfm_triangulate.py:89-95` (`observations`)
- Modify: `tests/synth.py` (`bulb_on` → `bulb_green`, `render_video`)
- Test: `tests/test_tracking.py`, `tests/test_triangulate.py`, `tests/test_decode.py` (Track constructors gain `merged`; `test_parked_overlap_never_decodes_wrong_id` renderer)

**Interfaces:**
- Consumes: `_ring_quads`, `_colour_scores` (Task 3); `bulb_bgr(light, background, red)` (Task 2).
- Produces:
  - `Track` gains a last field `merged: np.ndarray` (bool per sample; detection that was a merged blob; all False while the detector's flag is disabled). `intensity` keeps its name but now holds the colour value c ∈ [−1, 1] (docstring on the field says so).
  - `_colour_sample(bgr: np.ndarray, xy: np.ndarray, a: float) -> np.ndarray` — c per point: `val` = blurred max(R, G) at the point; `scale` from `_colour_scores`; per quadrant of that ring c_q = (mean G − mean R) / (mean G + mean R); c = median of the finite c_q; NaN where the ring's mean G + R < `MIN_RING_LIGHT` (40, provisional) or no quadrant is finite.
  - `observations` selects `detected & ~merged` (no `isfinite(intensity)`).
  - `tests/synth.py`: `bulb_green(scene, t0, t1) -> np.ndarray` (N,) float, the fraction of [t0, t1] each bulb shows green. `render_video` draws every visible bulb every frame: green light amp `230 × f`, red light `230 × (1 − f)` with f = `bulb_green(scene, t, t + frame_interval / 2)`; mirror reflections the same in both colours (amp 140); the steady green distractor stays; add a steady warm-white lamp (B, G, R = 0.5, 0.8, 1.0 × 230) at `WARM_LAMP = np.array([1.2, -1.6, 0.4])`, drawn when `distractor=True`.

- [ ] **Step 1: Failing tests.**
  - `test_colour_sample_signs`: frame with 5 green and 5 red bulbs (amp 230) on a background of 30 → c > 0.3 for green, < −0.3 for red; a point on that plain background (G + R = 60 ≥ `MIN_RING_LIGHT`) → finite, |c| < 0.05; a point on a background of 15 (G + R = 30) → NaN.
  - `test_colour_sample_close_up` (parametrize colour × `core_px` 4, 10, 14, same construction as `test_detect_blobs_close_up_white_core`) → sign correct and |c| > 0.2.
  - `test_static_camera_tracks_every_bulb`: `make_scene(n_bulbs=30, seconds=8, orbit_deg=0)` rendered with `distractor=False`; scan → exactly one track per visible bulb (`match_tracks` labels unique, count = visible bulbs), each spanning all frames, `detected` True in every frame whose exposure window lies inside one slot.
  - `test_observations_keep_unreadable_colour`: Track with `intensity=[1, nan, 1, 1]`, `merged` all False → all 4 frames observed; with `merged=[F, T, F, F]` → frames 0, 2, 3 (replaces `test_observations_skip_merged_detections`).
  - Replace `test_track_samples_are_consistent`'s coasting assertions: detected fraction ≥ 0.9; on detected frames in the middle half of a slot, sign(c) equals the truth colour of the matched bulb in ≥ 95% of samples.
  - Keep `test_reappearing_bulb_outside_coast_gate_stays_one_track` unchanged: coasting through a real loss still exists.
  - Rename `test_scan_tracks_bulbs_through_off_slots` → `test_scan_tracks_bulbs`; body unchanged.
  - Migrate `test_parked_overlap_never_decodes_wrong_id` (`tests/test_decode.py`), which renders green/OFF frames itself: every bulb drawn every frame, green when `on(i, t)`, else red (same amplitudes, A's dimming applies to both colours), via `bulb_bgr(green, red=red)`. Keep every assertion (no wrong ID, statics all decode, the park holds two whole words). The parked pair now mixes colours (green + red = yellow when they differ): it may go undetected or unreadable there, which is fine; a wrong ID is not.
- [ ] **Step 2:** Run → new tests FAIL.
- [ ] **Step 3: Implement.** In `scan_video`: c = `_colour_sample(bgr, xy, s)` for tracks detected this frame, NaN for coasting tracks; merged detections get `merged=True` and c NaN; drop the coasted-window erasure and `_sample` (and its part of `test_kdtree_paths_match_dense_reference`). `_Live` keeps a `merged` list; `finish()` trims it like the others. Constructors in tests pass `merged=np.zeros(n, bool)`. `cli.py:106` wording: "merged blobs (colour not used)".
- [ ] **Step 4:** `.env/bin/pytest -q -m "not slow"` → all pass, including `test_cli_full_orbit_writes_header` and `test_end_to_end_synthetic_video`. If a pipeline test fails only at the contrast gate (`track_levels` contrast < 6 on decodable tracks), do Task 5 before committing and commit both together; never lower `min_contrast`.
- [ ] **Step 5:** Commit `feat(track): slot value is the bulb's ring colour; synthetic videos blink red/green`.

### Task 5: Contrast gates survive brightness and white-balance drift

**Files:**
- Modify: `src/xmas_lights/track_decode.py` (`fit_clock`, `assign_ids`, new `_word_normalise`)
- Test: `tests/test_decode.py`

**Interfaces:**
- Produces: `_word_normalise(t_ms: np.ndarray, v: np.ndarray) -> np.ndarray` — (v − m) / s where m and s are the mean and std of the finite samples within ± half a word (`WORD_SLOTS × SLOT_MS / 2`) of each sample's time; NaN where s is 0 or fewer than 2 finite samples. Why it works: every Manchester word has exactly 13 green slots of 24 (3 preamble + one per bit), so a full word window has the same mix at every phase and m, s follow only drift. `fit_clock` and `assign_ids` call `track_levels(_word_normalise(tr.t_ms, tr.intensity))` and `fit_clock`'s `on` uses the normalised values. `track_levels`, `decode_track`, `min_contrast` 6 unchanged.

- [ ] **Step 1: Failing tests.**
  - `test_contrast_survives_colour_ramp`: `make_track`-style track with c = ±(0.2 → 0.8 linear magnitude ramp), noiseless sign per slot, 3 words → `assign_ids` decodes it (today 5.77 < 6, spec section 4).
  - `test_decode_through_drift_from_frames` (parametrize `"brightness"`, `"white_balance"`): render a static 540p, 30 fps, 10 s video of 6 bulbs (IDs 3, 77, 140, 255, 301, 399) via `bulb_bgr(green, background=full 30, red=...)`; brightness: amplitude ramps 60 → 240 (4×) over the video; white balance: R channel × (0.85 → 1.15) linear. Through `scan_video` → `fit_clock` → `assign_ids` → decoded ID set == truth, no extra IDs.
  - Existing `test_assign_ids_rules`, `test_fit_clock_*`, `test_decode_track_*` still pass unchanged (normalisation keeps SNR, so `const` and `faint` stay rejected).
- [ ] **Step 2:** Run → new tests FAIL.
- [ ] **Step 3:** Implement `_word_normalise` (sorted times: `np.searchsorted` window bounds plus cumulative sums; no Python loop per sample).
- [ ] **Step 4:** `.env/bin/pytest -q -m "not slow"` → all pass.
- [ ] **Step 5:** Commit `feat(decode): contrast gates on word-normalised colour, robust to drift`.

### Task 6: Remove the steady-light rule

**Files:**
- Modify: `src/xmas_lights/track_decode.py` (`MAX_ON_MS`, `MIN_OFF_MS`, `_Live.on_since`, the anchor filter in `_predict` and its comment)
- Test: `tests/test_tracking.py` (`test_coast_through_all_off_ignores_lamp_at_other_depth` → `test_synchronized_switch_ignores_lamp_at_other_depth`)

- [ ] **Step 1:** Rewrite the test for the new code (spec section 3; Codex plan review): same geometry (bulbs A, B 20 px apart moving left 1 px/frame, a lamp 15 px below moving right 0.85 px/frame, parametrized steady / one dropout), but A and B are always lit, green before frame 20 and red after, with frame 20 yellow (equal green and red light) for both: the preamble's green->red edge, where every bulb switches together. Assert each track's detections belong to one object and the detection count (A and B in 39 frames each, plus the lamp's). Run it against the current code first → passes (record that), then after Step 2 → still passes. Anchors become tracks detected in both of the last two frames.
- [ ] **Step 2:** Remove the code and constants; `grep -rn "MAX_ON_MS\|MIN_OFF_MS\|on_since" src tests scripts` → nothing.
- [ ] **Step 3:** `.env/bin/pytest -q -m "not slow"` → all pass.
- [ ] **Step 4:** Commit `refactor(track): drop the steady-light anchor rule; bulbs are always lit`.

### Task 7: Firmware and docs

**Files:**
- Modify: `Arduino/calibrate_xmas_tree_binary/calibrate_xmas_tree_binary.ino`
- Modify: `justfile` (flag help: `-DLED_GREEN=N`, `-DLED_RED=N`, calibrate only), `README.md` (usage step 1, "How it works" section A, power note), `CLAUDE.md` (layout line "green ON" → "green 1 / red 0, always lit")

- [ ] **Step 1:** Sketch: `#ifndef LED_GREEN` / `#define LED_GREEN 255` and the same for `LED_RED` (provisional comment), `static_assert` 1..255 each; `ONE_COLOR CRGB(0, LED_GREEN, 0)`, `ZERO_COLOR CRGB(LED_RED, 0, 0)`; loop picks `bit ? ONE_COLOR : ZERO_COLOR`. Comment replaces the green-only one: always lit; the levels balance the two colours on camera; every bulb draws one channel all the time, so the supply must carry the old preamble load continuously; the detector's colour test (`COLOUR_MIN`, `RED_MIN` in `track_decode.py`) depends on these colours.
- [ ] **Step 2:** `cd Arduino/calibrate_xmas_tree_binary && pio run` → builds; also with `PLATFORMIO_BUILD_FLAGS="-DLED_GREEN=180 -DLED_RED=255"`.
- [ ] **Step 3:** README/CLAUDE.md/justfile text. README section A: the decoder reads the ring colour (red vs green), not brightness; power: supply rated for all bulbs lit on one channel at the chosen `LED_BRIGHTNESS`; green/OFF recordings must be redone.
- [ ] **Step 4:** Commit `feat(arduino): calibration code shows bit 1 green, bit 0 red`.

### Task 8: Measured constants (blocked until the owner's test_strips clip exists)

- [ ] **Step 1:** Ask the owner for the clip path if not given. Run `.env/bin/python .superpowers/strip_colours.py <clip>`.
- [ ] **Step 2:** Set from the numbers (spec section 0): `LED_GREEN` / `LED_RED` so green and red have equal median blurred core peak on max(R, G); where most cores of either colour clip (`SATURATED`), balance on the median ring mean of the bulb's own channel instead. Lower the brighter colour by the ratio, the other stays 255; if the ratio is beyond 2x, stop and report. `RED_MIN` between the red bulbs' 5th percentile red score and the room lights' max red score; `MIN_RING_LIGHT` between the background's 95th percentile and the bulbs' 5th percentile of ring G + R; re-check `COLOUR_MIN` 20 the same way against green bulbs and room lights. If any pair overlaps, stop and report to the owner with the numbers. Lowering a level scales its ring scores: `RED_MIN` is a ratio and does not move; check `COLOUR_MIN` against the green 5th percentile × (`LED_GREEN` / 255). Replace the provisional comments with ones citing the clip, and note that the first walk-around re-checks them (Task 9). If the colours differ in brightness on camera, update `tests/synth.py` red amplitude to keep the same ratio (spec section 5).
- [ ] **Step 3:** Record the numbers in the spec's Acceptance section (step-0 line).
- [ ] **Step 4:** `.env/bin/pytest -q -m "not slow"` → all pass; `pio run` for the sketch.
- [ ] **Step 5:** Commit `feat: colour levels and thresholds from the test_strips measurement`.

### Task 9: Final verification

- [ ] **Step 1:** `.env/bin/pytest -q` (slow SfM included) → all pass; record the count and head commit.
- [ ] **Step 2:** Reviews per the owner's standing instructions (superpowers code review + Codex read-only, in parallel, on `master..HEAD`).
- [ ] **Step 3:** Hand back. Real-recording acceptance stays **pending** in the spec until the owner records a red/green walk-around (same room, comparable walk). Then:
  - `xmas-calibrate` on it, plus a scratch script (`.superpowers/acceptance.py`) over `scan_video` / `assign_ids` output reporting: detections per frame by colour class (green, red; ratio < 0.8 means the levels need retuning, back to Task 8 Step 2 with the walk-around numbers), track length percentiles, fraction of track ends within one frame of a colour edge, decoded IDs, reconstructed bulbs, scan time; side by side with `tree_calib_wide.mp4` (201 decoded, 87 reconstructed, scan 94 s).
  - Pass: decoded IDs ≥ 201, ambiguous count 0, the continuity gate (consecutive IDs within 3x median spacing) passes, and a physical ID check: with the new header flashed in `xmas_light_alexa`, the owner watches its default `LinearPattern` sweep (a plane moving through the tree, `coordinates.h:463`) and confirms no bulb lights out of step with its neighbours. Report which bulbs that check covers (all reconstructed ones).
  - Results go in the spec's Acceptance section.
