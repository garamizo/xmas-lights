# Peak + colour bulb detector

Date: 2026-11-30. Branch `feat/peak-detector`.

## Intent

Make the moving-camera calibration survive bad videos and ambient light. On
`tree_calib_bright36_full.mp4` (lit room, `LED_BRIGHTNESS` 36, auto exposure) the current
detector finds ~3,000 blobs per frame for ~200 visible bulbs: lit needles, wall seen
through branches, the carpet. Tracks fragment (858k tracks, median length 1 frame) and
`fit_clock` fails with "clock not found". Two flaws, both in `_detect_blobs`
(`src/xmas_lights/track_decode.py`):

1. Anything 60 gray levels above the local top-hat background is a blob, so bulb-lit
   needles and bright background count.
2. A bulb whose glow fuses with nearby needles into a region larger than `MAX_AREA`
   (800 px) is dropped; on frame 600, 47 of 83 bright bulb cores were lost this way.

A spike (scratch, not in the repo) replaced the detector with brightness peaks plus a
glow-colour test. On that video: ~124 detections per frame, nearly every lit bulb marked,
all-OFF frames (preamble slot 3) cut from 192 false peaks to 18, and the clock is found.

## Goals

- Replace the connected-component detector with a peak + colour detector.
- Find dim bulbs too (far side, behind branches, low `LED_BRIGHTNESS`): recall matters more
  than a little extra clutter, because gap fill only patches a few missing bulbs, and the
  tracker's blink checks (contrast, clock, decode) reject non-blinking clutter.
- Keep a merged flag: a detection whose brightness sample mixes two bulbs is still tracked
  but its intensity is an erasure (existing contract, see Interfaces).
- Every existing pipeline test keeps exercising the real detector.

## Non-goals

- Tracking changes. The spikes also tried tentative tracks, a 10 px gate and offline
  tracklet stitching; they are out of scope (separate decision after a good re-recorded
  video exists).
- Firmware, CLI flags, a selectable old/new detector.
- Recovering `tree_calib_bright36_full.mp4` end to end: with this change alone the spike
  decoded only 28 of 400 IDs (tracking limits). The detector is judged on detection
  quality, not on that video calibrating.

## Anti-goals

- Wrong bulb IDs. A missing bulb is better than a wrong one; the merged flag exists for this.
- A slower scan: `feat/fast-tracker` just made it ~10x faster; the detector must not undo it.

## Approaches

1. **Replace the detector in place (chosen).** `_detect_blobs` takes the BGR frame,
   finds peaks, suppresses non-maxima, applies the colour test, flags merged peaks.
2. Keep the old detector behind a switch: rejected; an option nobody needs, and the old
   detector fails exactly the case being fixed.
3. Peaks without colour: rejected; leaves ~190 false peaks in every all-OFF frame (once per
   2.4 s word), all bright background.

## Design

### Interfaces

- `_detect_blobs(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]`: centroids `(K, 2)` as
  `(x, y)` floats, and `merged` `(K,)` bool. Takes the BGR frame (was gray).
- `detect_blobs(bgr) -> np.ndarray`: the centroids only, as now.
- `scan_video` passes `bgr` to `_detect_blobs`; it still computes `gray` for LK flow and
  intensity sampling (`_sample`), unchanged.
- Merged contract, unchanged: in `scan_video` a merged detection keeps its position for
  tracking but its intensity sample is NaN; `sfm_triangulate.observations` skips detected
  samples with NaN intensity; `Scan.merged_fraction` and the CLI line "merged blobs
  (intensity not used)" keep their meaning.
- Pixel constants are for 1080p and scale with `a = min(h, w) / 1080` (existing convention),
  areas with `a²`. The detector must give the same result for a frame and its transpose
  (portrait), as now.

### Algorithm (per frame)

1. `gray = BGR2GRAY(bgr)`; `g = GaussianBlur(gray, sigma = max(0.5, a))`. The blur only
   locates maxima; a split saturated plateau otherwise yields several maxima per bulb.
2. Top-hat: `top = g - _background(g)` (existing 41 px opening).
3. Candidates: local maxima `g == dilate(g, (2r+1)²)` with `r = round(PEAK_R_PX · a)`,
   `top >= PEAK_MARGIN`, `g >= floor` (below). Plateau pixels collapse to one centroid per
   connected component.
4. Colour, before suppression: mean BGR over a ring of radius 3-7 px (scaled) around each
   candidate; a candidate is eligible if `mean(G) - mean(R) >= COLOUR_MIN`. Ineligible
   candidates are dropped here, so a brighter neutral peak (wall, lamp) next to a bulb can
   never suppress it in step 5 and then vanish itself (Codex review: grayscale 230 vs 135,
   12 px apart, lost both when colour ran after NMS, as in the spike).
   Spike: `COLOUR_MIN` 20 dropped 97% of all-OFF peaks and ~1 bulb per normal frame; 40
   decoded slightly more IDs. The ring, not the peak pixel: bulb cores saturate to white,
   the glow around them is cyan-green, wall/lamp/ceiling light are neutral or warm. The
   constant is tied to the calibration sketch's `CODE_COLOR CRGB(0, 255, 0)`; say so in a
   comment there and here.
5. Non-maximum suppression over eligible candidates: brightest first, drop any candidate
   within `NMS_PX · a` of a kept one. Spike values: `PEAK_R_PX` 8, `NMS_PX` 16. Without NMS
   one bulb gave 2-3 peaks (core, lit cap tip, split plateau) and the tracker ended both
   tracks as ambiguous. Ties: candidates of equal value within `NMS_PX` of each other form
   one cluster that yields one detection at their mean position, so the result does not
   depend on scan order and stays the same under transpose (a "keep the first" tie-break
   would keep a different peak in portrait).
6. Merged flag (rule below).

Output order: any; callers do not depend on it.

### Brightness floor (stateless, measured)

The spike's floor was `max(60, 0.7 × max over the last 30 frames of the p99 of candidate
peak values)`. It never adapted: bulb cores saturate, so it sat at 178 for the whole video,
dropped dim bulbs (frame 1050), and fails the existing 16x brightness-spread test. It also
kept hidden state across calls, so one frame's result depended on earlier frames and a
bright video's floor could leak into the next scan.

The floor is a stateless per-frame rule: `_detect_blobs(bgr)` depends on its input only.
The builder picks the rule by measurement against the acceptance criteria below,
including all-OFF frames (every bulb OFF; a frame-relative floor drops there, and the
colour test must then carry the rejection). Candidates to compare: a low fixed floor
plus colour; a floor relative to the frame's bright peaks; a local-prominence test (peak
vs its ring) in place of an absolute floor. If no stateless rule meets the criteria, stop
and come back with the measurements rather than adding state.

### Merged flag (core-shape rule required, measured)

Peaks have no area or shape, so the current rules (`MERGE_AREA`, `MERGE_AXIS`, `MERGE_K`)
go. Two overlapping bulbs often give a single local maximum (Codex review: equal bulbs
3 px apart, or 230 vs 180 5 px apart, give one candidate), so a rule that only looks
for a second suppressed candidate misses exactly the overlaps that mix two blink words.

Required rule: the bright core around the kept peak (pixels above half its top-hat value,
connected to it) is much larger than the median core of its `MERGE_K` nearest peaks, or
elongated: the current area/axis rules applied to the core instead of the whole
thresholded blob. It covers single-maximum overlaps, including unequal brightness.
Optional addition, kept only if measurements show it helps without flagging single
bulbs: NMS suppressed a second eligible candidate of comparable top-hat value inside
`NMS_PX` (risk: a bulb's own lit cap tip).

Judged by the controlled overlap test below (known identities), merged fraction < 2% on
the 16x brightness-spread test, `test_decode_dense_scene_floor` still passing, and the
merged fraction on the real video reported. The dense-scene test alone does not prove
safety: its oracle (`track_bulb(..., tie_px=1)`, `tests/test_decode.py:137`) returns
None for spatially ambiguous tracks, and those are excluded from its wrong-ID count.

### Synthetic renderer (`tests/synth.py`)

`render_video` writes gray frames today, which the colour test would reject. Render bulbs
in the sketch's green: dot added to G at full amplitude and to R and B at a fraction (a
saturated core turns white on a real camera; the ring stays green-dominant). The
distractor (a non-blinking light that must not decode) and the mirror reflections stay
bulb-coloured, so they still exercise the clock and decoder rather than being dropped by
colour. Room planes stay neutral gray, so `room=True` scenes now also test colour
rejection. Keep everything else (geometry, timing, amplitudes) unchanged.

One test builds its own video outside `render_video`:
`test_reappearing_bulb_outside_coast_gate_stays_one_track` (`tests/test_tracking.py:171`)
writes a gray dot via `GRAY2BGR`. Its bulb must be drawn green the same way; its motion,
timing and assertions stay as they are.

### Tests

Rewrite the detector unit tests in `tests/test_tracking.py` for the new rules:

- finds green dots on noise to < 1 px; a uniform frame gives none;
- same result in portrait (transpose), including two equal-brightness peaks within
  `NMS_PX` of each other (tie policy);
- 16x brightness spread with bloom: all 200 found, merged < 2%;
- two overlapping bulbs flagged merged, isolated ones not, both for equal brightness and
  for unequal brightness where only one local maximum exists;
- neutral (white/gray) bright dots rejected, green ones kept;
- a bright neutral peak ~12 px from a dimmer green bulb: the bulb is still found;
- one bulb with a dimmer lit cap tip next to it gives one peak, not merged.

New controlled overlap test (known identities): two bulbs with different codes whose
image paths cross or touch for part of a synthetic video (rendered with the updated
`render_video` helpers). Assert that the overlapping frames' detections are erased
(NaN intensity) or the track ends, and that every ID `assign_ids` accepts matches the
true bulb of its detections.

All other tests unchanged and passing: `.env/bin/pytest -q` including the `slow` real-SfM test.

### Real-video acceptance (manual, recorded in the PR)

On `tree_calib_bright36_full.mp4`, with overlays of frames 150, 600, 1050 (normal) and 818
(all OFF):

- normal frames: nearly every lit bulb marked, including dim ones visible by eye;
- all-OFF frame: about 20 peaks or fewer;
- `fit_clock` finds the clock (spike: period ~99.98 ms);
- detections per frame and scan time reported vs `master`.

## Constraints

- Detection cost: blur, opening, dilation and a ring mean per frame are vectorized; NMS is
  over hundreds of peaks (k-d tree, not a dense distance matrix).
- Never subclass cv2 native types (repo rule).
- Merged erasure semantics and `Scan` fields unchanged, so `sfm_triangulate` and the CLI
  need no edits.

## Left to the builder

- Exact stateless floor rule, `PEAK_MARGIN`, `COLOUR_MIN` (20-40), ring radii, core-shape
  thresholds and whether the optional second-candidate merge rule is kept, within
  the acceptance criteria above.
- R/B fraction for synthetic bulbs.
- Whether `detect_blobs` keeps a gray-input convenience for tests (not required).

## Acceptance results

Measured 2026-11-30 at acf3cc1 (this branch with `fix/tracker-coast` merged, after review fixes) on
`tree_calib_bright36_full.mp4` (1080p, lit room, `LED_BRIGHTNESS` 36).

| | `master` | spike | this branch |
|---|---|---|---|
| Detections per frame, 5th / 50th / 95th percentile | ~3,000 | median 124 | 67 / 131 / 241 |
| All-OFF frame 818 | | 192 (no colour), 18 (colour) | 106 |
| Tracks | 858,009 | | 26,802 |
| Clock | not found | found | found, period 99.976 ms |
| Decoded IDs | 0 | 28 | 7 |
| `scan_video` time | 92 s | | 107 s (+16%) |

- Normal frames 150, 600, 1050: nearly every lit bulb marked, dim ones included (checked by eye on
  overlays); some lit cap tips give a second detection.
- All-OFF frame: missed the ~20 target. All 106 detections sit on a teal monitor: bulb-coloured
  steady light, which the frame-relative floor lets through once the bulbs are off. It never blinks,
  so it never decodes. It can still steer motion prediction of nearby coasting bulbs in that slot:
  `fix/tracker-coast` excludes only lights seen ON longer than a bulb can be, and also excluding lights
  never seen to blink cut real-video tracks lasting a word from 94 to 64.
- Decoded IDs: 7 vs the spike's 28. Not traced; the video is out of scope for calibrating (Non-goals),
  and decoding needs tracks lasting a full 2.4 s word, which tracking limits here (94 tracks do).
- Scan time: +16% vs `master` (colour ring, valley test and sub-pixel refinement per frame), measured
  back to back. NumPy matrix products in the per-frame path start BLAS threads that slow OpenCV's for
  the whole scan; the detector avoids them.

Deviations from this spec, all recorded as rulings or user decisions in the execution ledger:

- **Merged flag removed** (user decision): on real video the core-shape rule flagged many good bulbs
  (real single cores are elongated and uneven). `merged` is always False; the erasure plumbing in
  `scan_video` stays. The overlap test asserts no wrong IDs only (pairs closer than 2 sigma cannot be
  flagged from one frame).
- **Candidates on G**, not gray: a dim bulb beside a brighter neutral light is a maximum in G only.
  `PEAK_R_PX` 2 (spike 8).
- **Floor**: the frame-relative rule. Gray at the peak >= `FLOOR_FRAC` 0.7 x the 99th percentile of the
  colour-passing peaks' gray, plus `PEAK_FLOOR` 40 and `PEAK_MARGIN` 40 on G. A G-channel floor let
  bulb-lit needles through (frame 600: 427 detections vs 226).
- **Colour test**: second-least green of four ring quadrants (G - R >= `COLOUR_MIN` 20, ring 3-7 px),
  so one side spoiled by a bright neighbour does not reject a bulb.
- **Suppression**: ranked by ring greenness, then G value; a weaker peak within `NMS_PX` 16 is dropped
  only if no dip below `VALLEY` 0.75 separates it from a kept one (plain NMS absorbed passing bulbs).
- **Sub-pixel refinement** of each detection on the gray top-hat (synthetic position error 0.014 px).
- **Close-up bulbs**: a saturated peak that fails the colour test is retried with the ring at 2x and 4x
  (a white core can fill the 3-7 px ring); those cores stay out of the floor's reference, where they
  lifted it over the cyan bulbs (real frame 1080: 79 detections instead of 105).
- **Brightness spread test narrowed** from 16x to 9x (user decision with the relative floor): with the
  original 16x amplitudes the detector finds 174 of 200 dots; the dimmest are below 0.7 of the frame's
  brightest.
- **Tracker fix** merged from `fix/tracker-coast` (steady lights are not motion anchors; a gap under
  0.75 slot is a dropout, not a blink), which the CLI full-orbit gate needed: in all-OFF slots the
  synthetic lamp's parallax swapped bulb identities.

Suites: `.env/bin/pytest -q` at acf3cc1: 92 passed, slow real-SfM test included. `fix/tracker-coast` at
f3cabf9: 76 passed.
