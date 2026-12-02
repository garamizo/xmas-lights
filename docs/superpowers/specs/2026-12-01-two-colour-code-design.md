# Two-colour blink code (red / green) — design

Status: draft for review. Branch `feat/two-colour`.

## Intent

The calibration sketch blinks each bulb's 24-slot Manchester word as green ON / dark OFF. Dark slots
make everything downstream harder:

- a track must coast through every OFF slot, predicting where an invisible bulb moved;
- in slots where nearby bulbs are all dark, a steady lamp at another depth was the only motion
  reference and steered coasting tracks onto neighbours (fixed on `master` by the steady-light rule
  `MAX_ON_MS` / `MIN_OFF_MS` in `_predict`, which the owner considers ad hoc);
- a slot's value is read as brightness, which also changes with distance, exposure and partial
  occlusion.

The owner wants the calibration to be robust. The new code shows bit 1 as green and bit 0 as red:
every bulb is lit in every slot, and a slot's value is read as the bulb's colour, red against green, a
comparison within one blob that does not depend on how bright it is.

What this does not fix, measured on `~/Videos/tree_calib_wide.mp4` (green/OFF, stop-and-go walk):
of 284 decoded tracks that ended before the video, 52% ended at an ON->OFF slot edge (chance: 63% of
ON slots are followed by OFF) and about 70% ended while the camera turned faster than 5 deg/s.
Tracks break in fast swings, lit or not. On that video 201 IDs decoded but only 87 were
reconstructed: 117 IDs were decoded on a single track seen from 1.6 deg of viewpoint change (median;
triangulation needs 10). Placing such bulbs from other keyframes ("approach A": SfM poses plus the
bulb's known code) is a separate follow-up project, not part of this one.

## Goals

1. Firmware shows bit 1 as green, bit 0 as red, at camera-balanced brightness; word layout unchanged.
2. The detector finds bulbs in either colour and still rejects neutral and warm light.
3. Every slot value is read from the bulb's colour; decoding is otherwise unchanged.
4. The tracker no longer needs the steady-light rule: it is removed.
5. Synthetic videos render the new code; all suites pass, including the CLI full-orbit gate.
6. On a real red/green recording, at least as many IDs decode as on the comparable green/OFF video
   (201 on `tree_calib_wide.mp4`), with no wrong IDs.

## Non-goals

- Placing bulbs decoded from a single short-baseline track (approach A, follow-up).
- Keeping tracks alive through fast swings (a tracker change, separate).
- Changing the word: 24 slots of `SLOT_MS` 100, preamble 1110, 9 ID bits plus parity, Manchester.
  `code_table.h` and `blinkcode.py` stay as they are.
- Learned features or a different SfM.

## Anti-goals

- Wrong IDs. A missing bulb is better than a wrong one (unchanged principle).
- A brightness-dependent decode: the slot value must not be "how bright", or the point is lost.
- Two decoders. Green/OFF recordings are not supported after this change (see Decisions).

## Constraints

- Power: every bulb is lit in every slot, on one LED channel. Today the average is about half of
  that (Manchester), with the same peak in the three all-ON preamble slots. The supply must carry the
  preamble load continuously at the chosen `LED_BRIGHTNESS`; the README says so.
- Camera auto white balance: the preamble lights every bulb green for 3 slots, then red for 1. A
  balance that drifts with the scene must not flip slot values (requirement in section 4).
- Strips are driven as `WS2811, RGB` with `TypicalLEDStrip` correction (both sketches).
- Pixel constants are for 1080p and scale with the shorter image side, as now.

## Approaches considered

1. Keep green/OFF; add approach A (place decoded bulbs from other keyframes by SfM poses and code).
   Fixes the measured reconstruction loss directly; leaves coasting and brightness decoding as they
   are. Deferred: a follow-up project either way.
2. **Two colours, red/green (chosen by the owner).** Bulbs always lit; colour decoding. Removes
   coasting through dark slots and the steady-light rule; does not by itself fix swing breaks.
3. Other pairs, rejected:
   - green/blue: the two LED colours overlap in the camera's filters (both read as cyan), and
     screens are blue-teal;
   - red/blue: blue is the noisiest camera channel;
   - green/magenta: magenta lights two channels, doubling current in half the slots.

## Design

### 0. Measure first (one recording, before any constants are fixed)

The owner records the existing `test_strips` sketch in the calibration room, with the camera used
for calibration and the tree filling about half the frame. `test_strips` lights one 50-bulb block
per second and changes colour after each pass, so with 400 bulbs each colour lasts 8 s: the clip
must cover one full 32 s cycle (red, green, blue, white), starting before the sketch's first block
so the phase is known. Its brightness must be the one used for calibration: `test_strips` hard-codes
`#define BRIGHTNESS 255`, so this branch makes it `LED_BRIGHTNESS` with an `#ifndef` default, as in the
calibration sketch, and the clip is built with `-DLED_BRIGHTNESS=<calibration level>`. One block is lit at a time, so the clip does not show the
all-bulb load (README notes this); the chosen constants are re-checked on the first red/green
walk-around (Acceptance).

A throwaway analysis script (scratch, not shipped) reports, per colour: glow-ring mean R, G, B;
blurred core peak per channel and on gray; how often the core clips. From it:

- `GREEN_LEVEL`: the green value that makes a green bulb about as bright on camera as red at 255
  (or a red level below 255 if red is the brighter one); "as bright" = equal median blurred peak on
  the detector's candidate channel (below);
- the colour-test thresholds for red (and a re-check of `COLOUR_MIN` for green);
- whether warm light in the room (lamps) passes the red test.

The numbers go into the spec's acceptance section and the code comments.

### 1. Firmware (`Arduino/calibrate_xmas_tree_binary`)

- Bit 1: `ONE_COLOR` = `CRGB(0, GREEN_LEVEL, 0)`; bit 0: `ZERO_COLOR` = `CRGB(RED_LEVEL, 0, 0)`.
  Levels from step 0; both overridable with `-D` build flags like `LED_BRIGHTNESS`, for other bulbs.
- Same slot timing and code table. The comment above the colours explains: always lit, balanced for
  the camera, power note, and that the detector's colour test depends on these colours.
- `CLAUDE.md` layout line ("green ON") and the README are updated.

### 2. Detector (`_detect_blobs`)

- Candidates: local maxima of the lightly blurred **max(R, G)** channel instead of G, with the same
  margin, floor and radius rules. A red bulb is a maximum in R, a green one in G.
- Colour test per candidate on the existing glow ring and quadrants (`_ring`): a green score G - R
  (as now) and a red score (R - max(G, B)) / R, a ratio so a bright warm lamp does not pass by being
  bright. A candidate passes when the second-least quadrant of either score reaches its threshold
  (thresholds from step 0). Warm-white and yellow light (G close to R) fail both.
- A bulb caught by the exposure while switching colour looks yellow and fails both tests: it is
  missed for about one frame and its track coasts through it (accepted; the slot value is read from
  the middle half of the slot anyway). Steady red lights (standby LEDs, ornaments) that pass are steady
  lights: they never decode. A 99th percentile alone does not ignore them: with about 100 red bulbs
  in view, two bright red lights are the top 2%. The floor's reference therefore skips each class's
  `FLOOR_SKIP` (4) brightest peaks before taking the percentile (Codex plan review).
  The close-up retry (`SATURATED`, rings at 2x and 4x) applies to both scores.
- Brightness floor: computed per colour class, each against its own class's FLOOR_PCTL reference
  (green-passing peaks vs green, red vs red) after dropping that class's `FLOOR_SKIP` brightest
  peaks, so a dimmer colour on camera is not cut by the brighter one and a few steady lights do not
  raise it. A class with at most `FLOOR_SKIP` peaks gets no floor. In the preamble's all-green and all-red slots one class is empty and only the other
  floor applies.
- Suppression key: the stronger of the two colour scores first (was: greenest first).
- Return value unchanged: centroids `(K, 2)` and the merged flags (all False).

### 3. Tracker (`_Live`, `_predict`)

Remove the steady-light rule: `MAX_ON_MS`, `MIN_OFF_MS`, `_Live.on_since` and the anchor filter on it
in `_predict`, with `test_coast_through_all_off_ignores_lamp_at_other_depth`. Anchors return to
"detected in both of the last two frames". The rule existed because slots with every nearby bulb dark
left a steady lamp as the only anchor; with bulbs always lit, nearby bulbs always anchor. Coasting,
gates, `MAX_COAST_MS` and ambiguity handling are unchanged: tracks now coast only through real losses
(blur, occlusion).

### 4. Slot value: colour sample

`Track.intensity` becomes a colour value per frame (the field may be renamed; the builder decides,
updating all users): c = (G - R) / (G + R) of the bulb's glow ring at the track position, green
positive, red negative, independent of overall brightness.

- Read from the ring, not the core: both colours clip to white at the core. The ring is chosen as
  the detector chooses it: the normal ring, then 2x and 4x when the core is saturated and fills it
  (`SATURATED`), off-image pixels not voting. When no ring gives a usable value the sample is NaN.
  The sampler and the detector share this ring selection (one function), so a close-up bulb that
  is detected is also read.
- Robust to a neighbour's glow in one quadrant (as the colour test is), e.g. a quadrant median.
- Detected frames only. A coasting frame gets NaN: with no dark state, a value read at a predicted
  position could only come from the wrong place (missing is better than wrong). The erasure rules for
  coasted windows go with it.
- Colour validity and position validity are separate. Today `observations`
  (`sfm_triangulate.py:91`) drops a detection whose intensity is NaN, because NaN meant "merged blob,
  centroid between two bulbs". After this change a NaN colour only means "colour unreadable": the
  position stays valid for triangulation. `Track` gets an explicit per-frame merged flag (all False
  while the detector's merged flag is disabled) and `observations` uses it instead of the NaN test.
  A test covers a detected frame with a valid centroid and an unusable colour: it is still an
  observation.
- Background subtraction is not needed in the ratio for decoding to work (a neutral background adds
  equally to G and R and only shrinks |c|), but the ring's G + R must be well above the background
  for the value to be meaningful; samples where it is not are NaN. The builder sets the cut from the
  step-0 clip.

`decode_track` keeps its logic: slot medians and a threshold from each word's own preamble
(`(word[:3].mean() + word[3]) / 2`), so a word is read against levels from that same word. Bit 1 =
green = the high level, so `decode` and the preamble template (1110) need no change.

The gates before it are whole-track: `track_levels` computes one pair of levels and one pooled noise
over the entire track, and `fit_clock` and `assign_ids` reject tracks below `min_contrast` (6). Slow
change of c along a track counts as noise there: a correctly signed, noiseless signal whose
magnitude ramps from 0.2 to 0.8 scores 5.77 and is rejected although its word decodes (Codex probe).
Requirement: tracks decode and pass the gates through
- a brightness change of 4x along the track (bulb approaching the camera, with a neutral background
  of up to 30 levels behind the ring), and
- a white-balance drift of +-15% in the R/G gain over the track.
The builder may change how the gates measure contrast (e.g. per word window, or on the signal with
slow drift removed) to meet this; the property tested is the decode through the image-to-colour
sampler (rendered frames in, ID out), for both `fit_clock` and `assign_ids`.

### 5. Synthetic videos (`tests/synth.py`)

- `bulb_on` becomes a slot colour; every visible bulb is drawn every frame, green for 1 and red for 0,
  each with its glow halo in its own colour and the core clip leak into the other channels
  (`CORE_RB` generalised to the bulb's colour).
- Brightness of the two colours follows the balance from step 0 (equal on the candidate channel).
- A frame whose exposure (half a frame interval) spans a colour switch blends the two colours by
  time, as a real exposure does, so transition frames exist in the tests.
- Distractors: the existing constant lamp stays a steady green light (never decodes); add a steady
  warm-white lamp that the colour test must reject, and keep the mirror (reflections of bulbs 0..9,
  now in both colours).
- `just synth` renders the new code.

### 6. Tests

Existing tests are updated to the new code (renderer, detector colour tests, tracking through slots,
decode). New tests:

- a red bulb is detected; a warm-white and a yellow peak are not;
- with a static camera every bulb's track is detected in every frame whose exposure does not span a
  colour switch (no coasting at bit changes);
- a close-up bulb whose white core fills the normal ring is detected and decodes (red and green);
- decoding is unchanged by a brightness ramp along a track (bulb getting closer) and by an overall
  colour cast within the auto-white-balance range;
- the CLI full-orbit gate passes on red/green synthetic video.

## Decisions (builder's calls, made here)

- Green/OFF videos are not supported after this change: one decoder. Recordings made before it
  must be redone with the new firmware.
- The `test_strips` clip and its analysis script are throwaway; only the numbers are kept.
- No colour class is stored per detection: the slot value is sampled separately (section 4), so
  tracking stays colour-blind and a bulb's track does not split at a colour change.

## Acceptance

- `just test` (all suites, including the slow SfM test) passes.
- Step-0 numbers recorded here: `GREEN_LEVEL` / `RED_LEVEL`, colour thresholds, warm-lamp result.
- Real red/green walk-around (owner records, same room, a comparable walk): report detections per
  frame by colour, track length distribution, fraction of track ends at a colour edge, decoded IDs,
  reconstructed bulbs, scan time; compared with `tree_calib_wide.mp4` (201 decoded, 87
  reconstructed, scan 94 s). Pass: decoded IDs >= 201 and no ID reconstructed at two places
  (ambiguous count 0 and the CLI's spacing gate passes). The 90% reconstruction gate is not an
  acceptance criterion here (approach A).

## Left to the builder

- The exact ring statistic for c (quadrant median or second-least quadrant) and the low-light cut.
- Threshold values, from the step-0 clip.
- Whether `Track.intensity` is renamed.
- Where the colour levels are defined in the firmware (defaults plus `-D` overrides).
