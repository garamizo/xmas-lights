# Layered 3D patterns: warm glow background, rotating pattern playlist

Date: 2026-12-04. Branch `feat/layered-patterns`. Firmware: new sketch `Arduino/patterns_layered/`
(the user's call: a new sketch; `patterns_3d` and its `coordinates.h` stay as they are).

## Intent

The production firmware (`patterns_3d`) shows only `LinearPattern` (stripes sweeping along a
random direction), and every bulb outside a stripe is off. The user wants:

1. **A base background that is always lit** instead of off, with the moving patterns overlaid
   on it. They picked a **warm dim glow** (an even old-fashioned bulb glow on every bulb).
2. **More patterns, taking turns**: the patterns the project used to have (three classes
   defined in `coordinates.h`, of which only `LinearPattern` is used; `patterns_3d.ino` has
   the other two commented out; and four from the 2020–23 `xmas_light.ino` deleted
   in 84aa39f) plus new ones that use the calibrated 3D positions.

Success: the tree never goes dark between pattern features, cycles through every pattern
without anyone touching it, and Alexa on/off/brightness keeps working as today.

## Goals

- Warm glow on every bulb at all times, under every pattern.
- A playlist of the twelve patterns below, each running about 30 s, with a short crossfade
  between them.
- A gold "star" twinkle on the top of the tree, drawn over every pattern.
- Patterns written in one shape (a function drawing an overlay), sharing per-bulb geometry
  computed once at boot, so adding a pattern later is about ten lines.
- A host preview: the same pattern code compiled on the PC renders a video of the tree from
  the calibrated positions, so patterns can be tuned without flashing.

## Non-goals

- No change to Alexa control (`common/alexa.h`), WiFi or Sinric Pro.
- No change to `patterns_3d` (sketch and `coordinates.h`), `patterns_1d`, the calibration
  pipeline, or how `coordinates.h` values are written.
- No runtime pattern selection (Alexa modes, buttons, web UI). The playlist is fixed in code.
- No general layer engine (arbitrary stacks, blend modes per layer).

## Anti-goals (failure even if it "works")

- The glow overpowering the patterns: overlays must clearly stand out against it.
- Visible stutter or a dropped frame rate compared with today's stripes.
- A pattern that lights most of the tree at full brightness for long stretches (power: the
  strings run for hours; `patterns_1d` already halves brightness for this reason).
- A preview that reimplements the patterns in Python: it must run the firmware's own code.

## Constraints

- ESP32 NodeMCU-32S, FastLED 3.10.3, WS2811, 450 bulbs, data pin 13 (`-DLED_PIN` override).
- Flash: the app is about 96 % of the 1.25 MB app partition today. If the new code does not
  fit, switch the PlatformIO env to a partition table with a larger app slot
  (e.g. `min_spiffs.csv`); nothing on the board uses SPIFFS.
- Loop runs on core 1; Sinric Pro on core 0 only calls `FastLED.setBrightness`. Keep it so:
  the drawing code is the only writer of `leds[]`.
- `coordinates.h` is the calibration output. `export.update_header` checks that `NUM_LEDS`
  matches, keeps it, and replaces only the bodies of `height`, `diameter` and `cartesian`,
  keeping all other text; `snippet()` emits just those definitions, so a data-only header is
  supported. Coordinates are `int8_t`. `export.normalize` scales height quantiles to 0..100
  and centres x/y on their medians, so the current file spans z 0..100 and x/y about ±32,
  but nothing guarantees every bulb inside those ranges, and the x/y origin is the bulbs'
  median, not a measured trunk axis. The x/y directions have no fixed relation to the room
  (x comes from whatever axis the SfM step used, `export.py:54`).

## Approaches considered

1. **Playlist of functions, like `patterns_1d` (picked).** Shared per-bulb geometry computed at
   boot; each pattern is a function that draws an overlay; a playlist with crossfade;
   existing classes ported to this shape, in a new sketch with its own headers. One simple shape, same style as the 1D firmware; costs rewriting the classes.
2. Keep the existing classes and blend their HSV output over the glow in `loop()`. Least
   change, but the class style (per-class fade and timeout, per-bulb HSV getter) is clumsy
   for noise and particle patterns and shares no geometry.
3. A general layer engine. Most flexible; more machinery than one background, one pattern and
   a star need, with flash already tight.

The user picked 1.

## Design

### Files

- `Arduino/patterns_3d/coordinates.h`: unchanged, and the single source of bulb positions:
  the new sketch includes `../patterns_3d/coordinates.h` (as both sketches include
  `../common/alexa.h`), so a recalibration updates both. Its legacy classes call Arduino's
  `random`, `map` and `constrain`; on the device they compile as today, and the host build
  supplies those three in a small compatibility header included before it.
- `Arduino/patterns_layered/` (new PlatformIO sketch, `platformio.ini` copied from
  `patterns_3d` with `host/` excluded from the device build): headers with geometry, glow,
  patterns, star and playlist. They depend on FastLED and `coordinates.h` only, no
  Arduino/ESP32 APIs beyond what FastLED provides (time is passed in as milliseconds), so
  they compile on the host. `just lights-layered <port> [flags]` flashes it, like
  `just lights-3d`.
- `Arduino/patterns_layered/patterns_layered.ino`: `setup()` adds the LEDs, seeds FastLED's random
  generator from `esp_random()` (FastLED starts from a fixed seed, so without this every boot
  plays the same sequence; `patterns_1d` already does this), calls the geometry init and
  `alexa_begin`; `loop()` calls one draw function with `millis()` and `FastLED.show()`.
  The host driver and tests use a fixed seed so runs are reproducible.
- Host preview: a small C++ driver plus a Python renderer, and a `just preview` recipe (below).

### Shared geometry (computed once at boot)

Per bulb, from `cartesian`: normalised height `h` (0 at the lowest bulb, 1 at the highest,
from the data's own min and max, not assumed 0..100), angle around the vertical axis through
the x/y origin (the bulbs' median, close to but not a measured trunk), distance from that
axis, and the raw x/y/z. Every field is computed from the actual values, so coordinates
anywhere in the `int8_t` range work; lookups that index by a field clamp it. Floats are fine
(the ESP32 has a single-precision FPU; 450 × a few floats is a few KB of RAM).

### Pattern interface and state

Each pattern is a small struct with two functions and its own state (one static instance
per pattern; no heap):

- `start(seed)`: pick this run's random parameters (direction, colour, centre bulb) and
  compute any per-run field (distance to a point, distance along a direction). Called once
  per run.
- `draw(ms, overlay)`: `ms` is the time since this run started (unsigned 32-bit
  subtraction, see Time); writes the pattern's colours into `overlay`, cleared to black
  beforehand. Patterns with moving particles (fireworks, snowfall) keep their particles in
  the instance and advance them by the elapsed time since their previous `draw`, so uneven
  frame intervals do not change their speed. Each draws its spawns from its own small random
  generator, seeded in `start`, so neither the frame rate nor the other pattern of a crossfade
  changes which numbers a spawn gets.

The playlist owns two slots, current and incoming. At the start of a crossfade the incoming
pattern's `start` is called once; during the fade both are drawn each frame (the outgoing one
keeps running from its own start time); at the end the incoming slot becomes current with
its state intact. The same pattern is never in both slots (see Playlist).

### Time

`loop()` passes `millis()`. Everything derives elapsed times by unsigned subtraction from a
stored start (`now - t0`), so the 49.7-day `millis()` rollover is harmless. A pattern's
elapsed time is at most a run (about 32 s); continuous effects (glow, star twinkle) take
their phase from elapsed time modulo their own period. No product like `t * LEN` on raw
`millis()` (today's `LinearPattern` overflows that after about 12 h). The tests run the
playlist across a `millis()` wrap and with uneven frame steps.

### Compositing (each frame)

1. Fill every bulb with the warm glow colour.
2. Draw the current pattern into an overlay buffer. During a crossfade, draw the outgoing
   and incoming patterns into two overlay buffers and blend them by the fade position.
3. Add the overlay onto the glow with saturating addition (black overlay = pure glow).
4. Add the star topper the same way.
5. `FastLED.show()`. Global brightness (Alexa) scales everything, glow included, as today.

Starting values (to be tuned with the preview and on the tree): glow about 15 % of full,
warm white (roughly RGB 40, 18, 3 before global brightness).

### Power budget

Measured as the mean of all R, G and B values of the final composited frame (glow + overlay
+ star) over all bulbs, as a fraction of 255, at Alexa 100 % (global brightness 255):

- averaged over a pattern's full run: at most 0.30;
- any single frame: at most 0.40.

Reference: `patterns_1d`'s candy cane, which runs for hours at its default brightness 128,
averages about 0.33 on this measure, and the glow alone is about 0.08. Each pattern is
tuned to fit (e.g. the candy-cane helix uses a dimmed white, fill and colour clouds stay
well below full). The host test enforces the budget for every pattern.

### Playlist

Twelve patterns, about 30 s each, then a crossfade of about 1.5 s into the next. Order is
shuffled each round, and the first pattern of a round is never the last of the previous one,
so no pattern follows itself. A full round takes about six minutes. Randomised parameters are
chosen in `start`, so repeats look different.

### Patterns

From the current firmware:

1. **Stripes** (`LinearPattern`, faithful port): stripes moving along a random direction,
   hue by position along it, with its random period and stripe count.
2. **Windmill** (`AngularPattern`, faithful port, its plane facing `FRONT_DEG`, see
   Viewing direction): two wide beams turning around a point at about 64 % height.
3. **Fireworks** (redesign of `ExplosionPattern`): today's class lights a fixed ball around
   a random bulb and fades it over about 10 s. The new one instead spawns a burst every
   second or two at a random bulb: a bright shell that grows to about half the tree height
   while fading, each burst in its own colour, a few overlapping.

From the 2020–23 firmware (`xmas_light.ino`, git history before 84aa39f), each a travelling
sine wave `B = sin(phase)`. Intentional change: the old code lit bulbs with
`val = (1 - clip(B, 0, 1)) * 255`, so the tree was mostly lit with dark bands; here
brightness is `max(B, 0)` (bright bands, gaps showing the glow), which fits the layered
look and the power budget.

4. **Spiral**: three bands winding around the axis, turning (`sin(ωt + 3·angle)`), hue
   following the angle and drifting over time.
5. **Falling rings**: horizontal rings moving down (`sin(ωt + k·h)`).
6. **Splash**: rings spreading out from a point near the top (80 % height).
7. **Rays**: spokes turning around that point.

The old firmware alternated these between a rainbow-by-angle colouring and all gold; each
pattern here takes one of the two (builder's call per pattern, tuned in the preview).

New:

8. **Candy-cane helix**: red and (dimmed) white stripes twisting up the tree
   (angle + k·h), turning.
9. **Fire**: FastLED 3D noise (`inoise8`) on the bulb positions, scrolling upward, through a
   heat palette (dark red, orange, yellow), stronger at the base, fading toward the top.
10. **Colour clouds**: 3D noise through a soft palette (ocean, forest or party), drifting
    slowly.
11. **Snowfall**: a few dozen white flakes, each at a random (x, y) column, falling from the
    top; bulbs near a flake light up and fade behind it.
12. **Fill and drain**: a colour level rises from the base to the top, then drains back
    down, a new colour each time.

**Star topper** (always on, over every pattern): bulbs in the top 10 % of the height twinkle
gold.

### Viewing direction (front)

Windmill, Splash and Rays are flat: they live in one vertical plane (the old Splash and Rays
used only y and z). The calibration does not know which side of the tree faces the room.
The user's answer: the tree is watched mostly from one side, so these three stay flat and
face a configured front.

- `FRONT_DEG`: the compass angle (degrees around the vertical axis, 0 = the +x axis of
  `coordinates.h`, counter-clockwise seen from above) that faces the room. The three flat
  patterns use the vertical plane perpendicular to that direction. Default (user's decision,
  2026-12-05): the front is where bulb 0 is, i.e. its azimuth `atan2(y0, x0)`, computed from
  `coordinates.h` at boot, so it follows recalibrations. Overridable with `-DFRONT_DEG=N`
  (like `LED_PIN`) or a `#define FRONT_DEG` in `patterns_layered.ino`. Not in `coordinates.h`:
  the snippet the calibration writes for a fresh header would drop it.
- Choosing another angle: building with `-DCOMPASS` replaces the playlist with a compass: the tree is
  coloured in eight 45° sectors of distinct hues (sector 0, centred on 0°, is red, then
  around the hue wheel), over the glow. Look from the usual viewing spot, note the colour
  facing you, set `FRONT_DEG` to that sector's angle and reflash. The hue-to-angle table is
  printed on the serial port at boot and documented in the sketch.
- A new calibration can change the x axis; the bulb-0 default follows it, but an explicit
  `FRONT_DEG` override must be measured again after recalibrating.
- The host preview's fixed view looks from `FRONT_DEG`.

### Host preview

- A C++ driver includes `patterns.h` and `coordinates.h`, built on the PC against FastLED's
  host/stub support (FastLED 3.10.3 ships `src/platforms/stub`) or a thin shim of the few
  FastLED types and functions the patterns use (builder's call: whichever compiles reliably).
- It steps time (fixed frame rate for video; tests also use uneven steps) and writes every
  frame's 450 colours to a file.
- A Python script (in the project venv) draws the bulbs at their calibrated 3D positions,
  coloured per frame, and writes a video (ffmpeg is installed).
- `just preview [pattern|playlist] [seconds] [--front-deg D]`: one pattern, or the whole playlist
  (`playlist`, the default) with crossfades; an unknown name is a usage error.

### Tests

Host tests (pytest, skipped without a host C++ compiler, like
`test_firmware_encoder_matches`), fixed seed:

- Each pattern alone, overlay only (no glow, no star): lights some bulbs, and its frames
  change over time. This catches a pattern that draws nothing even if the star twinkles.
- Compass: each of the eight sectors gets its own hue, and sector 0 contains the +x axis.
- Star alone: lights only bulbs in the top 10 % of the height, and changes over time.
- Composite: no bulb is ever darker than the glow.
- Power budget above, for every pattern, on the composited frames.
- Playlist: a round plays every pattern once; no pattern follows itself across round
  boundaries; at a crossfade's start the output equals the outgoing pattern's, at its end
  the incoming pattern's; the incoming pattern's state survives the switch (no restart).
- Time: the playlist runs across a `millis()` wrap (start near `UINT32_MAX`) and with
  uneven frame intervals without stalls, jumps or a stuck pattern.

Other checks:

- `pio run` in `Arduino/patterns_layered` builds and fits the flash; `patterns_3d` still builds.
- Header tests are untouched (`coordinates.h` keeps its classes), except a pre-existing bug:
  `test_update_header_rejects_bad_structure` (`tests/test_export.py:211`) removes
  `const float diameter = 72;`, but the header says `66.4921`, so that case is a no-op and
  the test fails on `master`. Remove the definition by pattern instead.
- On the tree: flash, watch a full round, check frame smoothness and that Alexa on/off and
  dimming still work.

## Left to the builder

- Exact colours, speeds, sizes, glow level and crossfade time (tune with the preview), within
  the power budget.
- Integer vs float maths per pattern, as long as the frame rate holds.
- Rainbow vs gold for each of patterns 4–7.
- How the preview compiles FastLED on the host, and whether the video orbits or keeps the
  front view.
