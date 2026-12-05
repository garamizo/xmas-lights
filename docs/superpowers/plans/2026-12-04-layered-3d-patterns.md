# Layered 3D Patterns Implementation Plan

> **Superseded in part (2026-12-05):** the `-DCOMPASS` mode and measuring `FRONT_DEG` were removed. The
> calibration now puts bulb 0 on +x and `FRONT_DEG` (default 0) is the angle from bulb 0's side; see the
> spec's "Viewing direction (front)". This plan is kept as the record of how the sketch was built.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a new sketch, `patterns_layered`, shows a warm glow on every bulb with twelve 3D patterns taking turns on top (30 s each, 1.5 s crossfade) and a gold star twinkle on top, plus a compass mode to set the viewing front and a host-rendered video preview.

**Architecture:** Header-only pattern code in `Arduino/patterns_layered/` (`geometry.h`, `show.h`, `patterns.h`) that depends on FastLED and `../patterns_3d/coordinates.h` (unchanged, shared with `patterns_3d`) only and takes time as an argument, so the same code builds for the ESP32 and on the PC. A host driver (`Arduino/patterns_layered/host/patterns_host.cpp`) links it against FastLED's stub platform; Python (`src/xmas_lights/firmware_host.py`) builds and runs the driver for the pytest tests and the video preview.

**Tech Stack:** C++ (Arduino-ESP32 3.3 via pioarduino, FastLED 3.10.3), host g++ with `-std=gnu++17`, Python 3 + numpy + matplotlib + ffmpeg, pytest, just, PlatformIO.

**Spec:** `docs/superpowers/specs/2026-12-04-layered-3d-patterns-design.md` (read it; this plan argues from it).

## Global Constraints

- `Arduino/patterns_3d/` (sketch and `coordinates.h`) is not modified. The new sketch includes `../patterns_3d/coordinates.h`.
- All work in the worktree `/home/garamizo/xmas-lights/.worktrees/layered-patterns` on `feat/layered-patterns`. Never touch the main checkout.
- 450 bulbs (`NUM_LEDS` from `coordinates.h`), WS2811, data pin `LED_PIN` default 13. FastLED 3.10.3 exactly (pinned in `platformio.ini`).
- Glow: `CRGB(40, 18, 3)` on every bulb, every frame, under everything (tunable; mean output ≈ 0.08).
- Run 30 000 ms per pattern, crossfade 1 500 ms (tunable constants `RUN_MS`, `FADE_MS`).
- Power budget, measured as mean(R, G, B over all bulbs)/255 of the **composited** frame (glow + overlay + star) at global brightness 255: ≤ 0.30 averaged over a pattern's run, ≤ 0.40 for any single frame.
- Star: bulbs with normalised height `h >= 0.9` twinkle gold, added over every pattern.
- Time: all elapsed times by unsigned 32-bit subtraction (`now - t0`); never multiply raw `millis()`; continuous phases use power-of-two shifts of `now` so they stay continuous across the `millis()` wrap.
- Compositing: saturating add (`CRGB::operator+=`) of overlay and star onto the glow.
- `FRONT_DEG`: degrees counter-clockwise from +x seen from above; `#ifndef FRONT_DEG / #define FRONT_DEG 0` in `patterns_layered.ino`, overridable with `-DFRONT_DEG=N`. Flat patterns (windmill, splash, rays) use the vertical plane facing it.
- Device RNG seeded once with `random16_add_entropy(esp_random())`; host uses `random16_set_seed(seed)` from `--seed` (default 1).
- No Arduino/ESP32 API inside `geometry.h`, `show.h`, `patterns.h` (no `millis`, `Serial`, `esp_random`): they must compile on the host.
- Host FastLED build (verified working): `c++ -std=gnu++17 -O1 -ffunction-sections -fdata-sections -Wl,--gc-sections -DFASTLED_STUB_IMPL -DFASTLED_USE_STUB_ARDUINO -I<FastLED>/src -I Arduino/patterns_layered -include Arduino/patterns_layered/host/arduino_compat.h <driver> <FastLED>/src/{noise,hsv2rgb,colorpalettes,lib8tion,crgb}.cpp <FastLED>/src/fl/*.cpp -lpthread`. `--gc-sections` is required (without it unrelated FastLED objects fail to link). `host/arduino_compat.h` supplies what `coordinates.h`'s legacy classes use and the host lacks: `long random(long max)`, `long random(long min, long max)` (any body, e.g. `std::rand`; the legacy classes are never instantiated), `long map(long, long, long, long, long)`, and a `constrain` macro; it is included only by the host build.
- FastLED source for the host: `Arduino/patterns_layered/.pio/libdeps/nodemcu-32s/FastLED` (from `pio pkg install -d Arduino/patterns_layered`), overridable with env `XMAS_FASTLED`.
- Host tests skip (with a reason) when there is no `c++` or no FastLED source, like `test_firmware_encoder_matches`. During this work they must **run**, not skip: check the pytest summary.

## Review Focus

1. **Long uptime / `millis()` wrap:** the tree runs for weeks; a pattern switch or star phase across the 49.7-day wrap must not stall, jump, or stick. Test: Task 2 `test_playlist_across_wrap_with_jitter`.
2. **Uneven frame timing:** WiFi/Sinric activity on core 0 can delay frames; particles (fireworks, snow) must move by elapsed time, not per frame. Test: Task 3 and Task 5 `test_particles_speed_independent_of_frame_rate`.
3. **Pattern that draws nothing hidden by the star or glow:** each overlay is tested alone. Test: Task 3–5 `test_pattern_overlay_lights_and_moves` (parametrised over `list`).
4. **Power over a full run, including crossfades:** two patterns blended must not exceed the frame cap. Test: Task 2 `test_playlist_power` plus per-pattern `test_pattern_power`.
5. **Recalibration:** the shared `coordinates.h` keeps working for both sketches, and FRONT_DEG lives in the new sketch, not the header. Test: unchanged header tests still pass, and `patterns_3d` still builds (Task 0, Task 6).

---

### Task 0: Worktree setup, new sketch skeleton, pre-existing test fix

The user's call: a **new sketch** `Arduino/patterns_layered/`; `patterns_3d` and its `coordinates.h` stay untouched. The new sketch includes `../patterns_3d/coordinates.h` (single source of bulb positions). `test_update_header_rejects_bad_structure` **already fails on `master`** (it removes `diameter = 72`, which the header does not contain); fix it here so the baseline is green.

**Files:**
- Create: `Arduino/patterns_layered/platformio.ini` (copy of `Arduino/patterns_3d/platformio.ini`, header comment naming `patterns_layered`, plus `build_src_filter = +<*> -<.git/> -<.svn/> -<host/>`), `Arduino/patterns_layered/patterns_layered.ino` (skeleton: `#include <FastLED.h>`, `#include "../patterns_3d/coordinates.h"`, `#include "../common/alexa.h"`, `LED_PIN` default 13 with `#ifndef`, `setup()` adds the LEDs and calls `alexa_begin(255)`, `loop()` fills `CRGB(40, 18, 3)` and shows)
- Modify: `tests/test_export.py:205-216`, `justfile` (`lights-layered` recipe, a copy of `lights-3d` for `patterns_layered`)

- [ ] **Step 1: Set up the worktree**

```bash
cd /home/garamizo/xmas-lights/.worktrees/layered-patterns
python3 -m venv .env && .env/bin/pip install -q --upgrade pip setuptools wheel && .env/bin/pip install -q -e '.[dev]'
cp ../../Arduino/common/credentials.h Arduino/common/credentials.h   # gitignored, needed by pio builds
.env/bin/pytest -q -m "not slow"; echo "exit=$?"
```
Expected: exactly one failure, `test_update_header_rejects_bad_structure` (record the pass count).

- [ ] **Step 2: Fix the test**: in `test_update_header_rejects_bad_structure` replace the `text.replace("const float diameter = 72;", "")` case with `re.sub(r"const float diameter\s*=[^;]*;", "", text)` and assert that string differs from `text`. Run `.env/bin/pytest -q tests/test_export.py` → PASS.
- [ ] **Step 3: Create the sketch skeleton and recipe**, then `pio pkg install -d Arduino/patterns_layered` and `pio run -d Arduino/patterns_layered` → SUCCESS; record the `Flash:` line. `pio run -d Arduino/patterns_3d` → SUCCESS (unchanged).
- [ ] **Step 4: Verify** `.env/bin/pytest -q -m "not slow"; echo "exit=$?"` → exit 0.
- [ ] **Step 5: Commit** — `feat(patterns_layered): new sketch skeleton; fix no-op bad-structure header test`.

### Task 1: Geometry, playlist engine, host harness

**Files:**
- Create: `Arduino/patterns_layered/geometry.h`, `Arduino/patterns_layered/show.h`, `Arduino/patterns_layered/host/patterns_host.cpp`, `Arduino/patterns_layered/host/arduino_compat.h`, `src/xmas_lights/firmware_host.py`, `tests/test_patterns_layered.py`

**Interfaces:**
- Produces (C++, all `static`/`inline` in headers, single translation unit):
  - `geometry.h`: `struct Geometry { float x[NUM_LEDS], y[NUM_LEDS], z[NUM_LEDS]; float h[NUM_LEDS]; /* 0..1 from data min/max */ float angle[NUM_LEDS]; /* rad, atan2(y, x), around the x/y origin */ float radius[NUM_LEDS]; float u[NUM_LEDS]; /* horizontal coord in the plane facing FRONT: -x·sin f + y·cos f */ float zmin, zmax; };` `static Geometry geo;` `static void geometry_init(float front_deg);`
  - `show.h`: `struct Pattern { const char *name; virtual void start() = 0; virtual void draw(uint32_t ms, CRGB *out) = 0; };` (`ms` = time since this run's `start`; `out` cleared to black by the caller). `constexpr uint32_t RUN_MS = 30000, FADE_MS = 1500;` `class Show { public: Show(Pattern *const *patterns, uint8_t n); void frame(uint32_t now, CRGB *out); /* overlay only, out cleared inside */ const Pattern *current() const; const Pattern *incoming() const; /* nullptr outside a fade */ };`
- Produces (Python, `xmas_lights.firmware_host`): `ROOT: Path`, `fastled_dir() -> Path`, `build_host(build_dir: Path = ROOT / "build/patterns_host") -> Path` (raises `FileNotFoundError` naming `pio pkg install -d Arduino/patterns_layered` if FastLED is missing), `run(exe: Path, *args: str) -> str` (stdout; raises on nonzero exit with stderr).
- Driver CLI produced here: `patterns_host selftest` (exit 0, prints `selftest ok`). Later tasks add subcommands to the same file.

- [ ] **Step 1: Write the failing test**

In `tests/test_patterns_layered.py`: a module-scoped fixture `exe` that skips if `shutil.which("c++")` is None or `fastled_dir()` does not exist, else returns `build_host()`. Test:

```python
def test_show_selftest(exe):
    assert run(exe, "selftest").strip().endswith("selftest ok")
```

- [ ] **Step 2: Run it to verify it fails** — `.env/bin/pytest -q tests/test_patterns_layered.py` → FAIL (module `xmas_lights.firmware_host` missing).

- [ ] **Step 3: Implement `geometry.h`, `show.h`, `firmware_host.py`, and the driver's `selftest`**

`Show` behaviour (spec "Pattern interface and state", "Playlist"):
- Works for any `n >= 1`; the no-self-follow rule applies only when `n >= 2`. With `n == 1` there is never a fade (an instance is never blended with itself): at `RUN_MS` the pattern's `start()` is called again and `t_cur = now`.
- Lazily begins on the first `frame`: shuffles an order, starts `order[0]`, `t_cur = now`.
- When `now - t_cur >= RUN_MS` and no fade is running: take the next index from the order (reshuffle at the end of a round; if the new round's first equals the previous pattern, swap it with the second), call its `start()` once, `t_in = now`.
- During the fade, `w = min(255, (now - t_in) * 255 / FADE_MS)`; draw current (with `now - t_cur`) into buffer A and incoming (with `now - t_in`) into buffer B (both `static CRGB[NUM_LEDS]`, cleared each frame); `out[i] = blend(A[i], B[i], w)` (FastLED `blend`). When `now - t_in >= FADE_MS`: current = incoming, `t_cur = t_in` (no restart).
- Shuffle: Fisher–Yates with `random8(k)`; order array sized `n` ≤ 16.
- A pattern is visible about `RUN_MS` from its start to the next pattern's start (the fade is the last `FADE_MS` of that window plus the next pattern's first `FADE_MS`).

`selftest` (inside `patterns_host.cpp`) uses fake patterns (`struct Fake : Pattern` that counts `start()` calls, records the last `ms`, and fills `out` with its own solid colour) and asserts with a message on failure (`fprintf(stderr, ...)`, `return 1`):
- over 3 rounds with 4 fakes, each round contains every fake once, and no fake follows itself;
- `start()` is called exactly once per run (count per fake equals runs observed);
- at the frame where a fade begins the output equals the outgoing colour exactly; at `t_in + FADE_MS` it equals the incoming colour exactly;
- after promotion, the promoted fake's next `ms` equals `now - t_in` (state survives, no restart);
- a `Show` of one stateful fake: across 3 runs, `start()` is called 3 times, the fake is drawn exactly once per frame, and the `ms` it sees never decreases within a run.

`build_host`: compile the driver with the Global Constraints command into `build_dir/patterns_host`, `-I Arduino/patterns_layered`.

- [ ] **Step 4: Run tests** — `.env/bin/pytest -q tests/test_patterns_layered.py` → PASS (not skipped). `pio run -d Arduino/patterns_layered` → SUCCESS (`host/` is excluded).

- [ ] **Step 5: Commit** — `git add` the files above; `git commit -m "feat(patterns_layered): geometry, playlist engine and host test harness"`.

### Task 2: Glow, star, compass, compositing, `render` subcommand

**Files:**
- Modify: `Arduino/patterns_layered/show.h`, `Arduino/patterns_layered/host/patterns_host.cpp`, `src/xmas_lights/firmware_host.py`, `tests/test_patterns_layered.py`

**Interfaces:**
- Consumes: Task 1 `Geometry`, `Pattern`, `Show`, `build_host`, `run`.
- Produces (C++ in `show.h`): `constexpr CRGB GLOW = CRGB(40, 18, 3);` `static void draw_star(uint32_t now, CRGB *out);` (adds gold twinkle to bulbs with `geo.h[i] >= 0.9`, nothing elsewhere; per-bulb phase offset from the index; time phase `uint8_t((now >> 4) + offset)` fed to `sin8`/`cubicwave8`: truncation to 8 bits of a power-of-two shift is continuous across the 2^32 wrap, since 2^32 is a multiple of 2^4·2^8; no float division of `now`) `static void draw_compass(CRGB *out);` (sector `s = floor(((angle_deg mod 360) + 22.5) / 45) mod 8`, colour `CHSV(s * 32, 255, 160)`; ignores FRONT_DEG) `static void compose(Show &show, uint32_t now, CRGB *leds);` (glow fill, `show.frame` into a static overlay, `+=`, `draw_star` into a static buffer, `+=`).
- Produces (C++, new `patterns.h`): `static Pattern *const PATTERNS[]` and `constexpr uint8_t NUM_PATTERNS`. In this task it holds one temporary pattern, `Solid` named `solid` (`CRGB(60, 60, 60)` on every bulb; replaced in Task 3).
- Produces (driver): `patterns_host list` (one name per line from `PATTERNS`).
  `patterns_host render --layer composite|overlay|star|compass [--pattern NAME] --seconds S [--fps F=20] [--start-ms T=0] [--seed N=1] [--front-deg D=0] [--jitter] --out FILE`: writes `uint8` frames, shape `(frames, NUM_LEDS, 3)`, row-major. `--pattern` runs that pattern alone (its `start()` at `T`); `composite` without `--pattern` runs the playlist and prints `start <name> <now>` to stdout at every `start()`. `--jitter`: frame step drawn uniformly from 5..80 ms (`std::mt19937(seed)`), else `1000/F`.
- Produces (Python): `render(exe, layer, *, pattern=None, seconds, fps=20, start_ms=0, seed=1, front_deg=0.0, jitter=False) -> tuple[np.ndarray, list[tuple[str, int]]]` (frames, start events); `list_patterns(exe) -> list[str]`; `bulb_fields(front_deg=0.0) -> dict[str, np.ndarray]` with `h` and `angle` (rad) computed from `Arduino/patterns_3d/coordinates.h` the same way as `geometry_init`; `glow() -> np.ndarray` = `[40, 18, 3]`; `output(frames) -> np.ndarray` = per-frame mean of all channels / 255.

- [ ] **Step 1: Write the failing tests** (names and assertions):

```python
def test_star_alone(exe):
    f, _ = render(exe, "star", seconds=10)
    h = bulb_fields()["h"]
    assert f[:, h < 0.9].max() == 0 and f[:, h >= 0.9].max() > 0
    assert (np.diff(f.astype(int), axis=0) != 0).any()

def test_compass_sectors(exe):
    f, _ = render(exe, "compass", seconds=0.05)
    a = np.degrees(bulb_fields()["angle"]) % 360
    sector = (((a + 22.5) // 45) % 8).astype(int)
    colours = {s: {tuple(c) for c in f[0, sector == s]} for s in range(8)}
    assert all(len(c) == 1 for c in colours.values()) and len({next(iter(c)) for c in colours.values()}) == 8
    r, g, b = next(iter(colours[0])); assert r > g and r > b   # sector 0 (+x) is red

def test_composite_never_below_glow(exe):
    f, _ = render(exe, "composite", seconds=70)
    assert (f >= glow()).all()

@pytest.mark.parametrize("seed", [1, 2, 3])
def test_playlist_power(exe, seed):   # a full round plus one: every transition of that order, mid-fade frames included
    f, _ = render(exe, "composite", seconds=13 * 30 + 2, fps=10, seed=seed)
    assert output(f).max() <= 0.40

def test_playlist_across_wrap_with_jitter(exe):
    _, ev = render(exe, "composite", seconds=100, start_ms=2**32 - 50_000, jitter=True)
    t = np.array([ms for _, ms in ev], dtype=np.uint64)
    gaps = np.diff(t.astype(np.int64)) % 2**32
    assert len(ev) >= 4 and ((gaps >= 30_000) & (gaps <= 30_000 + 80)).all()

def test_star_continuous_across_wrap(exe):
    f, _ = render(exe, "star", seconds=4, fps=50, start_ms=2**32 - 2000)
    g, _ = render(exe, "star", seconds=4, fps=50, start_ms=1_000_000)
    jump = lambda x: np.abs(np.diff(x.astype(int), axis=0)).max()
    assert jump(f) <= jump(g) + 2   # no bigger step at the wrap than anywhere else
```
(Starts are `RUN_MS` apart; a fade begins on the first frame at or after the deadline, so jitter delays it by at most one 80 ms step.)

- [ ] **Step 2: Run to verify they fail** — unknown subcommand `render`.
- [ ] **Step 3: Implement** glow/star/compass/compose in `show.h`, the temporary `solid` pattern in `patterns.h`, `render`/`list` in the driver, the Python helpers.
- [ ] **Step 4: Run** `.env/bin/pytest -q tests/test_patterns_layered.py` → all PASS.
- [ ] **Step 5: Commit** — `feat(patterns_layered): warm glow, star topper, compass and host renderer`.

### Task 3: Patterns 1–3 (stripes, windmill, fireworks) and per-pattern tests

**Files:**
- Modify: `Arduino/patterns_layered/patterns.h`, `tests/test_patterns_layered.py`

**Interfaces:**
- Consumes: `Pattern`, `geo`, `render`, `list_patterns`, `output`, `bulb_fields`.
- Produces: `struct Stripes`, `struct Windmill`, `struct Fireworks` (all `: Pattern`, names `stripes`, `windmill`, `fireworks`), registered in `PATTERNS`; `solid` removed.

Pattern notes (spec "Patterns"; values tunable, budget binding):
- `stripes`: faithful port of `LinearPattern` (`coordinates.h:513-591`): random unit direction, `dist[i]` per run, period random 1000–2000 ms per tree height, 3–4 stripes, hue by position along the direction, sat 200; drop its own fade/timeout (the playlist fades). Phase from `ms` (≤ 31.5 s, no overflow).
- `windmill`: port of `AngularPattern` (`coordinates.h:416-475`) with `atan2(geo.u[i], geo.z[i] - zc)`, `zc` at 64 % of height, 10 s per turn, 2 beams of 120°, random hue, sat 50.
- Particle patterns draw random numbers only when a particle spawns (never per frame), place each spawn at its scheduled time, not the frame time, and compute each particle's look from its age (`ms - spawn_ms`), not by stepping, so the same seed gives the same picture at the same timestamp at any frame rate, even when one frame crosses several spawns.
- `fireworks`: redesign: every 1–2 s (random) spawn a burst (max 6 alive, fixed array) at a random bulb with a random hue; shell brightness peaks where `|dist - r(t)|` is small, `r` grows to half the tree height over ~1.5 s while fading; advance by `ms - last_ms`.

- [ ] **Step 1: Write the failing tests.** Module constant `PATTERN_NAMES = ["stripes", "windmill", "fireworks"]` (Tasks 4 and 5 extend it); `name` is `@pytest.mark.parametrize("name", PATTERN_NAMES)`.

```python
def test_listed_patterns_match(exe):
    assert list_patterns(exe) == PATTERN_NAMES

def test_pattern_overlay_lights_and_moves(exe, name):
    f, _ = render(exe, "overlay", pattern=name, seconds=30)
    assert f.max() > 0 and (np.diff(f.astype(int), axis=0) != 0).any()

def test_pattern_power(exe, name):   # 31.5 s: the outgoing pattern keeps drawing through the fade
    o = output(render(exe, "composite", pattern=name, seconds=31.5)[0])
    assert o.mean() <= 0.30 and o.max() <= 0.40

def test_flat_patterns_follow_front(exe):   # windmill: rotating FRONT by 90° changes the picture
    a = render(exe, "overlay", pattern="windmill", seconds=1, front_deg=0)[0]
    b = render(exe, "overlay", pattern="windmill", seconds=1, front_deg=90)[0]
    assert (a != b).any()

@pytest.mark.parametrize("fps", [10, 0.25])   # 0.25 fps: one 4 s step crosses several scheduled spawns
def test_particles_speed_independent_of_frame_rate(exe, fps, name="fireworks"):
    k = int(40 / fps)
    coarse = render(exe, "overlay", pattern=name, seconds=20, fps=fps)[0].astype(int)
    fine = render(exe, "overlay", pattern=name, seconds=20, fps=40)[0][::k].astype(int)
    n = min(len(coarse), len(fine))
    assert np.abs(coarse[:n] - fine[:n]).mean() <= 2   # same seed, same timestamps -> same picture
```
(Frames at matching timestamps must match: spawns sit at scheduled times and drawing a particle depends only on its age, so a per-frame step or frame-time spawn fails this. Float rounding allows a mean difference of a couple of levels.)

- [ ] **Step 2: Run to verify they fail** (`stripes` etc. not listed / tests error).
- [ ] **Step 3: Implement** the three structs.
- [ ] **Step 4: Run** `.env/bin/pytest -q tests/test_patterns_layered.py` → PASS. Render a quick sanity video is Task 7's job; not needed here.
- [ ] **Step 5: Commit** — `feat(patterns_layered): stripes, windmill and fireworks patterns`.

### Task 4: Patterns 4–7 (spiral, falling rings, splash, rays)

**Files:**
- Modify: `Arduino/patterns_layered/patterns.h`, `tests/test_patterns_layered.py`

**Interfaces:**
- Produces: `struct Spiral` (`spiral`), `FallingRings` (`rings`), `Splash` (`splash`), `Rays` (`rays`), registered.

Each is `B = sin(ω·t + k·field)`, brightness `max(B, 0)` (spec: intentional change from the old `(1 - clip(B)) * 255`). `ω = π` rad/s as the old firmware. Fields: spiral `3·angle` (hue follows angle, drifting with time); rings `k·h` with two to three rings over the height, moving down; splash `-k·sqrt(u² + (z - zc)²)` with `zc` at 80 % height, rings moving outward; rays `k·atan2(u, z - zc)` (old `Kqq = 4`). Colour per pattern: rainbow-by-angle or gold (`CHSV(50, …)`), implementer's call.

- [ ] **Step 1: Add the failing tests**: extend `PATTERN_NAMES` with `"spiral", "rings", "splash", "rays"`; parametrise `test_flat_patterns_follow_front` over `["windmill", "splash", "rays"]`.
- [ ] **Step 2: Run to verify failure** (unknown patterns).
- [ ] **Step 3: Implement** the four structs.
- [ ] **Step 4: Run** tests → PASS.
- [ ] **Step 5: Commit** — `feat(patterns_layered): spiral, falling rings, splash and rays from the 2020 firmware`.

### Task 5: Patterns 8–12 (candy cane, fire, clouds, snow, fill)

**Files:**
- Modify: `Arduino/patterns_layered/patterns.h`, `tests/test_patterns_layered.py`

**Interfaces:**
- Produces: `CandyCane` (`candycane`), `Fire` (`fire`), `Clouds` (`clouds`), `Snowfall` (`snow`), `FillDrain` (`fill`), registered. Final `PATTERNS` order is the spec's 1–12.

Notes: candy cane `angle + k·h` stripes, red and white, white dimmed to fit the budget; fire `inoise8(x·s, y·s, z·s - ms·v)` through `HeatColors_p`, scaled by `(1 - h)`; clouds `inoise8` drifting slowly through `OceanColors_p`/`ForestColors_p`/`PartyColors_p` (random per run), scaled down; snow ~30 flakes (fixed array) at random bulb columns `(x, y)`, falling at a fixed speed in height units per second, bulbs within a radius light white, respawn at the top, advance by elapsed time; fill: level rising 0→1 then 1→0 over the run, new random hue each cycle, scaled so a full tree fits the budget.

- [ ] **Step 1: Write the failing tests**

Extend `PATTERN_NAMES` to the final twelve: `["stripes", "windmill", "fireworks", "spiral", "rings", "splash", "rays", "candycane", "fire", "clouds", "snow", "fill"]` (so `test_listed_patterns_match` fails until all five exist).

```python
def test_snow_falls(exe):   # lit centroid height decreases over the first second
    f, _ = render(exe, "overlay", pattern="snow", seconds=1, fps=20)
    h = bulb_fields()["h"]; w = f.sum(axis=2).astype(float)
    c = (w * h).sum(1) / np.maximum(w.sum(1), 1)
    assert c[-1] < c[0]
```
Parametrise `test_particles_speed_independent_of_frame_rate`'s `name` over `["fireworks", "snow"]`.

- [ ] **Step 2: Run to verify failure.**
- [ ] **Step 3: Implement** the five structs.
- [ ] **Step 4: Run** tests → PASS (all twelve through the generic overlay and power tests).
- [ ] **Step 5: Commit** — `feat(patterns_layered): candy cane, fire, clouds, snow and fill patterns`.

### Task 6: Firmware integration

**Files:**
- Modify: `Arduino/patterns_layered/patterns_layered.ino`

**Interfaces:**
- Consumes: `geometry_init`, `Show`, `compose`, `draw_compass`, `PATTERNS`, `NUM_PATTERNS`, `GLOW`.

- [ ] **Step 1: Complete `patterns_layered.ino`**: `#ifndef FRONT_DEG #define FRONT_DEG 0 #endif` with a comment on how to measure it (compass; recalibration resets it); include `../patterns_3d/coordinates.h`, `geometry.h`, `show.h`, `patterns.h`, `../common/alexa.h`; `setup()`: `addLeds` as today, `random16_add_entropy(esp_random())`, `geometry_init(FRONT_DEG)`, `alexa_begin(BRIGHTNESS)` (it calls `Serial.begin`), then under `#ifdef COMPASS` print the sector table (`sector s: centre s*45 deg, hue s*32` plus a colour word) on `Serial`. `loop()`: `#ifdef COMPASS` glow fill + `draw_compass` added, else `compose(show, millis(), leds)`; `FastLED.show()`; every 10 s print on `Serial` the average FPS and the **worst** frame time (ms) of that window, and reset both.
- [ ] **Step 2: Build both variants**
```bash
pio run -d Arduino/patterns_layered 2>&1 | grep -E "Flash:|RAM:|SUCCESS|FAILED"
PLATFORMIO_BUILD_FLAGS=-DCOMPASS pio run -d Arduino/patterns_layered 2>&1 | grep -E "Flash:|SUCCESS|FAILED"
```
Expected: SUCCESS twice, Flash < 100 %. If it does not fit, add `board_build.partitions = min_spiffs.csv` to `platformio.ini` and rebuild.
- [ ] **Step 3: Full host suite** `.env/bin/pytest -q -m "not slow"; echo "exit=$?"` → exit 0.
- [ ] **Step 4: Commit** — `feat(patterns_layered): layered playlist firmware with compass mode`.

### Task 7: Video preview, just recipes, docs

**Files:**
- Create: `src/xmas_lights/firmware_preview.py`
- Modify: `justfile` (new `preview` recipe; `just pio` flag list gains `-DFRONT_DEG=N` and `-DCOMPASS`), `CLAUDE.md` (new `patterns_layered/` bullet next to `patterns_3d/`), `README.md` if it lists the sketches
- Test: `tests/test_patterns_layered.py`

**Interfaces:**
- Consumes: `build_host`, `render`, `bulb_fields`.
- Produces: `python -m xmas_lights.firmware_preview [PATTERN] [SECONDS=40] [--out PATH] [--fps 20] [--orbit]`; `front_deg_default() -> float` (parses `#define FRONT_DEG <n>` from `patterns_layered.ino`); `write_video(frames: np.ndarray, out: Path, fps: int, front_deg: float, orbit: bool) -> Path`. Default `PATTERN` = whole playlist (`composite`), else that pattern alone composited. Default output `build/preview_<pattern|playlist>.mp4`. Matplotlib 3D scatter of the calibrated positions on black, marker colour = frame colour, camera azimuth from `FRONT_DEG` (or slowly orbiting with `--orbit`), ffmpeg writer.
- `just preview *args`: `.env/bin/python -m xmas_lights.firmware_preview "$@"`.

- [ ] **Step 1: Write the failing tests**

```python
def test_front_deg_default_parses():
    assert front_deg_default() == 0.0

def test_preview_writes_video(exe, tmp_path):
    out = main(["stripes", "2", "--out", str(tmp_path / "p.mp4")])
    assert out.exists() and out.stat().st_size > 1000
```
(`main` returns the written path; skip the second if `shutil.which("ffmpeg")` is None.)

- [ ] **Step 2: Run to verify failure.**
- [ ] **Step 3: Implement** the module, the recipes and the docs. CLAUDE.md `patterns_layered/` bullet: includes `../patterns_3d/coordinates.h`, files (`geometry.h`, `show.h`, `patterns.h`, `host/`), the playlist, `-DFRONT_DEG`, `-DCOMPASS` and that recalibration requires re-measuring FRONT_DEG, `just preview`, the host tests' FastLED requirement (`pio pkg install -d Arduino/patterns_layered`).
- [ ] **Step 4: Run** `.env/bin/pytest -q -m "not slow"` → PASS; `just preview fire 5` writes `build/preview_fire.mp4`.
- [ ] **Step 5: Commit** — `feat(preview): host-rendered pattern video, just preview, docs`.

### Task 8: Final verification (before reviews)

- [ ] `.env/bin/pytest -q` (full, including slow) → record the count; host pattern tests show as passed, not skipped.
- [ ] Both `pio run` variants SUCCESS; record Flash %.
- [ ] Hand the user the on-tree checklist (spec "Tests"); hardware acceptance stays **pending** until they report back:
  1. Reference (no master measurement: its firmware prints no timing): the WS2811 wire limit is 450 bulbs × 30 µs ≈ 13.5 ms per `show()`, about 70 FPS at most; today's stripes run close to it.
  2. Flash with `-DCOMPASS`, read the colour facing the viewing spot, set `FRONT_DEG`, flash normally.
  3. Watch a full round (~6 min) with WiFi connected, and once with the router off (Sinric reconnecting): serial must show average ≥ 40 FPS and worst frame ≤ 50 ms in every 10 s window, crossfades included.
  4. Alexa on/off and dimming still work.
