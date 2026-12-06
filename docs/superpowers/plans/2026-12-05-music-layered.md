# music_layered Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A new ESP32 firmware `Arduino/music_layered/` that runs the `patterns_layered` playlist at all times, adds
beat explosions from the phone-portal beat tracker on top (only on confident beats), holds one pattern per song,
and is switched and dimmed by Alexa.

**Architecture:** The firmware compiles `music_portal`'s sources unchanged (wrapper `.cpp` files) and
`patterns_layered`'s headers, plus three new host-compilable headers: `layered_music.h` (beat accept rule and the
frame: playlist + bursts in `CRGB`), `song.h` (`SongDetector`) and the sketch. Shared headers get
output-preserving additions only: `wave.h` (burst helper), `show.h` (`hold`/`next`, rotation clock, in-place
star), `geometry.h` (x/y/z read from `cartesian`), `alexa.h` (state-only mode, Sinric start without WiFi).

**Tech Stack:** C++ (Arduino-ESP32 3.3 via pioarduino, FastLED 3.10.3, SinricPro 3.5.2), PlatformIO, host C++
drivers driven by pytest.

**Spec:** `docs/superpowers/specs/2026-12-05-music-layered-design.md` (read it with this plan).

## Global Constraints

- `Arduino/music_portal/` tracked files byte-identical to master: `git diff --stat master -- Arduino/music_portal` empty.
- `patterns_layered`, `patterns_3d`, `patterns_1d`, `music_3d` behave as today; shared-header changes are proven output-preserving by host tests.
- `WaveShow::render` equivalent to today's within RGB error < 1e-3, compared against a frozen copy.
- Defaults: `LED_BRIGHTNESS` 64, `BOOT_BRIGHTNESS` 8, `WIFI_TX_POWER` `WIFI_POWER_8_5dBm`, `SILENCE_DBFS` -60, `FRONT_DEG` 0, `BURST_GAIN` 1.0, `MIN_BURST_STRENGTH` 0, `SINRIC_STACK` 8192 (until measured), `POWER_LIMIT_MA` unset.
- Song flags (ms): `SONG_GAP_MS` 2000, `SONG_END_MS` 8000, `SONG_TEMPO_MS` 4000, `SONG_MIN_MS` 20000, `SONG_MAX_MS` 240000; `SONG_TEMPO_PCT` 8; tempo window 8 periods, stable = at least 6 within 5 %; candidate needs at least 4 further agreeing accepted beats.
- `SINRICPRO_NOSSL` only in `music_layered/platformio.ini`. Alexa is on in the default build; `-DNO_ALEXA` is diagnostic only.
- NVS namespace `"mlayered"`. No flash write once streaming started except the one `kStreaming` stage write.
- Partition `min_spiffs.csv`, 80 MHz DIO flash, `-O2` (as `music_portal`).
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. A phone WiFi drop or a second phone taking over mid-song: no song change, no explosion burst storm when audio returns (Task 6 test `loss_mid_song`, Task 8 board checklist).
2. Alexa commands arriving during the boot ramp or while Alexa's task failed to start: brightness never above the ramp, tree keeps running (Task 2 test `state_only_never_touches_fastled`, Task 3 `FAKE_SINRIC_FAIL` build check).
3. `millis()` wrap (49.7 days) during hold/next and crossfades (Task 5 wrap cases).
4. A song at < 70 bpm or with metrical flips (half/double time): no spurious tempo change (Task 6 `metrical_flip`, `slow_song`).
5. Bursts over the brightest patterns (fill/drain, fireworks) at `BURST_GAIN` 1: saturate, never wrap around (Task 4 `saturates`).

---

### Task 1: Worktree setup and output-preserving heap levers in `patterns_layered`

**Files:**
- Modify: `Arduino/patterns_layered/geometry.h` (drop `float x/y/z[NUM_LEDS]`)
- Modify: `Arduino/patterns_layered/show.h:93-101` (`compose_over`: star in place)
- Test: `tests/test_patterns_layered.py`

**Interfaces:**
- Produces: `geo.x[i]`, `geo.y[i]`, `geo.z[i]` keep their syntax and float values (proxy objects reading `cartesian`); `compose_over(now, overlay, leds)` unchanged signature, no static star buffer.

- [ ] **Step 1: Set up the worktree.** `just setup` (creates `.env` here; the main checkout's `.env` points at master's sources), `cp ../../Arduino/common/credentials.h Arduino/common/` (gitignored), `pio pkg install -d Arduino/patterns_layered`. Check: `.env/bin/pytest -q tests/test_patterns_layered.py` passes.

- [ ] **Step 2: Write the failing guard test** (records today's output before any change):

```python
# Frozen before the heap levers (spec "Heap levers" 2-3): the playlist must stay byte-identical.
PLAYLIST_SHA = {1: "<fill>", 7: "<fill>"}

@pytest.mark.parametrize("seed", [1, 7])
def test_playlist_bytes_frozen(exe, seed):   # 13 runs, every fade of the first round, across the millis() wrap
    f, ev = render(exe, "composite", seconds=400, fps=10, seed=seed, start_ms=0xFFFFFFFF - 200000)
    assert hashlib.sha256(f.tobytes() + repr(ev).encode()).hexdigest() == PLAYLIST_SHA[seed]
```

Fill the two hashes by running the render on the unmodified tree; commit the test with the hashes first (`test: freeze patterns_layered playlist output`).

- [ ] **Step 3: Implement.** In `Geometry`, replace `float x[NUM_LEDS], y[NUM_LEDS], z[NUM_LEDS]` with `Axis x{0}, y{1}, z{2};` where `struct Axis { int k; float operator[](int i) const { return (float)cartesian[i][k]; } };`; drop their writes in `geometry_init`. In `compose_over`, call `draw_star(now, leds)` after the overlay adds and delete the `star` buffer.

- [ ] **Step 4: Verify.** `.env/bin/pytest -q tests/test_patterns_layered.py` all pass, hashes unchanged. `pio run -d Arduino/patterns_layered` builds.

- [ ] **Step 5: Commit** `perf(layered): read x/y/z from cartesian, star in place (-6.7 KB .bss, output unchanged)`.

### Task 2: `alexa.h` state-only mode and a Sinric start that reports success

**Files:**
- Modify: `Arduino/common/alexa.h`
- Create: `tests/alexa_host.cpp` and `tests/alexa_stubs/` (`FastLED.h`, `WiFi.h`, `SinricPro.h`, `SinricProLight.h`, `credentials.h`, FreeRTOS task stubs, Arduino `map`/`constrain`; each records its calls)
- Test: `tests/test_alexa.py`

**Interfaces:**
- Produces:
  - `bool alexa_begin_sinric(uint8_t max_brightness, uint32_t stack_bytes, bool state_only);` — no WiFi/Serial calls; returns whether the task was created; keeps the handle.
  - `void alexa_begin(uint8_t max_brightness);` — today's behaviour: WiFi + Serial setup, then `alexa_begin_sinric(max, 16384, false)`.
  - `uint8_t alexa_brightness();` — 0 when off, else `map(level, 0, 100, 0, max)`; read from one `std::atomic<uint32_t>` packing power and level.
  - `TaskHandle_t alexa_task();` — nullptr if not started.

- [ ] **Step 1: Write failing tests** (`tests/test_alexa.py` builds `alexa_host.cpp` with `c++ -std=gnu++17 -I tests/alexa_stubs`; `alexa.h`'s `"credentials.h"` resolves to `Arduino/common/credentials.h` when present (its directory is searched first), else to the stub copy of `credentials.example.h` in `tests/alexa_stubs`; both only define strings. The stubs record calls):
  - `state_only_never_touches_fastled`: begin with `state_only=true`, fire power off, brightness 40, adjust +10, power on: `FastLED.setBrightness` call count 0; `alexa_brightness()` = 0, 25, 32, 32 for max 64 (Arduino's integer `map`, as today).
  - `legacy_sets_fastled`: `alexa_begin(255)`: brightness 40 sets FastLED to 102; WiFi.begin called once.
  - `begin_sinric_no_wifi`: `alexa_begin_sinric` calls neither `WiFi.begin` nor `Serial.begin`.
  - `task_failure_reported`: stub task create fails: returns false, `alexa_task()` nullptr.

- [ ] **Step 2: Run**: `.env/bin/pytest -q tests/test_alexa.py` fails (functions missing).
- [ ] **Step 3: Implement** in `alexa.h`; `alexa_apply()` skips `FastLED.setBrightness` when state-only. The Sinric task stays core 0, priority 1, with `stack_bytes`.
- [ ] **Step 4: Verify**: tests pass; `pio run` for `patterns_layered`, `patterns_3d`, `patterns_1d`, `music_3d` builds (`pio pkg install -d` each first if needed).
- [ ] **Step 5: Commit** `feat(alexa): state-only mode and a Sinric start without WiFi that reports success`.

### Task 3: `music_layered` skeleton: portal + playlist + Alexa (the heap gate)

**Files:**
- Create: `Arduino/music_layered/platformio.ini`, `music_layered.ino`, `gen_page.py` (pre-script),
  `beat_tracker.cpp`, `net_audio.cpp`, `portal_core.cpp`, `portal_server.cpp`, `boot_log.cpp` (each one line:
  `#include "../music_3d/beat_tracker.cpp"` / `#include "../music_portal/<name>.cpp"`)
- Modify: `justfile` (`lights-music-layered`, `pio` help text), `CLAUDE.md` (a `music_layered/` entry), `.gitignore` if `.pio` is not covered

**Interfaces:**
- Consumes: Task 1 headers, Task 2 `alexa_begin_sinric(LED_BRIGHTNESS, SINRIC_STACK, true)`, `alexa_brightness()`, `alexa_task()`; `music_portal`'s `net_audio_*`, `portal_*`, `boot_log_*`, `portal::boot_brightness`.
- Produces: the sketch's `loop()` with a marked spot where Task 8 inserts the music frame; the stats line.

- [ ] **Step 1: `platformio.ini`** as `music_portal`'s plus `lib_deps` ArduinoJson 7.4.3, WebSockets 2.7.3, SinricPro 3.5.2 (FastLED first), `build_flags = -O2 -DSINRICPRO_NOSSL -I${PROJECT_DIR}/../music_3d -I${PROJECT_DIR}/../music_portal -I${PROJECT_DIR}/../patterns_layered`, `extra_scripts = pre:gen_page.py`, `build_src_filter = +<*>`.
- [ ] **Step 2: `gen_page.py`**: imports `generate` from `../music_portal/gen_page.py` (by path, `importlib`) and writes `../music_portal/portal_page.h` from `../music_portal/portal.html` (the file `portal_server.cpp` finds first).
- [ ] **Step 3: `music_layered.ino`** from `music_portal.ino` with these differences only: includes `geometry.h`, `show.h`, `patterns.h` (not `coordinates.h` directly) and `../common/alexa.h`; defines the one `portal::BootLog g_boot_log`; NVS namespace `"mlayered"`; `LED_BRIGHTNESS` 64; no `WaveShow`/`ShowMix`/`rgb` yet; `geometry_init(FRONT_DEG)` and `random16_add_entropy(esp_random())` in setup; after WiFi.begin: unless `NO_ALEXA`, `alexa_begin_sinric(...)` (on false: serial line `music_layered: Alexa task failed; Alexa off this boot`); `-DFAKE_SINRIC_FAIL` makes the call skipped and treated as false; boot allocation failure: no WiFi/server/Alexa, playlist at `LED_BRIGHTNESS`. Loop: drain events (discard for now), `compose(show, millis(), leds)`, `FastLED.setBrightness(min(boot_brightness(...), NO_ALEXA ? LED_BRIGHTNESS : alexa_brightness()))` immediately before `FastLED.show()`; optional `FastLED.setMaxPowerInVoltsAndMilliamps(5, POWER_LIMIT_MA)` in setup when defined. The once-per-second line adds `sinric <connected 0/1> stack_free <uxTaskGetStackHighWaterMark(alexa_task())>` (`n/a` when `alexa_task()` is null: FreeRTOS would read a null handle as the calling task) and `largest <block>`.
- [ ] **Step 4: Verify builds:** `pio run -d Arduino/music_layered` (clean clone check: `rm Arduino/music_portal/portal_page.h` first) and with `-DNO_ALEXA`, `-DFAKE_SINRIC_FAIL`; record app size and `.bss`/static DRAM from the build output. `pio run -d Arduino/music_portal` builds; `git diff --stat master -- Arduino/music_portal` empty.
- [ ] **Step 5: Commit** `feat(music-layered): firmware skeleton: portal, layered playlist, Alexa (no TLS)`.
- [ ] **Step 6: Board checkpoint (owner).** Flash `just lights-music-layered <port>`, stream from the phone 10 min, Alexa on/off/level, router WiFi off 30 s once. Record: free heap and largest block after server start and after Sinric connects, minimum over the run, Sinric stack high-water, fps, `/log`. Gate: min free >= 20 KB, largest >= 12 KB, stats keep arriving. If it fails: apply heap lever 4 (share pattern tables) and lower `SINRIC_STACK`; if still failing, stop and ask the owner (hop queue vs Alexa). Set the `SINRIC_STACK` default from the high-water mark plus 2 KB.

### Task 4: `WaveShow` burst helper and `add_bursts`

**Files:**
- Modify: `Arduino/music_3d/wave.h`
- Create: `tests/wave_frozen.h` (today's `WaveShow::render` and its helpers, copied verbatim into `namespace frozen`)
- Modify: `tests/music_host.cpp` (modes `wavecmp`, `bursts`)
- Test: `tests/test_music_3d.py`

**Interfaces:**
- Produces (public on `music::WaveShow`):
  - `struct Burst { int c; float r, life, core; };`
  - `int bursts(int64_t now_us, int n, Burst out[3]) const;` — the live bursts (age in `[0, kBurstS)`), oldest first.
  - `static float burst_gain(const Burst& b, const int8_t* p_bulb, const int8_t* p_centre);` — `1.5f * (exp(-s*s)*life + exp(-q*q)*core)`.
  - `void bar_colour(float col[3]) const;` — `hsv(hues()[bars_ % 4], 0.9f)`.
  - `void add_bursts(int64_t now_us, const int8_t (*pos)[3], int n, float gain, float (*rgb)[3]) const;` — adds `gain * g * (0.6 col + 0.4)`, no clipping.
  - `render()` uses `bursts`, `burst_gain`, `bar_colour`, accumulating per burst and channel in today's order.

- [ ] **Step 1: Failing tests** (`music_host wavecmp` runs the same record stream as `wave` through both `frozen::WaveShow` and `music::WaveShow` and writes both outputs; `bursts` mode = `wave` records, but render records write `add_bursts(t, ..., gain=1)` on zeros):
  - `test_render_matches_frozen`: random beat sequences (strengths 0..1, downbeats, overlapping 3 bursts), forced `m` in {0, 0.3, 1}, renders every 20 ms over 30 s: `max |new - frozen| < 1e-3` and `np.array_equal` on at least 99 % of values.
  - `test_add_bursts_is_render_wave_part`: no downbeat, `m` forced 0: `clip(base + bursts) == render` within 1e-6, where base = `0.02 + 0.05 * col` per channel.
  - `test_bursts_expire`: no output 0.9 s after the last beat; zero before any beat.
- [ ] **Step 2: Run**: fail (modes/methods missing).
- [ ] **Step 3: Implement** the helper split; `render()` unchanged in arithmetic order.
- [ ] **Step 4: Verify**: `.env/bin/pytest -q tests/test_music_3d.py` all pass (existing wave tests untouched).
- [ ] **Step 5: Commit** `refactor(wave): burst helper shared by render and add_bursts`.

### Task 5: `Show::hold` / `next` and the rotation clock

**Files:**
- Modify: `Arduino/patterns_layered/show.h`
- Modify: `Arduino/patterns_layered/host/patterns_host.cpp` (selftest cases)
- Test: `tests/test_patterns_layered.py::test_show_selftest` (existing), `test_playlist_bytes_frozen` (Task 1)

**Interfaces:**
- Produces: `void Show::hold(bool on, uint32_t now);` `void Show::next(uint32_t now);` `bool Show::held() const;`. Internals: `t_rot_` (rotation start) next to `t_cur_` (animation start); the timer path and `next()` share one private `begin_fade_(uint32_t now)` (order advance, reshuffle, no-repeat swap, `n_ == 1` restart).

- [ ] **Step 1: Failing selftest cases** (4 fakes and 1 fake, each run with `t0 = 0xFFFFFFFF - 40000` so the wrap falls inside):
  - held 5 x `RUN_MS`: no `incoming()`, one `start()` total.
  - hold set while a fade runs: the fade promotes at `FADE_MS`, then nothing more while held.
  - release at t: next fade starts exactly at `t + RUN_MS`; the current fake's `ms` keeps increasing (no rewind, no `start()`).
  - release during a fade at t (fade began at t_in < t): after promotion the next fade starts at `t + RUN_MS`.
  - `next(now)` mid-run and while held: exactly one fade starting at `now`.
  - `next()` during a fade: ignored; the log of started fakes over a full round still has each fake once (order not consumed).
  - `next()` as the last of a round: reshuffled round, no immediate repeat.
  - `n_ == 1`: `next(now)` restarts the fake (`starts` + 1, `ms` from 0), never `incoming()`.
- [ ] **Step 2: Run**: `.env/bin/pytest -q tests/test_patterns_layered.py::test_show_selftest` fails.
- [ ] **Step 3: Implement.** Promotion sets `t_rot_ = t_in_`, unless a release happened during that fade: then `t_rot_` = the release time (a `release_in_fade_` flag plus its time; no wrap-unsafe comparisons).
- [ ] **Step 4: Verify**: whole `tests/test_patterns_layered.py` passes, frozen hashes unchanged.
- [ ] **Step 5: Commit** `feat(layered): Show::hold/next with a separate rotation clock`.

### Task 6: `SongDetector` (`song.h`)

**Files:**
- Create: `Arduino/music_layered/song.h` (host-compilable: `<stdint.h>`, `<math.h>`, `<algorithm>` only; `wave.h` for `ShowStatus`, `BeatEvent` from `beat_tracker.h`)
- Create: `tests/layered_host.cpp` (driver, modes `song`, `frame`, `accept`; built by `build_layered_host()` added to `src/xmas_lights/firmware_host.py`: FastLED stub flags as `build_host`, plus `-I Arduino/music_3d -I Arduino/music_layered`, sources `tests/layered_host.cpp` + `Arduino/music_3d/beat_tracker.cpp`)
- Test: `tests/test_music_layered.py`

**Interfaces:**
- Consumes: `music::ShowStatus`, `music::BeatEvent`.
- Produces:
  ```cpp
  namespace song {
  enum class Reason : uint8_t { kNone, kGap, kTempo, kCap };
  struct Config { int64_t gap_us, end_us, tempo_us, min_us, max_us; float tempo_pct; };  // defaults from SONG_* flags
  struct Beat { int64_t t_us; float period_s; bool accepted; };
  class SongDetector {
   public:
    explicit SongDetector(const Config& c = Config());
    // Once per frame. beats: this frame's events in arrival order.
    Reason step(int64_t now_us, const music::ShowStatus& st, bool audio_live, const Beat* beats, int n);
    bool music() const;
    float song_tempo_s() const;   // 0: none yet
    float stable_tempo_s() const; // 0: not stable
  };
  }
  ```
  State resets exactly as the spec's table ("Song changes").
- Driver `song` mode: input records `(kind, t_hi, t_lo, a, b, c, ...)` with kind 1 = beat (a period_s, b accepted), kind 2 = step (a flags: 1 gate, 2 calm, 4 stopped, 8 audio_live); output per step: `reason, music, song_tempo, stable_tempo`. Python helper builds sequences from a small DSL: `song(bpm, seconds)` (accepted beats every 60/bpm s with that `period_s`, status gate open, not calm, live), `gap(seconds)` (gate closed, live, no beats), `loss(seconds)` (safe status, not live), `quiet(seconds, calm_beats=False)`.

- [ ] **Step 1: Failing tests** (`tests/test_music_layered.py`, frames every 20 ms):
  - `gap_2s_changes`: song(120, 40) gap(2.0) song(120, 40): exactly one change, reason gap, at gap start + 2.0 s (+- one frame).
  - `gap_1_5s_no_change`; `gap_inside_min_window_dropped`: song(120, 10) gap(2.5) song(120, 40): no change; and none when the window ends.
  - `tempo_change`: song(120, 40) then song(100, 40) with no gap: one change, reason tempo, after 4 s and 4 agreeing beats.
  - `second_song_own_tempo`: song(120,40) gap(2.5) song(100,60): exactly one change (gap).
  - `metrical_flip`: 120 -> 60 -> 120 bpm (periods 0.5/1.0/0.5), 30 s each: no change.
  - `slow_song`: song(55, 60): no change; `jitter_and_outliers`: 5 % jitter, one 0.5 s reset period, one doubled period: no change.
  - `candidate_cancelled_by_rejected_beat` and `_by_no_beats`: no change.
  - `cap`: song(120, 300): one change, reason cap, at 240 s.
  - `quiet_room`: 120 s gate closed; 120 s gate open with calm, unaccepted beats: `music` never true, no change.
  - `music_ends`: music false 8 s after the last accepted beat, no change at that moment.
  - `loss_mid_song`: song(120,20) loss(3) song(120,20): no change, `music` stays true, tempo kept; the first period after the loss (3.5 s) does not start a candidate. `loss_10s_ends_music`. Timers freeze during a loss: `loss_freezes_min`: a change at t, then a 15 s loss starting at t+10 s, then a gap at t+12 s of live audio (inside the window: dropped; 22 s of wall time is not 20 s of live time); `loss_freezes_cap`: a 20 s loss just before the 240 s cap: the cap fires 20 s later in wall time; `loss_interrupts_gap`: 1.5 s of gap, a 2 s loss, then gap again: one change 0.5 s into the second part (the gap timer is frozen, not reset, per the spec).
- [ ] **Step 2: Run**: fail (header missing).
- [ ] **Step 3: Implement `song.h`.**
- [ ] **Step 4: Verify**: `.env/bin/pytest -q tests/test_music_layered.py`.
- [ ] **Step 5: Commit** `feat(music-layered): song change detector`.

### Task 7: `layered_music.h`: beat accept rule and the music frame

**Files:**
- Create: `Arduino/music_layered/layered_music.h` (host-compilable with the FastLED stub)
- Modify: `tests/layered_host.cpp` (modes `accept`, `frame`)
- Test: `tests/test_music_layered.py`

**Interfaces:**
- Consumes: Task 1 `compose`, Task 4 `bursts/burst_gain/bar_colour`, `music::ShowMix`, `cartesian`.
- Produces:
  - `bool accept_beat(const music::ShowStatus& st, float strength, float min_strength);` — `gate_open && !calm && !stopped && strength >= min_strength`.
  - `void add_bursts_crgb(const music::WaveShow& w, int64_t now_us, float gain, CRGB* leds);` — positions from `cartesian` (via `geometry.h`); for each live burst and bulb: `v = burst_gain * gain * (0.6 col + 0.4) * 255`, rounded, saturating add per channel; skips when `gain <= 0`.
  - `struct LiveState { uint32_t gen; uint32_t processed; int64_t advanced_us; };` and `bool audio_live_step(LiveState& s, uint32_t live_gen, uint32_t snap_gen, uint32_t processed, int64_t now_us);` — the `audio_live` rule of Task 8 Step 1.
  - `void music_frame(Show& show, uint32_t now_ms, const music::WaveShow& w, const music::ShowMix& mix, float gain_scale, int64_t now_us, CRGB* leds);` — `compose(show, now_ms, leds)` then `add_bursts_crgb(w, now_us, (1 - mix.m) * gain_scale, leds)`.
- [ ] **Step 1: Failing tests:**
  - `accept_rule`: truth table over gate/calm/stopped/strength vs `min_strength` 0 and 0.3.
  - `frame_m1_is_compose`: `m = 1`, beats present: frame bytes == `compose` bytes.
  - `frame_bursts_brighten`: `m = 0`, one beat at strength 1: bulbs within 8 units of the centre brighter, none darker than `compose`.
  - `saturates`: over a white overlay plus bursts: all channels 255, never smaller than `compose`.
  - `quiet_sequences_identical` (the flicker regression): status/beat sequences where every beat arrives with gate closed, calm, or stopped, run through the accept rule as the sketch will: every frame byte-identical to `compose`; the active-to-calm case: beats after the flip draw nothing, bursts already on screen fade with `1 - m`.
  - `min_strength_drops_weak`: with 0.3, a 0.2 beat draws nothing, a 0.5 beat draws.
  - `takeover_before_audio` and `stalled_counter` for `audio_live_step` (see Task 8 Step 1 for the rule).
- [ ] **Step 2: Run**: fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Verify**: `.env/bin/pytest -q tests/test_music_layered.py`.
- [ ] **Step 5: Commit** `feat(music-layered): accept rule and the music frame (playlist + bursts)`.

### Task 8: Wire explosions, song changes and the profile build into the firmware; board checklist

**Files:**
- Modify: `Arduino/music_layered/music_layered.ino`
- Create: `docs/music_layered_board_test.md`
- Modify: `CLAUDE.md`, `justfile` (`pio` help: the new flags)

**Interfaces:**
- Consumes: Tasks 4-7.

- [ ] **Step 1: Loop**, per spec "The frame" and "Song changes": peek status, then drain events: each `PortalEvent` → `accepted = accept_beat(st, ev.strength, MIN_BURST_STRENGTH)`; accepted → `bursts_show.on_beat(...)` (the `WaveShow` object; not named `wave`: `patterns.h` has a function `wave`); every event → `last_beat_us`; collect `song::Beat`s. `audio_live` = `net_audio_live_gen()` unchanged since the previous frame, the snapshot's `gen` equal to it, and the snapshot's `processed` advanced within the last 300 ms (the snapshot only updates after a processed hop, so after a takeover its `gen` lags the live one: that frame counts as not live). Put this in a pure function `bool audio_live_step(LiveState&, uint32_t live_gen, uint32_t snap_gen, uint32_t processed, int64_t now_us)` in `layered_music.h`, tested in Task 7 (`takeover_before_audio`: a live-gen change with the snapshot still on the old gen is not live; `stalled_counter`: no advance for 300 ms is not live). `mix.update(now_us, st, last_beat_us)`; `Reason r = detector.step(...)`; `show.hold(detector.music(), now_ms)`; on `r != kNone`: `show.next(now_ms)` and one serial line `song: change <gap|tempo|cap> after <s> s, tempo <old> -> <new> bpm`. `music_frame(show, now_ms, wave, mix, BURST_GAIN, now_us, leds)`. The once-per-second line adds `music <0/1> live <0/1> tempo <bpm>`.
- [ ] **Step 2: `-DDRAW_PROFILE`**: at boot, before WiFi, time over 50 frames each: every pattern's `draw` alone, every ordered pair's crossfade (`Show` forced via `next`), three overlapping bursts via `add_bursts_crgb`, `compose`; print per item mean/max ms and the slowest pair; then continue normally. `-DFORCE_PAIR=i,j` (pattern indices): the playlist alternates exactly those two (fade every 30 s), for the on-tree fps check.
- [ ] **Step 3: Verify builds**: default, `-DDRAW_PROFILE`, `-DFORCE_PAIR=2,10`, `-DNO_ALEXA`, `-DMIN_BURST_STRENGTH=0.3`; full suite `.env/bin/pytest -q` green; `git diff --stat master -- Arduino/music_portal` empty.
- [ ] **Step 4: Board checklist** `docs/music_layered_board_test.md`: the spec's Testing "Board" items as numbered steps with what to record and the pass marks (heap, draw/profile + `FORCE_PAIR` slowest pair >= 30 fps, event age p95 vs `music_portal` + 10 ms, Alexa, flicker 2-min quiet room zero explosions → `MIN_BURST_STRENGTH` lever, song changes 5-song playlist rules, WiFi drop mid-song no switch).
- [ ] **Step 5: Docs**: `CLAUDE.md` `music_layered/` entry (files, reuse of `music_portal` sources and the generated page header, flags, NOSSL, NVS namespace, `just lights-music-layered`); `common/` line updated (`music_layered` uses `alexa_begin_sinric`).
- [ ] **Step 6: Commit** `feat(music-layered): explosions on confident beats, one pattern per song, profile build`.
- [ ] **Step 7: Board run (owner)** per the checklist; record numbers in the spec's Status or a results section.
