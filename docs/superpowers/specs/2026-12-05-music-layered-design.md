# music_layered: the layered playlist with beat explosions, Alexa and the phone portal

Status: design, 2026-12-05. Branch `feat/music-layered` (from master 04e2847, which holds the 22 kHz portal).

## Intent

The owner likes `patterns_layered`'s look (warm glow, the 12-pattern playlist, the gold star) and wants the
tree to react to music without giving that look up. Today's music firmware (`music_portal`) switches between
two whole shows: the calm show (warm white, ~0.6) when it is quiet or unsure and the wave show (near-black
base, coloured bursts and a rising downbeat band) on confident beats. With the phone mic streaming and no
music playing, the tree visibly flickers. The suspected mechanism (not yet confirmed on the board) is the mix
`m` dropping on stray beats from room noise and climbing back, which swings the whole tree between warm white
and near-black. Weak beats also draw bursts directly.

The new firmware keeps the layered playlist on all the time and adds the wave show's explosions (bursts) on
top, only while the tracker is confident there is music. The background never changes because of audio, so
silence can at worst lose an explosion, never make the tree jump.

There is no I2S microphone yet: the audio comes from a phone's Chrome over the portal (`music_portal`'s
WebSocket protocol, unchanged). Alexa (Sinric Pro) turns the tree on and off and sets its brightness, as on
`patterns_layered`.

## Goals

- A new PlatformIO firmware `Arduino/music_layered/`, flashed with `just lights-music-layered <port> [-D flags]`.
- The `patterns_layered` playlist (glow, 12 patterns, 30 s runs, 1.5 s crossfades, star) runs from boot,
  whether or not anyone streams, unchanged in look (same `Show`, `compose`, `PATTERNS`,
  `FRONT_DEG`).
- Explosions on top: the wave show's bursts (one per beat, centred on a hashed bulb, radius and brightness
  scaled by the beat's strength, colour by bar: red, green, gold, ice blue), added to the composited frame
  with saturating adds.
- One pattern per song (owner's choice, 2026-12-05): while music plays, the pattern holds for the whole song
  and the playlist moves on (the usual 1.5 s crossfade) at each song change, detected from a silent gap or a
  tempo jump, with a 4-minute cap per pattern. With no music, the 30 s rotation runs as today. See "Song
  changes".
- Strict silence (owner's choice, 2026-12-05): a beat draws an explosion only if the tracker is confident
  when the draw loop takes it: the latest status says gate open, not `calm`, not stopped. Otherwise the beat is
  dropped (not drawn, not counted for the bar colour). The tracker turns confident after two regular beats, so
  the first beat or two of a song draw nothing; that is accepted.
- Explosions already on screen fade with the existing `ShowMix`: drawn at gain `1 - m` (a 0.25 s fade on a
  sudden stop, 1.5 s when it goes quiet or unsure, a 0.3 s fade in on confirmed beats).
- If the quiet-room board test still shows explosions, the next lever is a minimum beat strength (option B,
  pre-agreed): beats below it draw nothing, `-DMIN_BURST_STRENGTH` (default 0: off).
- The phone portal as in `music_portal`: `GET /` page, `GET /data`, `GET /log`, `/ws?rate=22000` audio,
  stats JSON, one session at a time.
- Alexa on/off and brightness through `common/alexa.h`, Alexa's 100 % = `LED_BRIGHTNESS`.
- The board stays up on the tree's supply: dim boot and 3 s ramp, WiFi TX power 8.5 dBm, boot log at `/log`,
  as in `music_portal`.

## Non-goals

- `music_portal` and its files are not modified (tracked files byte-identical). It stays the known-good
  fallback during board tests. `music_3d` and `patterns_layered` behave exactly as today: their shared
  headers (`wave.h`, `geometry.h`, `show.h`, `patterns.h`, `alexa.h`) may change only where the output stays
  the same, proven by host tests (see Heap levers and Explosions).
- No downbeat band, no calm show, no breath: only the bursts. (The band is a horizontal sweep of the whole tree
  and would fight the patterns.)
- Patterns do not follow tempo or loudness (only the choice of when to change pattern does).
- Song changes are a heuristic: two songs with no gap and the same tempo are not told apart (the 4-minute cap
  covers that); no song identification, no lyrics/key/timbre analysis.
- The portal page is reused as is: its in-browser tree preview keeps drawing the wave show (its own JS twin),
  which no longer matches what this tree shows. Its stats, level meter and beat indicators stay valid.
- No I2S microphone path. When the mic arrives, swapping the audio source is a later change.
- No https, no Tailscale (owner decisions recorded for `music_portal`).
- `just preview` (the PC video renderer) does not gain explosions.

## Anti-goals

- Any brightness change of the background driven by audio level or tracker state (that is the flicker).
- A firmware that resets or lock-ups on the tree's supply more than `music_portal` does at the same brightness.
- WiFi receive starvation mid-stream (seen before when the free heap after server start fell to ~55 KB).

## Constraints and facts

- Heap (the main risk). `music_portal` measured 93.6 KB free after server start at 22 kHz. WiFi receive
  buffers ran out mid-stream once the free heap after server start was ~55 KB (largest block 11.7 KB). The
  additions:
  - Sinric Pro: its task stack (16 KB today in `alexa.h`), the WebSockets client and ArduinoJson documents,
    plus TLS: an mbedTLS handshake takes roughly 40-50 KB at its peak, which this firmware cannot afford.
  - The layered show's static buffers (DRAM `.bss` comes out of the same heap): `geo` in `geometry.h`
    (seven 450-float tables, 12.6 KB), per-bulb `float` tables in Stripes, Windmill, Splash, Rays
    (4 x 1.8 KB) and `CRGB` buffers in `show.h` (4 x 1.35 KB), ~25 KB.
  - Removed: the portal's `float rgb[450][3]` (5.4 KB); bursts are drawn straight into `CRGB`.
  - Net: ~20 KB more `.bss`, plus the Sinric task stack and its client buffers. From 93.6 KB that is ~57 KB
    free after server start with today's 16 KB Sinric stack, ~66 KB with 8 KB, before Sinric's own
    allocations: at or near the old failure point. The heap is therefore a feasibility gate, measured first
    (see Testing), and the savings under "Heap levers" are part of the design, not an afterthought.
- Core 1 is shared: the tracker's back half (priority 3, ~5.1 ms per 10 ms hop) runs above the LED loop.
  The wave show drew at 46-48 fps while streaming; the layered patterns cost more per frame (two patterns
  plus a blend during crossfades, `sinf`/`fmodf`/noise per bulb), not yet measured next to the tracker.
- Flash: `music_portal` 1.18 MB, `patterns_layered` 1.28 MB (with WiFi, Sinric, TLS). The combination fits in
  `min_spiffs.csv`'s 1.875 MB app slot with room (estimate ~1.45 MB; the build reports the real number).
- The tree browns out at brightness 255; it was reported working at 64.
- `alexa.h` today owns WiFi (`WiFi.begin`, `setSleep`, `setAutoReconnect`), calls `Serial.begin`, and sets
  `FastLED.setBrightness` from its callbacks. The portal sketch owns WiFi too (TX power must be set between
  `WiFi.mode` and `WiFi.begin`) and sets the brightness every frame from its boot ramp.
- `coordinates.h` has no include guard: once per translation unit. `geometry.h` includes it.
- No flash writes while a session streams (a flash write stalls both cores' cache; the tracker reads its
  tables from flash every hop). Sinric Pro's `restoreDeviceStates` asks the server for the state; it does not
  write flash.

## Approaches considered

1. Turn `music_portal` into this show in place: smallest, one firmware to maintain, but the known-good portal
   goes away during board testing.
2. A new firmware next to it that compiles `music_portal`'s sources (chosen by the owner). `music_portal`
   stays untouched as a fallback. Cost: a second sketch (~300 lines of setup: boot log, WiFi, ramp, stats) that
   can drift from the portal's.
3. Add the portal and tracker to `patterns_layered`: doubles that firmware, needs a new partition table, and
   every tree without a phone would carry the music code. Dropped.

## Design

### Project layout

`Arduino/music_layered/`:

- `platformio.ini`: the portal's platform, board, `min_spiffs.csv`, 80 MHz DIO flash, `-O2` (as
  `music_portal`); `lib_deps` FastLED 3.10.3 and the Sinric stack pinned as in `patterns_layered`
  (ArduinoJson 7.4.3, WebSockets 2.7.3, SinricPro 3.5.2); `build_flags` `-O2 -DSINRICPRO_NOSSL`, include
  paths for `../music_3d`, `../music_portal`, `../patterns_layered`.
- `music_layered.ino`: the sketch (below).
- One-line wrapper `.cpp` files that compile the shared sources into this firmware, the way
  `music_portal/core.cpp` compiles `../music_3d/beat_tracker.cpp`: `beat_tracker.cpp`, and `music_portal`'s
  `net_audio.cpp`, `portal_core.cpp`, `portal_server.cpp`, `boot_log.cpp`.
- The page header: `portal_server.cpp` includes `"portal_page.h"`, which the compiler finds next to
  `portal_server.cpp` first. So this project's pre-script regenerates `../music_portal/portal_page.h` (the
  gitignored generated file) with `music_portal/gen_page.py`'s `generate()`, so a fresh clone builds and a
  stale copy is never used.
- A host-compilable header `layered_music.h` (no Arduino/IDF includes beyond what the `patterns_layered`
  host stub provides) with the one frame function, so the composite is tested on the PC.

### Explosions: `WaveShow::add_bursts` in `wave.h`

A new public method on `music::WaveShow`:

```cpp
// Adds the bursts of the last 3 beats younger than kBurstS, times `gain` (0..1), to rgb (0..1 floats, not
// clipped here). The same per-bulb term render() uses for its wave part.
void add_bursts(int64_t now_us, const int8_t (*pos)[3], int n, float gain, float (*rgb)[3]) const;
```

`render()` is refactored to build its burst list and per-bulb term through the same private helper, so the two
cannot drift. The helper returns each burst's gain separately and `render()` keeps accumulating per burst and
per channel in today's order, so its arithmetic is unchanged; the requirement is equivalence within the
existing tests' tolerance (`tests/test_music_3d.py`, RGB error < 1e-3), plus a new host test that compares the
refactored `render()` with a frozen copy of today's on overlapping bursts, a band, clipping and partial mixes. The burst colour is `0.6 * col + 0.4` with `col` the bar's hue at
saturation 0.9, as today.

Integer variant: the firmware path needs `CRGB`, not 450 x 3 floats (heap). The helper is written per bulb
(`burst_at(i, ...) -> float g` plus the bar colour), so the firmware adds `g * gain * (0.6 col + 0.4) * 255`
straight into each `CRGB` with saturation, without a float frame buffer. How the helper is split is left to the
builder; the constraints are: one source for the burst geometry and timing, no 5.4 KB float frame buffer in the
firmware, and `render()` unchanged.

### The frame (`layered_music.h`, called from `loop()`)

```
compose(show, now_ms, leds)                 // patterns_layered: glow + playlist overlay + star (unchanged)
gain = 1 - mix.m                            // ShowMix, stepped once per frame as in music_portal
if gain > 0: for each bulb: leds[i] += burst colour * g_i * gain   (saturating, per channel, 0..255)
```

- Two clocks: the playlist uses `millis()` (uint32, as `patterns_layered`); beats, `ShowMix` and bursts use
  `esp_timer_get_time()` (int64 us, the tracker's capture clock), as in `music_portal`. They are not mixed.
- `ShowMix::update` gets the same inputs as in `music_portal` (the status mailbox, the last beat time). Its
  `breath` output is unused.
- Each frame: peek the status first, then drain the beat events; each event goes to `WaveShow::on_beat` only
  if that status has `gate_open && !calm && !stopped` (and, with the lever on, its strength is at least
  `MIN_BURST_STRENGTH`). The net-audio back task sends a hop's beat before it overwrites that hop's status, so
  the status the loop sees is at most one hop (10 ms) older than the beat; confidence changes only when a beat
  is scored (3 frames after it) or after 4 s without beats, so a one-hop lag is harmless. `last_beat_us` (for
  `ShowMix`) takes every beat, accepted or not, as in `music_portal` (`ShowMix` itself ignores beats while
  calm). The accept rule is a small pure function in `layered_music.h`.
- Alexa off (brightness 0): the frame is still computed and shown; FastLED's brightness does the dark.

### Song changes (`song.h`, host-compilable)

A `SongDetector` stepped once per frame with the board time, the latest status, the beats the draw loop took
this frame (each with the accept verdict from the explosions' rule: gate open, not calm, not stopped) and an
`audio_live` flag. Outputs: `music()` (a song is playing) and a one-shot `change()` with a reason (gap, tempo,
cap) for the playlist. All times are int64 us on the board clock; all durations below are build flags
(`SONG_*`).

Audio availability. Losing the stream is not silence: after 500 ms without processed audio `net_audio.cpp`
publishes `safe_status` (gate closed, calm), which looks exactly like a pause. The sketch therefore passes
`audio_live` = the snapshot's processed-hop counter advanced within the last 300 ms and the live session
generation is unchanged since the previous frame. While not live, every timer of the detector is frozen
(gap, tempo, end, cap), no change fires, and the tempo history is cleared (the first period after a loss
spans the loss). A loss longer than `SONG_END_MS` ends the music. A new session (generation change) is a loss
too, with the same rules, never a song change by itself.

State and when it resets:

| event | music | tempo history | song tempo | pending tempo | gap latch | 20 s anchor |
|---|---|---|---|---|---|---|
| first accepted beat (music starts) | on | empty | none | none | clear | now |
| any change (gap, tempo, cap) | on | empty | none | none | set (gap) / clear | now |
| music ends (8 s of live audio, no accepted beat; or a loss > 8 s) | off | empty | none | none | clear | - |
| audio loss (not live) | kept | empty | kept | none | kept | kept |

- Music starts at the first accepted beat and ends after `SONG_END_MS` (8 s) of live audio with no accepted
  beat. The pattern does not change when music ends; the 30 s rotation resumes (see `Show` below).
- Gap: while music plays and audio is live, the observed status `(gate closed || stopped)` held continuously
  for `SONG_GAP_MS` (2 s of status, which needs roughly 2.3-3 s of acoustic silence: the silence gate averages
  250 ms and the stop flag takes over 1 s) fires a change, then sets the gap latch: no further gap change until
  an accepted beat has arrived since. The crossfade starts then and may finish after the next song has begun.
- Tempo: the input is `period_s` of every beat event the loop took (accepted or not): the tracker sets it from
  the previous reported beat before gating, so gated or rejected beats do not inflate it; missed internal beats,
  a discontinuity or a full reset (0.5) can give outliers, which the stability rule absorbs. The tempo is the
  median of the last 8 periods, stable when at least 6 lie within 5 % of it. The song tempo is the first stable
  tempo after music start or a change. A candidate is a stable tempo more than `SONG_TEMPO_PCT` (8 %) away from
  the song tempo, after folding the ratio by factors of 2 (half and double time are the same song). It fires a
  change only after `SONG_TEMPO_MS` (4 s) and at least 4 further accepted beats that all agree with the
  candidate (within 5 %). It is cancelled by a rejected beat, by no accepted beat for 2 x the candidate period,
  by audio loss, or by the stable tempo returning to the song tempo. A candidate inside the 20 s window is
  cancelled, not deferred: it must build up again from scratch after the window.
- Cap: `SONG_MAX_MS` (4 min) since the 20 s anchor while music plays fires a change (reason cap).
- Per-pattern cap (in the sketch's per-frame song step, `song_frame` in `layered_music.h`, not the detector):
  a pattern that has been on screen for `SONG_MAX_MS` since its crossfade in began moves on (reason cap),
  held or not, and the detector re-anchors as at its own cap. The detector re-anchors at every music start and a
  release gives a fresh 30 s, so without it a tracker that keeps losing and regaining confidence could hold one
  pattern forever.
- Minimum: no change within `SONG_MIN_MS` (20 s) of the anchor (music start or the previous change). A gap
  inside the window is dropped and still sets the gap latch.
- The detector never fires without accepted beats in the current song, so a quiet room (strict silence) cannot
  change the pattern early; there the 30 s rotation runs.
- Every change prints one serial line (reason, the pattern's on-screen time, old and new tempo, "-" when not
  known: the new tempo of a gap or cap change, an old one before the song had a stable tempo); the once-per-second line carries
  `music`, `audio_live` and the song tempo, for tuning on the board.

`Show` (in `patterns_layered/show.h`) gains two methods and a read-only accessor (`run_start()`: when the
current pattern's crossfade in began, for the per-pattern cap); `patterns_layered` does not call them, so its
playlist is byte-identical to today's (selftest and renders).

- A separate rotation clock: `t_rot_`, the time the 30 s count started, next to `t_cur_` (the animation clock,
  never touched by the new methods: a pattern's animation never rewinds without its `start()`). Without the new
  calls `t_rot_` always equals `t_cur_`, so today's timing is unchanged.
- `hold(bool on, uint32_t now)`: while held, the rotation never starts a crossfade (a crossfade already running
  still completes and promotes). Releasing sets `t_rot_ = now`: the current pattern gets a fresh 30 s without
  restarting. Promotion sets `t_rot_ = t_in_` unless a release happened during the fade, in which case the later
  of the two wins.
- `next(uint32_t now)`: starts the crossfade to the next pattern in the shuffled order now, exactly as the timer
  path does (including the reshuffle at the end of a round and the no-immediate-repeat swap). Ignored while a
  crossfade runs, without consuming the order. With a single pattern (`n_ == 1`) it restarts the pattern
  (`start()`, both clocks = now) as the timer path does, never crossfading a pattern with itself.
- The sketch calls `hold(detector.music(), now)` each frame and `next(now)` on `change()` or the per-pattern
  cap, all through `song_frame`. (`Show` times are
  `millis()`, uint32; the detector's are int64 us; the sketch converts at the call.)

### Brightness

- `LED_BRIGHTNESS` (default 64 in this firmware, not 255: the tree's supply) is Alexa's 100 %.
- The final brightness each frame: `min(boot_ramp(now), alexa_level)`, where `boot_ramp` is `music_portal`'s
  `portal::boot_brightness` (`BOOT_BRIGHTNESS` 8 until the server is up, then 3 s to `LED_BRIGHTNESS`) and
  `alexa_level` is Alexa's power and percentage mapped to `0..LED_BRIGHTNESS`. The loop sets it every frame.
- Optional power cap `-DPOWER_LIMIT_MA=N` (5 V, through FastLED's `setMaxPowerInVoltsAndMilliamps`); unset by
  default, because FastLED's power model is for 5 V WS2812 and the tree's bulbs and supply rating are not
  recorded. It is a lever for board tests, not a guarantee.

### Alexa: changes to `common/alexa.h`

Backward-compatible additions only; `patterns_3d`, `patterns_1d`, `patterns_layered`, `music_3d` keep calling
`alexa_begin(max)` and behave as today.

- A way to start Sinric Pro without touching WiFi or Serial (the portal sketch owns both), e.g.
  `alexa_begin_sinric(uint8_t max, uint32_t stack_bytes)`; `alexa_begin(max)` becomes WiFi/Serial setup plus
  that call with today's 16 KB stack.
- A state-only mode for this firmware: the callbacks (Sinric task, core 0) only store power and level, in one
  atomic value, and never call FastLED; the draw loop alone sets the brightness, right before
  `FastLED.show()`. A restored or commanded state can then never bypass the boot ramp, not even for one frame.
  The existing firmwares keep callback-set brightness as today.
- Start-up reports success: the Sinric start returns whether the task was created and keeps its handle (for
  the stack high-water mark in the stats line). If it fails (late, after WiFi has started): a serial line,
  Alexa stays off for this boot, the playlist, portal and WiFi run on, the tree stays at the ramp's brightness.
  The boot log is unchanged by it. Host test or `-DFAKE_SINRIC_FAIL` build to exercise the path.
- Alexa is required in the shipped default. `-DNO_ALEXA` is a diagnostic build only.
- `SINRICPRO_NOSSL` is set in this firmware's `platformio.ini` only: Sinric Pro connects with a plain
  WebSocket on port 80. Messages stay HMAC-signed with `APP_SECRET` (a forged command is rejected); an observer
  on the path can see on/off and the level. The other firmwares keep TLS.
- The Sinric task stays on core 0 at priority 1 (below the httpd task at 2 and the front audio task at 3).
  Its stack size is a flag `-DSINRIC_STACK` (default to be measured on the board: start at 8 KB without TLS,
  check the task's stack high-water mark, which the stats line prints).

### The sketch (`music_layered.ino`)

Starts from `music_portal.ino` and changes only what this design needs:

- Boot order: `net_audio_reserve()`, `portal_reserve()`, the event queue and status mailbox,
  `net_audio_begin()` first (contiguous blocks before anything fragments the heap), as today. Then FastLED,
  Serial, the boot log, the WiFi setup (mode, TX power, sleep off, auto-reconnect, begin), then
  `alexa_begin_sinric`. `geometry_init(FRONT_DEG)` and `random16_add_entropy(esp_random())` as in
  `patterns_layered`.
- On a boot allocation failure: no WiFi, no server, no Alexa, the playlist alone, ramped from `BOOT_BRIGHTNESS`
  to `LED_BRIGHTNESS` over 3 s from the end of `setup()` (no WiFi will start: nothing to protect) (the
  portal shows warm white in that case; here the playlist is the safe show).
- The draw loop: peek the status, drain beat events against it, `mix.update`, the song step (detector, hold,
  next, per-pattern cap), the frame above, brightness, `FastLED.show()`.
  Draw stats, the once-per-second serial line and `portal_set_draw_stats` as in `music_portal`; the serial line
  adds the Sinric connection state and the Sinric task's stack high-water mark.
- Boot log: as `music_portal`, in its own NVS namespace (`"mlayered"`) so a board that switches firmwares
  does not mix the two logs. The `BootStage` list is reused; Sinric connected is not a stage. As in
  `music_portal`, the first session's start writes the log once (stage `kStreaming`): one flash write at the
  start of the first stream per boot, accepted (the portal lives with it; the tracker loses at most a hop or
  two there, which it already handles as a discontinuity). No other write once streaming has started.
- `FRONT_DEG` as in `patterns_layered` (`#define` in the `.ino`, default 0, `-DFRONT_DEG=N`).
- Flags: `LED_PIN`, `LED_BRIGHTNESS` (64), `BOOT_BRIGHTNESS` (8), `WIFI_TX_POWER` (8.5 dBm), `SILENCE_DBFS`,
  `FRONT_DEG`, `SINRIC_STACK`, `POWER_LIMIT_MA`, `BURST_GAIN` (1.0: the wave show's bursts as they are; a
  lever if they white out over bright patterns or vanish over them, judged on the tree), `-DNO_ALEXA` (builds
  without Sinric, to tell a heap or supply problem from an Alexa one on the board), and `-DDRAW_PROFILE`
  (timing build, like the portal's `TRACKER_PROFILE`: at boot, times each pattern's draw, the slowest
  crossfade pair, three overlapping bursts and `compose`, prints them, then runs normally).

### Heap levers (output-preserving, in this order)

1. Sinric task stack at the measured need (`SINRIC_STACK`, start 8 KB without TLS).
2. `geo.x`, `geo.y`, `geo.z` read from `cartesian` instead of float copies (exactly the same values: int8 to
   float), -5.4 KB. Proven by a byte-identical playlist render before/after on the host.
3. `show.h`'s separate star buffer dropped (`draw_star` adds straight into `leds` after the overlay: the star
   buffer starts black, so adding it is the same saturating add), -1.35 KB. Same proof.
4. The per-pattern per-bulb tables (Stripes, Windmill, Splash, Rays) shared between the two live slots, -3.6 KB.
   Only if 1-3 are not enough: it touches pattern lifetimes.
Lever 1 is applied from the start; 2 and 3 are cheap and host-provable and are applied from the start too; 4
only if the board measurement asks for it.

### Repo wiring

- `justfile`: `lights-music-layered *args` (same shape as `lights-portal`).
- `CLAUDE.md`: a `music_layered/` entry (what it is, files, flags, the reuse of `music_portal`'s sources, the
  NOSSL note). `README` if it lists firmwares.
- `.gitignore`: `Arduino/music_layered/.pio/` if not covered by an existing pattern.

## Testing

Host (pytest, `tests/test_music_layered.py`, plus additions to `tests/test_music_3d.py`):

- `render()` unchanged: the existing golden and conformance tests pass without regenerating fixtures.
- `add_bursts` agrees with `render()`: with no downbeat yet (no band) and `m = 0`, `render()` equals
  `clip(base + bursts)`; checked over a beat sequence and many instants.
- The composite (`layered_music.h`, compiled with `patterns_layered`'s FastLED host stub): with `m = 1` the
  frame is byte-identical to `compose()` alone; with beats and `m = 0` bulbs near a burst centre get brighter
  and none get darker; adds saturate at 255; status/beat sequences for the accept rule leave the frame identical to `compose()` when
  every beat arrives with the gate closed, `calm` true or stopped (the flicker regression), including an
  active-to-calm transition (beats after the flip draw nothing; bursts already on screen fade with `1 - m`);
  beats with a confident status draw; `MIN_BURST_STRENGTH` drops weaker beats only.
- `Show::hold`/`next` (patterns_layered's host selftest, extended), each also across the `uint32_t` wrap: a
  held playlist never starts a crossfade; a crossfade running when the hold starts completes; release mid-run
  and release during a fade give a fresh 30 s without restarting the pattern (its draw times continue);
  `next()` mid-run and while held starts exactly one crossfade; `next()` during a fade is ignored and does not
  consume the shuffle order; `next()` at the end of a shuffled round reshuffles without an immediate repeat;
  `n_ == 1` restarts the one pattern; without the new calls the playlist is byte-identical to today's renders.
- `SongDetector`, per rule and over multi-song sequences (synthetic status, beats and `audio_live`): songs
  separated by status gaps of 2.0 s give one change each, 1.5 s gaps none; 120 -> 100 bpm with no gap gives one
  change; after a gap from 120 to 100 bpm the second song gets its own tempo (no extra tempo change); 120 -> 60
  -> 120 (metrical flips) gives none; jittery periods within 5 % and single outliers (a 0.5 s reset period, a
  doubled period) give none; a candidate followed by a rejected beat, or by no beats, is cancelled; a gap or
  candidate inside the 20 s window is dropped and does not fire when the window ends; a 5-minute song gives one
  cap change at 4 min; a quiet room (gate closed, or gate open with calm beats only) gives no music and no
  change; music ends 8 s after the last accepted beat; a 3 s stream loss mid-song (safe status, `audio_live`
  false), a reconnect and a takeover give no change and no tempo change from the loss-spanning period; a 10 s
  loss ends the music.
- `alexa.h`: the existing firmwares still build (`pio run` for `patterns_layered`, `patterns_3d`,
  `patterns_1d`, `music_3d`).
- Build: `pio run -d Arduino/music_layered` succeeds from a clean tree (the page header generated); the app
  size is recorded. `music_portal` builds and its tracked files are unchanged (`git diff --stat master --
  Arduino/music_portal` empty).
- Full suite `.env/bin/pytest -q` green.

Board (the owner, on the tree's supply, brightness 64, Android Chrome; the builder writes the checklist).
The heap gate comes first: the plan reaches a flashable firmware with the portal, the playlist and Sinric
before the polish, and measures it.

- Boot: every allocation ok; dim boot, then the ramp; the playlist runs with no phone connected.
- Heap (feasibility gate): free heap and largest free block after server start and after Sinric connects,
  recorded. A 10-minute streaming session during which Sinric reconnects at least once (the home router's
  WiFi off for 30 s, then on) and Alexa commands arrive: minimum free heap >= 20 KB, largest block >= 12 KB, no WiFi stalls (the page's stats keep
  arriving), no resets in `/log`.
- Draw: the `DRAW_PROFILE` numbers recorded; while streaming, fps >= 30 and p99 frame <= 50 ms over the
  10-minute run, and >= 30 fps over the slowest crossfade pair with bursts on screen (the profile build gives
  the pair; a `-DFORCE_PAIR=a,b` flag, or the profile's own run of it, forces it on the tree). Event age p95 no
  more than 10 ms above `music_portal`'s on the same phone and room; hop-queue overruns and discontinuities
  not above `music_portal`'s.
- Alexa: on, off, a level, "brighten" while streaming; the boot ramp is not overridden by a restored state
  above `LED_BRIGHTNESS`.
- Flicker (pass/fail): the phone streaming in a quiet room for 2 minutes: zero explosions and no visible
  change from the playlist alone. If it fails, set `MIN_BURST_STRENGTH` from the logged beat strengths and
  repeat. Then music: explosions on the beats within a few seconds.
- If the heap fails: `-DNO_ALEXA` build to confirm, then shrink `SINRIC_STACK`.
- Song changes: a playlist of 5 songs played from another device near the phone, with pauses of at least 3 s
  between most songs and one pair crossfaded with no pause at clearly different tempi (both at least 70 bpm),
  each song at least 30 s. "Switch" = the crossfade starts (the serial line gives the time and reason).
  Pass: every boundary with a pause of 3 s or more switches during the pause or within 1 s after it; the
  crossfaded pair switches within 15 s of the new song; boundaries within 20 s of the previous switch are
  exempt; no more than one switch inside a song over the whole run. Then a WiFi drop of a few seconds
  mid-song (the phone's WiFi off and on): no switch.

## Risks

- Heap: the estimate lands near the old failure point (see Constraints). Levers: see Heap levers. If all four
  are not enough, the owner decides between the remaining trades (a shorter hop queue, i.e. less network
  jitter tolerance; or Alexa off); the builder does not pick one.
- Frame rate on core 1 next to the tracker's back half. Lever: cheaper patterns or a lower burst cost; the
  measurement decides.
- Power: explosions add light on top of bright patterns (fireworks, fill/drain) at 64.

## Left to the builder

- How `add_bursts` and `render()` share the burst helper, and the exact `alexa.h` function names.
- The pre-script mechanics for the page header.
- The default `SINRIC_STACK` (measured).
- How the draw loop reads Alexa's state (one atomic is the constraint) and how `FORCE_PAIR` is wired.
- Splitting `layered_music.h` from the sketch as needed for the host test.
