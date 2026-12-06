# ESP32-hosted live portal (`music_portal`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A PlatformIO firmware in which the ESP32 serves the live portal page over plain http, takes one browser's microphone stream over a WebSocket, runs `music_3d`'s beat tracker on core 0 and its wave/calm show on the real tree on core 1, and streams the tracker's and the board's stats back to the page.

**Architecture:** Two host-compilable headers carry all the logic that can be tested on a PC: `stream_hops.h` (frames -> 441-sample hops on the stream-position grid, loss counted from positions, a min-delay board clock, stale drop) and `portal_core.h/.cpp` (session fence around `music::BeatTracker`, telemetry records/snapshot, the stats JSON). Board files wrap them: `net_audio.cpp` (hop queue + audio task), `portal_server.cpp` (esp_http_server: page, `/data`, `/ws`, sessions, the 100 ms sender), `music_portal.ino` (boot allocation order, WiFi, `music_3d`'s draw loop). The page `portal.html` is gzipped into a generated header at build time.

**Tech Stack:** C++17, ESP-IDF `esp_http_server` (WebSocket) on Arduino-ESP32 3.3 (pioarduino 55.03.31-2), FreeRTOS, FastLED 3.10.3; pytest + host `c++`; node (page logic tests); plain JS/AudioWorklet.

**Spec:** `docs/superpowers/specs/2026-12-05-music-portal-design.md` (read it with this plan).

## Global Constraints

- Board: classic ESP32 nodemcu-32s, no PSRAM; `platform = https://github.com/pioarduino/platform-espressif32/releases/download/55.03.31-2/platform-espressif32.zip`, `board_build.partitions = min_spiffs.csv`, `board_build.f_flash = 80000000L`, `board_build.flash_mode = dio`, `src_dir = .`, `monitor_speed = 115200`, `lib_deps = fastled/FastLED@3.10.3` only (no SinricPro, no ArduinoJson, no WebSockets).
- The tracker core in `Arduino/music_3d/` is shared, never copied. Its only change is `int DownbeatVote::meter() const`.
- Audio: 44100 Hz mono; hop 441 samples; wire samples int16 LE; float = int16 / 32768.0f; quantisation (page and host driver) `clamp(round_half_even(x * 32768), -32768, 32767)`.
- Frame: `uint32 LE first_sample` + 1..2048 int16 samples (6..4100 bytes, even payload); anything else closes the socket with `bad frame`.
- Loss counted from stream positions only; hop boundaries at multiples of 441 from position 0.
- Board clock: `t = origin + pos * 1000000 / 44100` (int64, floor); `origin = min(origin, arrival - frame_end_time)`; drift: lateness of a frame = `arrival - (origin + frame_end * 1000000 / 44100)`; a window opens at the first frame after the session start or the last correction and closes with the first frame whose arrival is >= 2 000 000 us after the window's first arrival; when it closes, if the window's minimum lateness (that closing frame included, computed before any correction) is > 0, `origin += min(min_lateness, 2000)`, applied before that frame's hops are mapped; then a new window opens with the next frame. Order per frame: min-anchor, drift window, map hops.
- Stale: a hop with `arrival - t_end > 1 000 000 us` is dropped (counted as loss). A stale run starts at the arrival of the first stale hop and is ended by any non-stale hop; when a stale hop arrives with `arrival - run_start >= 2 000 000 us`, `push` returns `kStale` (close `stale`). A burst arriving at one instant never closes.
- Page shedding: unsent audio above 250 ms (`bufferedAmount` bytes / 2 + queued samples > 11025) -> drop oldest, position jumps. Capture clock behind wall clock by > 250 ms -> position advances by the deficit.
- Board hop queue: 16 hops; the WS receive handler waits up to 50 ms for room, then drops the hop (`overruns`).
- Tasks: audio core 0 priority 3, stack 8192; httpd core 0 priority 2, stack 6144, `max_open_sockets` 3, `lru_purge_enable` true, `recv_wait_timeout` 1, `send_wait_timeout` 1; Arduino loop core 1.
- Sender: every 100 ms via `esp_timer` -> `httpd_queue_work`; one static send buffer, one pending send; a tick finding one pending is skipped and counted.
- Close reasons (code + text; payload = 2-byte code in network order + UTF-8 text, sent as an `HTTPD_WS_TYPE_CLOSE` frame via `httpd_ws_send_frame_async(handle, fd, ...)`, then, outside the socket's own handler, `shutdown(fd, SHUT_RDWR)` on the httpd task so httpd's select loop closes the session; no queued slot close (`httpd_sess_trigger_close`): it can close a new connection that took the slot; inside the handler: return `ESP_FAIL`): `taken over` (4001), `bad frame` (4002), `stale` (4003). (The spec's `server restart` is dropped: no path restarts the server under a live session; amended in the spec.)
- Silence: no hop for 500 ms -> `music::safe_status` published; the reused `ShowMix` then fades to the calm show (warm white) over ~1.5 s (`wave.h`).
- Boot allocation order: tracker, hop queue, telemetry queue, receive buffer, send buffer, audio task, then `WiFi.begin`. Failure: no server, warm white, serial line naming what failed + largest free block.
- Board acceptance: min free heap >= 20 KB over a 10-minute session.
- Copy: the insecure-origin help names `chrome://flags/#unsafely-treat-insecure-origin-as-secure` and `location.origin`; the takeover message is "another browser took over"; the lag label is "board backlog seen by the browser".
- Model licence: madmom-derived, CC BY-NC-SA 4.0 (non-commercial), stated in the `.ino` header comment.
- `Arduino/common/credentials.h` is gitignored; copy it into the worktree to build, never commit it.

## Review Focus

1. Phone locks or Chrome backgrounds the tab mid-session: the page must turn the capture pause into a position jump (no seamless old audio), the tree goes warm white after 500 ms and comes back live. Test: Task 4 `sender_advances_after_capture_stall`.
2. A second phone connects while the first streams: the first gets `taken over` and does not reconnect; queued hops of the old session are never processed after the reset. Tests: Task 2 `test_consume_new_generation_fences_old_hops`, Task 4 `reconnect_policy_takeover_waits_for_start`.
3. A 2-3 s WiFi stall followed by a burst: no stale audio reaches the tracker, the show comes back live. Test: Task 1 `test_stall_burst_drops_stale_and_closes`.
4. The page opened over plain http without the Chrome flag: it shows the fix instead of failing silently. Test: Task 4 `secure_context_help_names_flag_and_origin`.
5. A malformed or oversized frame (float32 by mistake, 8 KB): rejected by length before any copy. Test: Task 1 `test_frame_len_ok`.

---

### Task 1: Stream assembler (`stream_hops.h`) and the portal host driver

**Files:**
- Create: `Arduino/music_portal/stream_hops.h`
- Create: `tests/portal_host.cpp`
- Create: `tests/test_music_portal.py`

**Interfaces:**
- Consumes: `music::BeatTracker`, `music::TrackerConfig`, `music::BeatEvent` (`Arduino/music_3d/beat_tracker.h`).
- Produces (namespace `portal`, header-only, no Arduino/FreeRTOS/IDF includes):
  - `constexpr int kHop = 441, kRate = 44100, kMaxFrameSamples = 2048; constexpr size_t kFrameHeaderBytes = 4;`
  - `constexpr int64_t kStaleUs = 1000000, kStaleCloseUs = 2000000, kDriftWindowUs = 2000000, kDriftStepUs = 2000;`
  - `bool frame_len_ok(size_t bytes);`
  - `struct Hop { int16_t x[kHop]; uint32_t gen; uint32_t end_pos; uint32_t lost; int64_t t_end_us; int64_t arrival_us; };`
  - `enum class Push { kOk, kBackwards, kStale };`
  - `class StreamAssembler { public: void start(uint32_t gen); template <class Sink> Push push(uint32_t first_sample, const int16_t* s, int n, int64_t arrival_us, Sink&& sink); int64_t show_time(uint32_t pos) const; uint32_t stale_hops() const; int64_t max_lateness_us() const; };` — `sink(Hop&)` returns `bool` (true = queued). `lost` = this hop's start minus the end of the last hop the sink accepted (0 at a contiguous stream; the first hop of a session starting at 0 has 0).
  - Test helper (Python, in `tests/test_music_portal.py`): `portal_host` fixture (session scope) compiling `c++ -std=c++17 -O2 -Wall -Wextra -I Arduino/music_3d -I Arduino/music_portal tests/portal_host.cpp Arduino/music_3d/beat_tracker.cpp`; `music.run_host` runs it (same file format as `music_host`).

- [ ] **Step 1: Set up the worktree**

Run: `just setup` (creates `.env` in the worktree), then `cp ../../Arduino/common/credentials.h Arduino/common/` (gitignored).
Expected: `.env/bin/pytest -q tests/test_music_3d.py -m "not slow"` passes.

- [ ] **Step 2: Write the failing tests** in `tests/test_music_portal.py` (all `@needs_cxx`, defined as in `test_music_3d.py`), driving `portal_host` mode `frames`:

`portal_host frames in out [hops_per_frame_refuse=...]`: input records of 5 floats `(first, n, arrival_hi, arrival_lo, accept)` (times as `music._split_us`); samples are synthesised as `int16(pos & 0x7fff)`; `accept = 0` makes the sink refuse every hop completed in that frame. Output: per accepted hop a row of 9 floats `(1, end_pos, lost, t_hi, t_lo, arr_hi, arr_lo, x[0], x[440])`; after a frame whose `push` returned non-OK, a row `(2, code, 0, ...)` with code 1 = backwards, 2 = stale.

```python
def test_frame_len_ok(portal_host):   # mode `framelen`: in = byte counts, out = 1/0
    assert _framelen(portal_host, [0, 4, 5, 6, 7, 8, 4100, 4101, 4102, 8196]) == [0, 0, 0, 1, 0, 1, 1, 0, 0, 0]

def test_random_frames_give_hops_on_the_grid(portal_host):
    # 10 s in frames of 1..2048 samples, contiguous: hops end at 441 k, no loss, samples intact
    rows = _frames(portal_host, contiguous_frames(seed=1, seconds=10))
    assert list(rows.end_pos) == [441 * (k + 1) for k in range(len(rows))]
    assert not rows.lost.any() and (rows.x0 == (rows.end_pos - 441) & 0x7fff).all()

def test_batched_frame_hops_are_10ms_apart(portal_host):
    rows = _frames(portal_host, [(0, 882, T0, 1)])
    assert rows.t_end[1] - rows.t_end[0] == 10_000 and (rows.arrival == T0).all()

def test_delivery_stall_is_not_loss(portal_host):
    # 20 ms frames on time, then 500 ms of frames arriving together: no loss, show times keep 20 ms spacing
    rows = _frames(portal_host, stalled_frames(stall_ms=500))
    assert not rows.lost.any()
    assert (rows.t_end == ORIGIN + rows.end_pos * 1_000_000 // 44_100).all()  # grid times, ORIGIN from the first frame
    assert (rows.arrival - rows.t_end).max() >= 490_000

def test_jump_with_partial_hop_counts_from_positions(portal_host):
    # 600 samples (one hop + 159 pending), then a frame starting at 1000: next hop starts at 1323
    rows = _frames(portal_host, [(0, 600, T0, 1), (1000, 800, T0 + 30_000, 1)])
    assert list(rows.end_pos) == [441, 1764] and list(rows.lost) == [0, 1323 - 441]

def test_refused_hops_add_to_next_loss(portal_host):
    rows = _frames(portal_host, [(0, 441, T0, 1), (441, 882, T0 + 20_000, 0), (1323, 441, T0 + 30_000, 1)])
    assert list(rows.end_pos) == [441, 1764] and list(rows.lost) == [0, 882]

def test_backwards_frame_is_rejected(portal_host):
    out = _frames_raw(portal_host, [(0, 882, T0, 1), (441, 441, T0 + 10_000, 1)])
    assert out.codes == [1]

def test_origin_never_dates_after_arrival_and_drift_is_bounded(portal_host):
    # random delays 0..80 ms over 60 s, in two runs: (a) phone sample clock 200 ppm slow against the board
    # (lateness grows -> upward corrections, each <= 2000 us per window, lateness at the end < 100 ms);
    # (b) phone clock 200 ppm fast (arrivals earlier -> the min-anchor moves origin down, no upward step).
    # In both: lateness >= 0 for every hop (t_end <= arrival).
    ...

def test_stall_burst_drops_stale_and_closes(portal_host):  # three scripts
    # (a) 20 ms frames on time, then none for 1.5 s, then the 1.5 s of frames in one burst at one instant:
    #     hops with lateness > 1 s are not emitted, the first emitted hop carries their samples as loss,
    #     no code 2; later on-time frames give lost == 0 again.
    # (b) frames keep arriving every 20 ms but 1.2 s late (stale) for 2.1 s: code 2 exactly on the first
    #     stale hop whose arrival is >= 2 000 000 us after the run's first stale hop, not before.
    # (c) as (b) but one on-time frame at 1.5 s: the run restarts, no code 2 until 2 s after it.
    ...
```

The `...` bodies build frame scripts with small helpers in the test file (`contiguous_frames`, `stalled_frames`) and assert exactly the stated conditions.

- [ ] **Step 3: Write the failing beat-equivalence test** (mode `track`):

`portal_host track in out seed=<int> max=<int>`: in = float32 audio (whole hops); quantise to int16, feed through `StreamAssembler` in frames of random length 1..max (`std::mt19937(seed)`), arrival = real time of the frame end; each accepted hop -> `x / 32768.0f` -> `BeatTracker::push_hop(x, t_end, &ev)`; out rows `(frame, downbeat, period_s)` per event (same as `music_host track`).

```python
def test_frames_give_the_same_beats_as_hops(host, portal_host, fix):
    x = music.synth_clip(int(fix["seed"]))  # 12 s, 128 bpm 4/4; default config, no zero prefix (unlike _track)
    x = x[: len(x) // 441 * 441]
    q = np.clip(np.round(x * 32768), -32768, 32767).astype(np.float32) / 32768
    ref = music.run_host(host, "track", q, cols=3)
    for seed in (1, 2, 3):
        got = music.run_host(portal_host, "track", x, cols=3, seed=seed, max=2048)
        assert np.array_equal(got, ref)
```
(`host` is a session fixture calling `music.build_host`, as in `test_music_3d.py`; default `TrackerConfig` on both sides.)

- [ ] **Step 4: Run the tests to verify they fail**

Run: `.env/bin/pytest -q tests/test_music_portal.py`
Expected: FAIL (compile error: `stream_hops.h` missing).

- [ ] **Step 5: Implement `stream_hops.h`** per the Interfaces and Global Constraints. Mapping uses the frame end (`first + n`) for the origin update before cutting that frame's hops; `show_time(pos)` = `origin + (int64_t)pos * 1000000 / 44100`. After a forward jump: discard the partial hop, skip to `ceil(first / 441) * 441`. Positions are `uint32_t` (wrap after ~27 h; a session that long is out of scope, note it in a comment).

- [ ] **Step 6: Implement `tests/portal_host.cpp`** modes `framelen`, `frames`, `track` (copy `read_f32`, `write_f32`, `t64`, `put_t` from `tests/music_host.cpp`; unknown keys/modes exit 2).

- [ ] **Step 7: Run the tests to verify they pass**

Run: `.env/bin/pytest -q tests/test_music_portal.py`
Expected: all PASS.

- [ ] **Step 8: Commit**

```bash
git add Arduino/music_portal/stream_hops.h tests/portal_host.cpp tests/test_music_portal.py
git commit -m "feat(portal): stream assembler: frames to hops on the position grid, board clock, stale drop"
```

---

### Task 2: Session fence, telemetry and the stats JSON (`portal_core`)

**Files:**
- Create: `Arduino/music_portal/portal_core.h`, `Arduino/music_portal/portal_core.cpp`
- Modify: `Arduino/music_3d/beat_tracker.h` (add `int meter() const { return meter_; }` to `DownbeatVote`)
- Modify: `tests/portal_host.cpp` (modes `consume`, `json`), `tests/test_music_portal.py`, `tests/test_music_3d.py::test_core_has_no_board_includes` (also scan `Arduino/music_portal/stream_hops.h`, `portal_core.h`, `portal_core.cpp`)
- Modify: the `portal_host` fixture to also compile `Arduino/music_portal/portal_core.cpp`

**Interfaces:**
- Consumes: Task 1's `portal::Hop`, `music::BeatTracker`.
- Produces (namespace `portal`, host-compilable):
  - `struct Record { uint32_t gen; uint32_t end_pos; float act; bool beat, down; float period_s, strength; };`
  - `struct Snapshot { uint32_t gen, processed; float level_dbfs, gain_db, contrast, periodicity, strength; bool gate, calm, stopped, ended; int meter; uint32_t discontinuities, full_resets; };`
  - `struct Consumed { bool processed; bool new_session; bool emitted; music::BeatEvent ev; Record rec; uint32_t push_us; };`
  - `class HopConsumer { public: HopConsumer(music::BeatTracker* trk, const music::TrackerConfig& cfg, int64_t (*now_us)()); Consumed consume(const Hop& h, uint32_t live_gen); Snapshot snapshot() const; };` — `h.gen != live_gen`: `processed = false`, tracker untouched. `h.gen` new to the consumer: the tracker is rebuilt in its reserved storage (`trk->~BeatTracker(); new (trk) BeatTracker(cfg);`, no allocation) so a new phone starts with fresh level/AGC/DC state, `new_session = true`, `sessions_reset++`, no gap applied for this hop. Else `h.lost > 0` -> `discontinuity(h.lost, previous t_end)`. Then int16 -> float, `push_hop`; `Consumed::push_us` = `now_us()` after minus before `push_hop` only (production's hop-time definition). Snapshot counters `discontinuities`, `full_resets` are cumulative across sessions (the consumer adds the tracker's counts before each rebuild).
  - `struct BoardStats { float hop_mean_ms, hop_max_ms; uint32_t heap_free, heap_min, heap_largest, stack_free; float fps, draw_p99_ms, draw_max_ms, age_p95_ms; uint32_t overruns, queue_peak, stale_hops, sends_skipped, ring_overflow; int rssi; float lateness_max_ms; uint32_t uptime_s; };`
  - `size_t stats_json(char* buf, size_t cap, const Snapshot& s, const Record* r, int n, const BoardStats& b);` — returns the length written (NUL-terminated), 0 if it does not fit (buf then holds `""`). Keys: `gen, processed, level, gain, gate, calm, stopped, ended, contrast, periodicity, strength, meter, discontinuities, full_resets, th, acts, events, board`; `th` = `[0.30, 0.35, 8, 2]` (the literals in `beat_tracker.cpp` `BeatConfidence::update`); `acts` = `[[end_pos, act], ...]` (act 3 decimals); `events` = `[{"pos": end_pos, "down": bool, "period": s(4 dec), "s": strength(2 dec)}]`; `board` = BoardStats fields under the same names.

- [ ] **Step 1: Write the failing tests**

```python
def test_consume_matches_track(host, portal_host, fix):
    # mode `consume` with one generation == Task 1 `track` output (same seed): the fence adds nothing
def test_consume_new_generation_fences_old_hops(portal_host, fix):
    # script: gen 1 hops (the first 8 s of the synth clip), then live_gen -> 2 while 5 gen-1 hops are still queued,
    # then gen-2 hops from position 0. Out per hop: (processed, new_session, emitted, discontinuities, full_resets)
    # assert: the 5 stale gen-1 hops have processed == 0; the first gen-2 hop has new_session == 1 and
    # gen-2 beats (frame, downbeat, period) equal a freshly constructed tracker's beats on the gen-2 audio exactly
def test_consume_loss_gives_short_discontinuity(portal_host, fix):
    # a hop with lost = 882 inside a session: discontinuities +1, full_resets unchanged
def test_stats_json_roundtrip(portal_host):
    # mode `json`: fixed Snapshot/Records/BoardStats -> json.loads -> exact keys and values listed above
def test_stats_json_too_small_buffer(portal_host):
    # cap = 64 -> returns 0 and the string is empty
def test_meter_accessor(portal_host, fix):
    # snapshot().meter after the 4/4 synth clip == 4
```
(Driver input formats: `consume` = records `(kind, ...)`: kind 1 = set live_gen, kind 2 = next hop of the given gen/lost from the audio cursor; `json` takes no input and prints the fixed example; document the formats at the top of `portal_host.cpp` as `music_host.cpp` does.)

- [ ] **Step 2: Run to verify they fail** — `.env/bin/pytest -q tests/test_music_portal.py -k "consume or json or meter"`; Expected: FAIL (missing `portal_core.h`).

- [ ] **Step 3: Implement** `DownbeatVote::meter()`, `portal_core.h/.cpp` and the two driver modes. `stats_json` uses `snprintf` into `buf` with a running length check (no heap).

- [ ] **Step 4: Run** `.env/bin/pytest -q tests/test_music_portal.py tests/test_music_3d.py -m "not slow"`; Expected: PASS.

- [ ] **Step 5: Commit** — `git commit -m "feat(portal): session fence, telemetry records and stats JSON; DownbeatVote::meter()"`

---

### Task 3: The firmware (`music_portal`) with a placeholder page

**Files:**
- Create: `Arduino/music_portal/platformio.ini`, `music_portal.ino`, `net_audio.h`, `net_audio.cpp`, `portal_server.h`, `portal_server.cpp`, `gen_page.py`, `portal.html` (placeholder: one line "portal page coming", replaced in Task 4), `core.cpp` (one line: `#include "../music_3d/beat_tracker.cpp"`)
- Modify: `.gitignore` (add `Arduino/music_portal/portal_page.h`)
- Create: `tests/portal_smoke.py` (board protocol smoke test, stdlib only, run by hand against a flashed board; not collected by pytest)
- Test: `tests/test_music_portal.py::test_gen_page_roundtrip`

**Interfaces:**
- Consumes: Task 1 `StreamAssembler`, `Hop`, `frame_len_ok`, `Push`; Task 2 `HopConsumer`, `Record`, `Snapshot`, `BoardStats`, `stats_json`; `music::WaveShow`, `music::ShowMix`, `music::ShowStatus`, `music::safe_status` (`wave.h`); `cartesian`, `NUM_LEDS` (`../patterns_3d/coordinates.h`).
- Produces:
  - `net_audio.h`: `struct PortalEvent { music::BeatEvent ev; int64_t arrival_us; };` `bool net_audio_reserve();` (tracker, hop queue 16 x `Hop`, telemetry queue 64 x `Record`, snapshot mailbox) `bool net_audio_begin(QueueHandle_t events /* PortalEvent, depth 16 */, QueueHandle_t status /* ShowStatus, 1 */);` `bool net_audio_push_hop(portal::Hop& h);` (waits up to 50 ms; false = dropped, counted) `void net_audio_set_live_gen(uint32_t gen);` `uint32_t net_audio_live_gen();` `int net_audio_drain(portal::Record* out, int max);` `portal::Snapshot net_audio_snapshot();` `void net_audio_board_stats(portal::BoardStats* b);` (fills the audio-side fields; resets the per-interval ones, so it has one caller: the draw loop's once-per-second tick, which prints the serial line and stores the result with `portal_set_draw_stats`; the sender only reads that stored copy, so the page's interval stats change once per second)
  - `portal_server.h`: `bool portal_reserve();` (receive buffer 4100 B, send buffer 3072 B) `bool portal_begin();` (starts httpd; returns false on failure, caller retries every 5 s) `void portal_set_draw_stats(float fps, float p99_ms, float max_ms, float age_p95_ms);`
  - `gen_page.py`: PlatformIO pre-script (`extra_scripts = pre:gen_page.py`) and a CLI `python gen_page.py <html> <header>`; writes `static const uint8_t kPortalPageGz[] = {...}; static const size_t kPortalPageGzLen = N;` with gzip `mtime=0` (deterministic).

Behaviour (the spec's sections "Tasks, cores and priorities", "Sessions", "Failure handling"):
- `GET /` -> `kPortalPageGz` with `Content-Encoding: gzip`, `Cache-Control: no-store`; `GET /data` -> `{"bulbs": [[x,y,z],...], "xmas_hues": [0.0, 0.33, 0.12, 0.58]}` from `cartesian`.
- `/ws` handshake (`req->method == HTTP_GET`): new generation = previous + 1, `net_audio_set_live_gen`, `StreamAssembler::start(gen)`, previous socket (if any) gets close 4001 `taken over` then `shutdown(fd, SHUT_RDWR)` (see Global Constraints, Close reasons). Data frame: read the header with `max_len = 0` (a failed read closes the session); type must be `HTTPD_WS_TYPE_BINARY` with `final == true` (text, continuation or fragmented -> 4002), PING/PONG/CLOSE left to the server's default handling (`handle_ws_control_frames` false); `frame_len_ok(len)` else close 4002, all before reading the payload; a failed payload read closes the session; `Push::kBackwards` -> 4002; `Push::kStale` -> 4003. The sink is `net_audio_push_hop`. Frames from a socket that is not the live one are ignored.
- Sender: `esp_timer` 100 ms -> `httpd_queue_work`; the work item checks the live fd and generation, clears the pending flag on every exit path (and the timer callback clears it itself when `httpd_queue_work` fails, counting a skipped send), drains records, fills `BoardStats` (audio side + draw side + `ESP.getFreeHeap()`, `ESP.getMinFreeHeap()`, `heap_caps_get_largest_free_block(MALLOC_CAP_8BIT)`, `WiFi.RSSI()`, assembler lateness/stale), `stats_json` into the send buffer, `httpd_ws_send_frame_async`; a failed send triggers close.
- Audio task: blocks on the hop queue (100 ms timeout); `HopConsumer::consume(h, live_gen)`; on `new_session`: `xQueueReset(events)`, clear the telemetry queue, publish safe status; on processed: publish `ShowStatus` (as `audio_task.cpp` builds it), `Record` to the telemetry queue (full: count `ring_overflow`, drop), event -> `PortalEvent` (drop-oldest as `audio_task.cpp::send_event`); hop time = `Consumed::push_us` (the `push_hop` call only, as `audio_task.cpp`). No hop for 500 ms -> safe status once.
- Serial (spec "Failure handling"): boot report (free heap, largest block, partition label and size, each boot allocation ok/failed with its size), `music_portal: open http://<ip>/ ...` on every new IP, `session <gen> start` and `session <gen> end: <reason>` (taken over / bad frame / stale / closed by browser / send failed), the once-per-second stats line.
- `HopConsumer` is constructed with `esp_timer_get_time` as `now_us`.
- `tests/portal_smoke.py URL`: a minimal stdlib WebSocket client (handshake, masked frames, close parsing). Checks, each printing `ok <name>` or `FAIL <name>: <why>`, exit 1 on any FAIL: `page` (GET / is gzip html), `data` (GET /data has NUM_LEDS bulbs), `stream` (10 s of a 128 bpm click track in 20 ms binary frames: stats arrive at 8-12 Hz, `gen` constant, `processed` advances, beats appear), `text_frame` (a valid-length text frame -> close 4002), `fragment` (a non-final binary frame -> 4002), `oversize` (8196-byte frame -> 4002), `backwards` (-> 4002), `takeover` (a second client connects -> the first receives close 4001 `taken over`; the second streams), `reconnect` (close and reconnect 5 times: each new session streams; the board's `sends_skipped` does not keep rising).
- `music_portal.ino`: header comment (purpose, Chrome flag, licence); `setup()` in the Global Constraints order, then `FastLED.addLeds<WS2811, LED_PIN, RGB>(...).setCorrection(TypicalLEDStrip)`, `FastLED.setBrightness(LED_BRIGHTNESS)`, `Serial.begin(115200)` with `setTxBufferSize(1024)` first, `WiFi.setSleep(false)`, `WiFi.setAutoReconnect(true)`, `WiFi.begin(WIFI_SSID, WIFI_PASS)` (no wait); when WiFi gets an IP, print `music_portal: open http://<ip>/ (Chrome flag: chrome://flags/#unsafely-treat-insecure-origin-as-secure)` and start the server (retry 5 s). `loop()` = `music_3d.ino`'s loop with `PortalEvent` (age measured from `arrival_us`), the once-per-second serial line always on, and `portal_set_draw_stats` each second. `LED_PIN` (13), `LED_BRIGHTNESS` (255), `SILENCE_DBFS` (-60) overridable as in `music_3d`.

- [ ] **Step 1: Write the failing test**

```python
def test_gen_page_roundtrip(tmp_path):
    html = ROOT / "Arduino" / "music_portal" / "portal.html"
    out = tmp_path / "portal_page.h"
    subprocess.run([sys.executable, str(ROOT / "Arduino/music_portal/gen_page.py"), str(html), str(out)], check=True)
    data = bytes(int(b, 16) for b in re.findall(r"0x([0-9a-f]{2})", out.read_text()))
    assert gzip.decompress(data) == html.read_bytes()
    assert f"kPortalPageGzLen = {len(data)};" in out.read_text()
    # deterministic: a second run is byte-identical
```

- [ ] **Step 2: Run** `.env/bin/pytest -q tests/test_music_portal.py::test_gen_page_roundtrip`; Expected: FAIL.

- [ ] **Step 3: Implement `gen_page.py`** (pre-script mode: `Import("env")` guarded by `try`; writes next to itself), run the test to PASS.

- [ ] **Step 4: Implement the firmware files** as specified above.

- [ ] **Step 5: Build**

Run: `pio run -d Arduino/music_portal`
Expected: `SUCCESS`; note `RAM:` and `Flash:` lines (record them in this plan's Review record). The `.dram0.bss` must still link (the tracker is heap-allocated).

- [ ] **Step 6: Write `tests/portal_smoke.py`**; Run: `.env/bin/python tests/portal_smoke.py --self-test` (encodes/decodes its own frames against RFC 6455 examples); Expected: `ok`. The board run belongs to Task 6.

- [ ] **Step 7: Commit** — `git commit -m "feat(portal): music_portal firmware: http page, WebSocket audio, sessions, stats sender"`

---

### Task 4: The page (`portal.html`) and its logic tests

**Files:**
- Modify: `Arduino/music_portal/portal.html` (full page, derived from `spikes/music_beat/live.html`)
- Create: `tests/test_portal_page.py`

**Interfaces:**
- Consumes: the wire protocol (Global Constraints) and Task 2's JSON keys; `GET /data`.
- Produces: a `<script id="stream-logic">` block with pure functions, no DOM access, also run by node in tests:
  - `class Sender { constructor(rate = 44100, maxFrame = 2048, shedSamples = 11025); push(f32, ctxSec, wallMs); next(bufferedBytes) -> {first: number, data: Int16Array} | null; get shed(); get position(); }` — quantises as in Global Constraints; `next` emits at most `maxFrame` samples; before emitting, if `bufferedBytes / 2 + queued > shedSamples` it drops the oldest queued samples down to `shedSamples - bufferedBytes / 2` (min 0) and advances the position; `push` gets one output timestamp (`ctxSec` = `getOutputTimestamp().contextTime`, `wallMs` = its `performanceTime`, `null` = none: no check; amended in the final review: message-time `performance.now()` turned main-thread jank into fake jumps) and compares `ctxSec` with `wallMs / 1000` since its reference (re-based whenever the deficit is negative) and, when the context is more than 250 ms behind, first drops every queued (unsent) sample, counting them in `shed`, then advances the position past the dropped samples plus the deficit (in samples), queues the new audio at that position, and re-bases its wall-clock reference so the same deficit is not applied twice (one frame never spans a gap: the queue always holds contiguous audio).
  - `function encodeFrame(first, int16) -> ArrayBuffer` (LE header + samples).
  - `function secureContextHelp(isSecure, hasMedia, hasWorklet, origin) -> string | null`.
  - `function rateOk(rate) -> boolean` (`rate === 44100`).
  - `function reconnectPolicy(closeCode, attempt) -> {retry: boolean, delayMs: number}` — 4001 -> no retry; 4002/4003/other -> retry after `min(1000 * 2 ** attempt, 30000)`.
  - `class Reconnect { attempt; live(); closed(code) -> reconnectPolicy(...) }` (final review): `closed` counts the attempt, `live()` (the session's first stats message, not `onopen`) resets it.

Page behaviour: Start opens the WebSocket (new session) and the mic; Stop closes both. Checks `secureContextHelp` and `rateOk` before opening the mic; shows the help text in the stats line and a panel. Every 20 ms (`setInterval`) sends `next(ws.bufferedAmount)`. On messages: `events` pos -> stream seconds -> `addEvent(t0 + pos / 44100, ...)`; `acts` -> trace; stats line as `live.html` plus a "board" panel: hop mean/max ms, heap free/min/largest, stack free, discontinuities/full resets, fps, draw p99/max, event age p95, overruns, queue peak, stale hops, sends skipped, ring overflow, RSSI, lateness max, uptime, shed (page), "board backlog seen by the browser" = `(sender.position - processed) / 44.1` ms. Connection state line: connecting / live / reconnecting in N s / "another browser took over" (press Start). The simulated tree keeps `live.html`'s drawing, captioned "simulated tree (illustrative; the real tree picks its own bursts)".

- [ ] **Step 1: Write the failing tests** (`tests/test_portal_page.py`; skip without `node`): extract the `stream-logic` script from `portal.html`, append a test script, run `node -e`; assertions in JS, one pytest per case:

```
frames_never_exceed_2048_and_positions_are_contiguous   (push 1 s in 128-sample quanta; concatenated frames == input, quantised)
quantisation_matches_round_half_even_and_clamps        (values 1.0, -1.0, 0.5/32768, 1.5/32768, 2.0)
sender_sheds_oldest_above_250ms                         (bufferedBytes = 30000 -> next frame's first jumps; shed > 0)
sender_advances_after_capture_stall                     (after 1 s of normal pushes with 500 samples still queued: wall +1000 ms, ctxFrame +0 -> the 500 are shed, the next frame's first == last sent end + 500 + 44100 (+-1), its samples are the new audio; a further on-time push does not advance again)
encode_frame_layout                                      (first = 0x01020304 -> bytes 04 03 02 01, then samples LE)
secure_context_help_names_flag_and_origin                (insecure -> string contains the flag URL and origin; secure+media+worklet -> null)
rate_ok_only_44100
reconnect_policy_takeover_waits_for_start               (4001 -> retry false; 1006 attempt 3 -> 8000 ms; attempt 10 -> 30000)
```

- [ ] **Step 2: Run** `.env/bin/pytest -q tests/test_portal_page.py`; Expected: FAIL.

- [ ] **Step 3: Implement the page** (logic block first, then the UI derived from `live.html`).

- [ ] **Step 4: Run** `.env/bin/pytest -q tests/test_portal_page.py tests/test_music_portal.py`; Expected: PASS. Then `pio run -d Arduino/music_portal`; Expected: SUCCESS; check the generated header's `kPortalPageGzLen` < 20480.

- [ ] **Step 5: Commit** — `git commit -m "feat(portal): portal page: WebSocket streaming, shedding, board panel, insecure-origin help"`

---

### Task 5: Recipes and docs

**Files:**
- Modify: `justfile` (recipe `lights-portal *args`, like `lights-music`; `just pio` usage: list `music_portal` under the credentials note, flags `-DLED_PIN`, `-DLED_BRIGHTNESS`, `-DSILENCE_DBFS` apply)
- Modify: `README.md` (section "Live portal on the ESP32" after "Music show": what it is, `just lights-portal <port>`, the DHCP reservation, the Chrome flag steps with the exact flag URL, what the board panel numbers mean, that it does not test the I2S microphone path)
- Modify: `CLAUDE.md` (Layout: a `music_portal/` entry, 4-6 lines: files, shared core, wire protocol one-liner, tests)
- Modify: `docs/superpowers/plans/2026-12-05-music-3d.md` Task 10: one line pointing to the portal-mode checklist below

- [ ] **Step 1:** Edit the files. Run `just --list | grep lights-portal` (Expected: the recipe with its comment) and `just pio` (Expected: `music_portal` listed).
- [ ] **Step 2:** Full suites on the final head: `.env/bin/pytest -q` (Expected: all pass; record the count) and `pio run -d Arduino/music_portal && pio run -d Arduino/music_3d` (both SUCCESS: the shared-core change must not break `music_3d`).
- [ ] **Step 3: Commit** — `git commit -m "docs(portal): just lights-portal, README and CLAUDE.md"`

---

### Task 6 (owner, on the board): portal-mode checklist

Not automatable; record results in a "Board results" note at the end of this plan.

1. DHCP reservation for the ESP32; `just lights-portal <port>`; `pio device monitor -d Arduino/music_portal | tee portal_log.txt`; note the boot report (heap, largest block, partition, allocations) and the URL line.
   Protocol smoke test from the PC first: `.env/bin/python tests/portal_smoke.py http://<ip>/` (Task 3) must print `ok` for every check.
2. On the phone: `chrome://flags/#unsafely-treat-insecure-origin-as-secure`, add `http://<ip>`, relaunch; open the URL; Start (mic and AudioWorklet open: the flag works).
3. Heap right after the phone connects; then 10 minutes of music: min free heap >= 20 KB; hop mean/max; draw p99/max; event age p95; overruns (expect 0); shed; backlog.
4. Talk -> calm within ~9 s; silence -> warm white after 3 s; Stop -> the serial line shows the session end and the tree has faded to warm white within ~2 s (0.5 s to the safe status, ~1.5 s fade).
5. Second phone or tab: the first shows "another browser took over" and stays stopped.
6. Lock the phone 5 s and unlock: the board shows a gap, no stale playback, live again.
7. Router restart: the page reconnects with backoff; stats resume.
8. WiFi stall: walk the phone out of range for 2-3 s and back: no stale playback, `stale hops` may rise, the show is live again within ~1 s; serial shows session start/end lines with reasons.
9. A WiFi stall longer than 1 s in the middle of a frame ends the session (receive timeout 1 s; serial: `receive failed`): expect a new session (page reconnects, new generation), not the old one live again.
10. lwIP's TCP window is 5760 B (~65 ms of audio): sustained streaming needs a round trip under ~60 ms; note the RTT (ping the board from the PC) if `shed` or the backlog keep rising.
11. Read the hop times knowing core 0 also carries the network load (lwIP tcpip and WiFi tasks pre-empt the tracker): portal-mode hop mean/max are an upper bound against the music show's.
12. A plain `GET /ws` from the PC (`curl -i http://<ip>/ws`) while a phone streams: 400, the phone keeps streaming (also the smoke test's `plain_get_ws`).

## Review record

Executed 2026-12-05 (subagent-driven): Tasks 1-5, each with a task review; whole-branch review (code review + Codex)
and one fix wave (13 findings, all addressed, re-reviewed). Final head: full suite 328 passed, 0 skipped;
`pio run` music_portal (RAM 80316 B static, flash 58.6 %) and music_3d SUCCESS. Nothing has run on a board.

Rulings made during execution (each: decision - reason - cost if wrong):
- T1 stall test scripts stay shorter than one 2 s drift window before the stall ends (or assert against show_time() of the live origin) — the grid assertion is about spacing/no loss, not drift — cost if wrong: a flaky/over-specified test.
- T2 meter test kept as specified (weak: default is 4); the JSON roundtrip test pins the field — cost: a broken accessor returning 4 constantly would pass.
- drift window reopens after every close (not only after a correction) — matches the constraint's "then a new window opens with the next frame"; the first-window reading would never correct — cost: none known.
- fast-phone drift test asserts bounded steps (<= 2000 us) and a lower final origin, not "no upward step" — jitter can produce bounded upward steps legitimately — cost: a weaker assertion.
- portal_set_draw_stats takes const BoardStats& (audio-side + draw stats from the 1 s tick) instead of 4 floats — the brief's own stats-owner rule needs the whole struct stored — cost: none (one caller).
- bad-frame/stale closes send the close frame then return ESP_FAIL from the handler (httpd deletes the session at once) instead of httpd_sess_trigger_close — a queued trigger from inside the handler can act on a freed/reused slot — cost: relies on IDF ESP_FAIL semantics; board smoke test checks it.
- event/act positions map to context time with per-run anchors (re-anchored at each shed/stall jump) instead of plain t0 + pos/44100 — plain mapping misplaces events after a position jump — cost: an extra Sender getter.
- stats line omits proc_ms/peak/conf_beats/low_beats (not in the board JSON contract) — cost: fewer PC-portal fields.
- closes no longer queue httpd_sess_trigger_close; send the close frame then shutdown(fd, SHUT_RDWR) synchronously on the httpd task — a queued slot close can delete a replacement session — cost: relies on httpd's select loop noticing the shutdown (board smoke test checks takeover).
- Final: parked — lost 4001 on takeover (no TCP_NODELAY; shutdown with unread data -> RST) can still produce a reconnect fight because rc.live() resets backoff on each fighting session's first stats — Ruling: real, board-confirmable via smoke `takeover`; mitigation if seen: TCP_NODELAY on the WS socket or SHUT_WR first — cost if wrong: two phones alternate ~1 s on the board test.

Parked for the board session: a lost 4001 on takeover (no TCP_NODELAY; shutdown with unread data sends RST) can still
make two phones take each other over about every second, because each fighting session's first stats message resets
the page's backoff. The smoke `takeover` check shows it; mitigation: TCP_NODELAY on the WS socket, or SHUT_WR first.

Deferred minors (triaged "can stay" by the final review):
- Task 1: drift test (a) weak (200 ppm over 60 s < jitter; step size not pinned; no on-time-phone no-step check)
- Task 1: min-anchor downward steps can make t_end non-monotonic (benign; comment at stream_hops.h:75)
- Task 1: portal_host track returns 1 on non-OK push without a stderr message
- Task 2: duplicated quantisation helper / dead aliases in test_music_portal.py; fin(), exact-fit cap and push_us untested; %.4f half-even reliance in json test; now_us not null-checked
- Task 2: full_resets carry-over across rebuild untested (only discontinuities checked)
- Task 3: no events-queue flush when a discontinuity causes a tracker full reset (music_3d parity)
- Task 3: smoke test never closes (takeover/stale) while the client is still streaming (RST could lose 4001/4003)
- Task 3: records dropped silently when stats_json fallback overflows
- Task 3: queued trigger_close (takeover, send-failed) can hit a reused slot (mandated, small window)
- Task 3: sender builds its own placeholder snapshot for an older generation (belongs in portal_core / document in JSON contract)
- Task 3: contradictory "include once" comment on coordinates.h in two files
- Task 3: /data chunk writer has no committed regression test (scratch harness only)
- Task 4: attempt reset in onopen -> no backoff when the board accepts then closes repeatedly (4002/4003 loop)
- Task 4: requestAnimationFrame(loop) last in loop -> one exception stops drawing forever
- Task 4: tOf/anchor mapping untested; main script parse not tested
- Task 4: worklet blob URL never revoked; ac set before await getUserMedia (click race -> confusing error)
- Task 4: frames sent from a 20 ms setInterval -> background-tab timer throttling could shed most audio on a locked/backgrounded phone (board checklist item)
- Task 5: README says "press Start" (button is "Start microphone"); "Sinric keys unused" should say present but unused; CLAUDE.md entry 10 lines vs 4-6
- Final: stall tests check the contract, not the onChunk getOutputTimestamp wiring; plan text stale at Task 4 test line and Task 3 smoke list; 100 ppm context-clock drift could cause a false stall jump ~every 40 min.

Board-only checks: board-checklist items (⚠️): handshake/control-frame dispatch; httpd_socket_recv in discard(); audio stack with 1.7 KB float x[441] on 8 KB stack; httpd stack 6144; close codes under streaming; min heap >= 20 KB
