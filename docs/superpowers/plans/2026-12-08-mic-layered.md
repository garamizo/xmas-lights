# music_layered with the tree microphone: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `music_layered` takes its audio from the tree's INMP441 microphone through the existing two-core
tracker, serves a monitor page instead of the phone-streaming page, and reports the microphone in its
telemetry, serial stats and boot log.

**Architecture:** `music_3d`'s capture loop becomes a host-tested state machine (`mic_capture_core.h`) over a
small driver interface, with the IDF driver in `mic_capture.cpp`; both firmwares use it. In `music_layered`,
`mic_audio.cpp` replaces `net_audio.cpp`: its core-0 front task steps the capture, converts hops to
`portal::Hop` (`mic_hops.h`) and runs `portal::FrontConsumer`; the core-1 back task is `net_audio`'s. A new
`monitor_server.cpp` and `monitor.html` replace `portal_server.cpp` and `portal.html` in this firmware.

**Tech Stack:** C++17 (ESP32 Arduino 3.3 / ESP-IDF 5 through PlatformIO; host builds with `c++`), FreeRTOS,
esp_http_server, plain JS page tested with node, pytest.

**Spec:** `docs/superpowers/specs/2026-12-08-mic-layered-design.md` (approved 2026-12-08).

## Global Constraints

- All work in the worktree `/home/garamizo/xmas-lights/.worktrees/mic-layered` (branch `feat/mic-layered`);
  the main checkout is never touched.
- Never edit `Arduino/music_portal/*` (spec non-goal); `music_layered` compiles its sources through one-line
  wrappers.
- `music_3d`'s behavior must not change (anti-goal): its capture moves, its loop's observable behavior stays.
- Never commit `Arduino/common/credentials.h` (gitignored). Before the first firmware build:
  `cp /home/garamizo/xmas-lights/Arduino/common/credentials.h Arduino/common/` (from the worktree root).
- Before the first host test run: `pio pkg install -d Arduino/patterns_layered` (else ~150 tests skip).
- Tests: `PYTHONPATH=src /home/garamizo/xmas-lights/.env/bin/pytest -q <files>` from the worktree root; the
  full suite (~8 min) once at the end.
- Firmware builds: `pio run -d Arduino/<sketch>`; flag variants with
  `PLATFORMIO_BUILD_FLAGS="-D..." pio run -d Arduino/music_layered`.
- Mic pins come from `Arduino/common/mic_pins.h` (SCK 14, WS 27, SD 4); never redefine them.
- Telemetry lines stay under `tele::kMaxLine` (400 B).
- Every commit ends with:
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01DAa91zFwuB35A2WzJb4epr
  ```

## Review Focus

1. **I2S interrupt core.** Every `i2s_new_channel`/`init`/`enable` must run on the task that reads (core 0);
   `mic_audio_begin` waits for the first init instead of initialising from `setup()` (spec "Core affinity").
2. **`music_3d` equivalence.** The state machine must reproduce `audio_task.cpp`'s loop: discard on error,
   gap after a re-created channel, re-creation no sooner than 5 s after the last init attempt, the safe status
   on init failure and after 500 ms, the overload yields. Task 1's tests pin these; Task 2 must not drift.
3. **Two viewers and the LRU purge.** A viewer that sends nothing is purged first; the page's 5 s keepalive
   and `max_open_sockets = 4` are what keep both connected while a third request loads `/` (Task 6).
4. **The boot stage.** `streaming` is the last stage and stages only move forward: marking it early hides
   `wifi_connected`/`server_up`/`full_brightness` (Task 4 tests the rule; Task 7 wires it).
5. **`end_pos` wrap and the heap.** `end_pos` is uint32 (wraps after ~54 h; Task 3 tests it); free heap with
   two viewers must stay >= 53 KB (board check; the stats splice and socket count are the new costs).

---

### Task 1: Capture state machine (`mic_capture_core.h`) with a scripted driver

**Files:**
- Create: `Arduino/music_3d/mic_capture_core.h`
- Create: `tests/mic_capture_host.cpp`, `tests/test_mic_capture.py`

**Interfaces:**
- Consumes: `music::SampleClock`, `music::HopAssembler`, `music::kHop` (`sample_clock.h`, `audio_rate.h`).
- Produces (namespace `music`, header-only, no Arduino/IDF/FreeRTOS includes):
  ```cpp
  struct MicInit { bool ok; const char* step; int err; };   // step: the failing IDF call's name; err: esp_err_t
  enum class MicRead : uint8_t { kOk, kTimeout, kError };
  class MicDriver {  // the board's IDF driver, or a test script
   public:
    virtual MicInit start() = 0;   // create + configure + enable; resets the clock before enabling
    virtual void stop() = 0;
    virtual MicRead read(int32_t* dst, int samples, int* got, int* err) = 0;  // blocks <= 50 ms
    virtual int64_t now_us() = 0;
    virtual void sleep_ms(int ms) = 0;  // vTaskDelay(pdMS_TO_TICKS(ms)) on the board
    virtual void sleep_tick() = 0;      // vTaskDelay(1)
    virtual ~MicDriver() = default;
  };
  enum class MicStep : uint8_t { kHop, kIdle, kInitOk, kInitFailed, kUnavailable, kRestart };
  struct MicHop { const int32_t* raw; int64_t t_end_us; bool gap; uint32_t counted_lost; };
  struct MicCounters { uint32_t init_failures, restarts, read_errors, yields; };
  class MicCapture {
   public:
    MicCapture(MicDriver& d, const SampleClock& clock, int fake_failures = 0);
    MicStep step(MicHop* out);              // one pass of the loop; *out valid only for kHop
    bool capturing(int64_t now_us) const;   // a hop within the last 500 ms
    MicCounters counters() const;
    MicInit last_init() const;              // the most recent attempt
    bool had_hop() const;
  };
  constexpr int64_t kMicUnavailableUs = 500000, kMicRecreateUs = 2000000, kMicRetryUs = 5000000;
  constexpr int kMicNoWaitHops = 4;
  constexpr int64_t kMicWaitedUs = 500;
  ```

`step()` is `audio_task.cpp`'s loop (lines 187-278 at 5ea26f9) minus the tracker: with no channel, before the
retry time it sleeps 50 ms and returns `kIdle`; at the retry time it calls `start()` (or fails without calling
it while `fake_failures` remain, step `"fake"`), returning `kInitOk`/`kInitFailed`; a successful init calls `HopAssembler::reset()` (the driver reset the
clock; today's `start_channel` resets both together), keeping the pending gap and counted loss in the state
machine, not the assembler; after
500 ms without a hop it returns `kUnavailable` once (until the next hop); after 2 s it stops the channel,
discards the partial hop into the gap count and returns `kRestart` (the re-init waits for the retry time:
attempts stay >= 5 s apart). A read accumulates into the hop; a counted drop or an error/timeout marks a gap
(discarding the partial hop); an immediate error (not a timeout) sleeps one tick; a counted drop sleeps one
tick and counts a yield; after `kMicNoWaitHops` hops in a row whose reads never blocked for `kMicWaitedUs` it
sleeps one tick and counts a yield. A full hop returns `kHop` with the capture end time from the assembler,
`gap` (set by any gap since the previous hop, or a restart after a hop) and `counted_lost` (samples counted),
both cleared after the hop.

- [ ] **Step 1: Write the driver and the failing tests**

`tests/mic_capture_host.cpp`: reads a script on stdin, one entry per line: `dma <samples> <t_us>` (feeds
`clock.on_dma`), `drop <samples>` (`clock.on_drop`), `read <n> <ok|timeout|error> <elapsed_us>` (the next
`read()` returns n samples of value `seq` and advances the fake clock), `init <ok|fail>` (the next `start()`
result), `advance <us>`, `step` (calls `step()`), `steps <k>`. Every `step` prints one line:
`<step name> t_end=<us> gap=<0/1> lost=<n> init_fail=<n> restarts=<n> yields=<n>`; `sleep_ms`/`sleep_tick`
advance the fake clock and print `sleep <ms|tick>`.

`tests/test_mic_capture.py` (module fixture compiles with `c++ -std=c++17 -Wall -Werror -I Arduino/music_3d`):
```python
def test_hop_from_partial_reads(cap):        # read 100 + read 120 -> one kHop, t_end = the clock's time, gap 0
def test_timeout_discards_partial_and_marks_gap(cap):   # read 100, read 0 timeout, then a full hop: gap=1, lost=100
def test_immediate_error_sleeps_a_tick(cap):  # read error -> 'sleep tick' before the next step, read_errors counted
def test_counted_drop_is_a_gap_and_a_yield(cap):  # drop 220 mid-stream -> next hop gap=1, lost=440, yields+1
def test_unavailable_once_after_500ms(cap):   # no hop for 600 ms -> exactly one kUnavailable
def test_restart_after_2s_and_retry_spacing(cap):  # no hop 2.1 s -> kRestart; no start() before 5 s after the last attempt
def test_failed_reinit_retries_every_5s_then_recovers(cap):  # init fail, fail, ok at 5 s spacing; the hop after has gap=1
def test_recovery_after_hops_and_a_drop_dates_exactly(cap):  # 5 hops, a counted drop, 2 s silence, restart, re-init:
    # the first hop after re-init ends at the new clock's first stamp (not in the future) and its lost is
    # gap_lost_samples(prev_end, t_end, counted) with counted = the discarded partial + drop (no unsigned wrap)
def test_fake_failures_fail_without_calling_start(cap):  # fake_failures=2 -> two kInitFailed, start() called once
def test_four_unblocked_hops_yield(cap):      # 4 hops whose reads took < 500 us -> one yield; a blocked read resets
def test_first_hop_after_boot_has_no_gap(cap):
```
Each asserts on the printed lines with the exact values in its comment.

- [ ] **Step 2: Run to verify they fail**

Run: `PYTHONPATH=src /home/garamizo/xmas-lights/.env/bin/pytest -q tests/test_mic_capture.py`
Expected: FAIL (compile error: `mic_capture_core.h` not found).

- [ ] **Step 3: Implement `Arduino/music_3d/mic_capture_core.h`** per the Interfaces block and the loop description.

- [ ] **Step 4: Run to verify they pass**

Run: `PYTHONPATH=src /home/garamizo/xmas-lights/.env/bin/pytest -q tests/test_mic_capture.py tests/test_music_3d.py -k "mic_capture or sample_clock"`
Expected: all pass.

- [ ] **Step 5: Commit** `feat(music_3d): capture state machine over a driver interface, host-tested`

---

### Task 2: IDF driver (`mic_capture.cpp`) and `music_3d` on it

**Files:**
- Create: `Arduino/music_3d/mic_capture.h`, `Arduino/music_3d/mic_capture.cpp`
- Modify: `Arduino/music_3d/audio_task.cpp` (capture code moves out), `Arduino/music_3d/audio_task.h` (pins
  include moves to `mic_capture.h`)
- Test: `tests/test_mic_capture.py` (source guards)

**Interfaces:**
- Consumes: Task 1's `MicDriver`, `MicCapture`, `MicInit`.
- Produces (`mic_capture.h`, board-only):
  ```cpp
  music::MicDriver& mic_driver();               // the one IDF driver (file-static ISR state, SampleClock)
  const music::SampleClock& mic_clock();
  uint32_t mic_overruns();                      // ISR overflow callbacks since boot
  uint32_t mic_missed();                        // coalesced buffers counted by the SampleClock since boot
  const char* mic_slot_name();                  // "left" / "right"
  ```
  `start()` is `audio_task.cpp`'s `start_channel()` without the fake-failure block (Task 1 owns it) and with
  its serial lines kept (`music: I2S init failed: <step>: <err>; retry in 5 s`, `music: I2S capture started
  (SCK %d, WS %d, SD %d, %s slot)`); `stop()` is `stop_channel()`; `read()` wraps `i2s_channel_read` with a
  50 ms timeout and maps `ESP_ERR_TIMEOUT` to `kTimeout`. The DMA constants (8 descriptors x 220 frames),
  the IRAM callbacks and `MIC_SLOT_RIGHT` move unchanged.

- [ ] **Step 1: Write the failing source guards** in `tests/test_mic_capture.py`:
```python
def test_capture_code_lives_in_mic_capture():
    src = (ROOT / "Arduino/music_3d/audio_task.cpp").read_text()
    cap = (ROOT / "Arduino/music_3d/mic_capture.cpp").read_text()
    for s in ("i2s_new_channel", "i2s_channel_read", "IRAM_ATTR", "gpio_pulldown_en"):
        assert s not in src and s in cap, s
    assert "MicCapture" in src and '#include "../common/mic_pins.h"' in (ROOT / "Arduino/music_3d/mic_capture.h").read_text()
```
- [ ] **Step 2: Run to verify it fails** — `pytest -q tests/test_mic_capture.py -k lives`. Expected: FAIL (file missing).
- [ ] **Step 3: Implement** `mic_capture.h/.cpp`; rewrite `audio_task()` as a loop over `MicCapture::step()`:
  `kHop` -> convert `(raw >> 8) / 2^23` to float, apply the gap via `gap_lost_samples` + `discontinuity`
  (reset the event queue on a full reset), `push_hop`, status, stats (as today); `kInitFailed` and
  `kUnavailable` -> `publish_safe` (and `capturing = false`); `AudioStats.overruns/missed/yields/
  init_failures` from `mic_overruns()`, `mic_missed()` and `MicCounters`.
- [ ] **Step 4: Verify** — `pytest -q tests/test_mic_capture.py tests/test_music_3d.py` all pass;
  `pio run -d Arduino/music_3d` and `PLATFORMIO_BUILD_FLAGS="-DMUSIC_FAKE_I2S_FAIL=2 -DMIC_SLOT_RIGHT" pio run -d Arduino/music_3d`
  succeed; `pio run -d Arduino/mic_test` still succeeds (it shares only `mic_pins.h`).
- [ ] **Step 5: Commit** `refactor(music_3d): I2S capture in mic_capture.* on the shared state machine`

---

### Task 3: Hop conversion (`mic_hops.h`)

**Files:**
- Create: `Arduino/music_layered/mic_hops.h`
- Create: `tests/mic_layered_host.cpp`, `tests/test_mic_layered.py`

**Interfaces:**
- Consumes: `portal::Hop` (`music_portal/stream_hops.h`), `music::MicHop`, `music::gap_lost_samples`.
- Produces:
  ```cpp
  namespace layered {
  inline int16_t mic_sample(int32_t raw) { return (int16_t)(raw >> 16); }
  class MicHopper {
   public:
    // Fills h (gen 1). arrival_us = t_end_us. lost: 0, or gap_lost_samples(prev_end, t_end, counted) on a gap.
    void convert(const music::MicHop& in, portal::Hop* h);
    uint32_t end_pos() const;
  };
  // music_3d's make_config: silence_dbfs = SILENCE_DBFS; with MIC_GAIN_DB defined, agc = false and
  // fixed_gain_db = MIC_GAIN_DB (net_audio's copy ignores MIC_GAIN_DB). Used for both halves and both consumers.
  inline music::TrackerConfig tracker_config();
  }
  ```
  The first hop has `lost` 0 and `end_pos` 220; each later one adds `lost + 220`.

`tests/mic_layered_host.cpp` (modes chosen by `argv[1]`, key=value lines out, as `telemetry_host.cpp`);
compiled with `-I Arduino/music_3d -I Arduino/music_portal -I Arduino/music_layered` plus
`Arduino/music_portal/portal_core.cpp` and `Arduino/music_3d/beat_tracker.cpp` (Task 4 needs them).

- [ ] **Step 1: Write the failing tests** (mode `hops`):
```python
def test_sample_scale():       # raw 0x7FFFFF00 -> 32767; 0x80000000 -> -32768; 0x00012300 -> 1 (24-bit LSBs dropped)
def test_positions_without_gaps():   # 3 hops -> end_pos 220, 440, 660; lost 0; gen 1; arrival == t_end
def test_gap_uses_capture_times():   # hop at t, then gap with counted 220 and t_end + 30 ms -> lost 440, end_pos += 660
def test_gap_counted_exceeds_times():  # counted 1000, times say 220 -> lost 1000
def test_end_pos_wraps():      # start near 2**32 - 220: next end_pos wraps to the low value, no crash
def test_fixed_gain_config():  # driver also built with -DMIC_GAIN_DB=20: agc false, fixed 20 dB, and a FrontConsumer
    # fed 100 hops of a -50 dBFS tone reports gain_db == 20.0; the default build reports agc true
```
- [ ] **Step 2: Run to verify they fail** — `pytest -q tests/test_mic_layered.py`. Expected: FAIL (compile).
- [ ] **Step 3: Implement `mic_hops.h`**; the driver gets a setter for the starting `end_pos` (test-only
  constructor argument `MicHopper(uint32_t start_pos = 0)`).
- [ ] **Step 4: Verify** — `pytest -q tests/test_mic_layered.py` passes.
- [ ] **Step 5: Commit** `feat(music_layered): mic hops to portal::Hop`

---

### Task 4: Host-tested pieces for the server and diagnostics

**Files:**
- Create: `Arduino/music_layered/monitor_json.h` (the `"layered"` splice, the `Viewers` table, `streaming_due`)
- Modify: `Arduino/music_layered/telemetry.h` (status fields, `mic` event, dedupe), `Arduino/music_layered/music_layered.ino` (the `format_status` call)
- Modify: `tests/mic_layered_host.cpp`, `tests/test_mic_layered.py`, `tests/telemetry_host.cpp`, `tests/test_telemetry.py`

**Interfaces:**
- Produces:
  ```cpp
  namespace layered {
  struct ShowInfo {
    char pattern[24]; bool music, live; float bpm; uint32_t bursts;
    int power, level, bright; char led[12]; bool sinric;
    bool capturing; uint32_t overruns, missed, init_failures, restarts; float front_ms, back_ms; char err[48];
  };
  // stats_json(...) into buf, then ",\"layered\":{...}}" replacing its final '}'. 0 (buf "") if it does not fit.
  size_t monitor_json(char* buf, size_t cap, const portal::Snapshot& s, const portal::Record* r, int n,
                      const portal::BoardStats& b, const ShowInfo& li);
  class Viewers {          // up to 2 WebSocket viewer fds
   public:
    bool add(int fd);       // false: full (the caller closes it with 1013); re-adding a known fd is a no-op true
    void remove(int fd);    // on close or a failed send; unknown fds ignored
    int count() const;
    int at(int i) const;
  };
  // true once all three have happened (any order): the server is up, the LEDs reached full brightness and the
  // back half processed a mic hop (snapshot.processed != 0). The offline LED gate can ramp at ~63 s without
  // WiFi, so full brightness alone does not imply the network stages.
  inline bool streaming_due(bool server_up, bool full_bright, bool hop_processed) {
    return server_up && full_bright && hop_processed;
  }
  }
  namespace tele {
  enum class Ev : uint8_t { kBoot, kLed, kAlexa, kSinric, kWifi, kServer, kAudio, kMusic, kPattern, kMic };
  // kMic: a = 1 ok / 0 failed / 2 restart; text = a short step id (<= 12 chars: new_channel, init_std,
  // pulldown, callbacks, enable, fake), b = the esp_err_t as a number. Event::text (24) and text2 (16) are
  // too short for IDF names such as i2s_channel_register_event_callback / ESP_ERR_INVALID_STATE; the serial
  // line keeps the full names.
  struct MicNow { int mic; float lvl, gain; uint32_t disc; float front_ms, back_ms, age_ms; };
  class MicEventFilter {   // one failure event per distinct (step, err) until the next success
   public:
    bool on_failure(const char* step, int err);   // true: send it
    void on_success();
  };
  }
  ```
  `format_status` gains a `const MicNow&` argument and appends ` mic=%d lvl=%.1f gain=%.1f disc=%u front=%.2f
  back=%.2f age=%.0f` after `sendfail` ; `Window` keeps the worst one-second `age_p95`; `format_event` prints
  `ev=mic ok=1`, `ev=mic ok=0 step=<id> err=<number>`, `ev=mic restart=1`.

- [ ] **Step 1: Write the failing tests.**
  `tests/test_mic_layered.py` (mode `json`, `stage`):
  ```python
  def test_monitor_json_is_valid_and_complete():  # json.loads; every board key of stats_json; layered keys:
      # pattern music live bpm bursts power level bright led sinric mic{capturing overruns missed init_failures restarts front_ms back_ms err}
  def test_monitor_json_widest_values_fit_3072():  # kMaxRecordsPerSend (16) widest records + widest strings fit
  def test_monitor_json_state_only_fits():         # n = 0 always fits (the fallback when a batch does not)
  def test_monitor_json_refuses_small_buffer():    # cap 200 -> length 0, buf ""
  def test_viewers_lifecycle():  # add 5, add 7 -> ok; add 9 -> full; remove 5 -> 7 kept; add 9 ok; remove 99 no-op;
      # fd reuse: remove 7, add 7 -> one entry; failed send on 9 -> remove -> count 1
  def test_streaming_due_needs_all_three():        # all 8 combinations: only (T,T,T) -> 1, incl. WiFi after the offline ramp
  ```
  `tests/test_telemetry.py`:
  ```python
  def test_status_line_has_mic_fields_and_fits():  # keys mic lvl gain disc front back age; widest values < 400 B
  def test_mic_event_lines():   # 'ev=mic ok=1', 'ev=mic ok=0 step=callbacks err=259', 'ev=mic restart=1';
      # every step id fits Event::text unclipped
  def test_mic_failure_dedupe_resets_on_success():  # fail A, fail A -> 1; fail B -> 2; success; fail A -> 3
  ```
  Update `test_status_line_keys_and_length` and `telemetry_host.cpp`'s `status_line` scenario for the new
  signature, and the sketch's `format_status` call (passing a zeroed `MicNow` until Task 7 fills it), so
  `pio run -d Arduino/music_layered` still builds at the end of this task.
- [ ] **Step 2: Run to verify they fail** — `pytest -q tests/test_mic_layered.py tests/test_telemetry.py`. Expected: FAIL.
- [ ] **Step 3: Implement** `monitor_json.h` (header-only; uses `portal::stats_json` from `portal_core.cpp`),
  `streaming_due`, and the `telemetry.h` changes.
- [ ] **Step 4: Verify** — both test files pass; `pio run -d Arduino/music_layered` succeeds.
- [ ] **Step 5: Commit** `feat(music_layered): monitor JSON, mic telemetry fields and events, streaming stage rule`

---

### Task 5: The monitor page (`monitor.html`) and its generator

**Files:**
- Create: `Arduino/music_layered/monitor.html`, `tests/test_monitor_page.py`
- Modify: `Arduino/music_layered/gen_page.py` (generate `monitor_page.h` here, not `music_portal/portal_page.h`)
- Modify: `.gitignore` (`Arduino/music_layered/monitor_page.h`)

**Interfaces:**
- Consumes: the JSON of Task 4 (`monitor_json`), the portal's `board` field names.
- Produces: `monitor_page.h` with `kMonitorPageGz[]`/`kMonitorPageGzLen`. `music_portal/gen_page.py`'s
  `render(html_bytes) -> str` hard-codes `kPortalPage*` and "from portal.html": `music_layered/gen_page.py`
  calls `render()` and replaces `kPortalPage` with `kMonitorPage` and `portal.html` with `monitor.html`, then
  writes `monitor_page.h` only when its text changed (as `generate()` does).
  A `<script id="monitor-logic">` block of pure functions:
  ```js
  function wsUrl(protocol, host)            // 'ws://<host>/ws' (wss on https), no query
  function reconnectDelay(attempt)          // 500 ms doubling to 8 s
  function modeName(s)                      // 'no audio' (!layered.mic.capturing) | 'quiet' (!gate) | 'calm' | 'stopped' | 'tracking'
  function micText(m)                       // e.g. 'capturing, overruns 0, missed 0, init failures 0, restarts 0'
  function meterFraction(level, floor = -90, top = 0)  // clamp to [0, 1]
  const KEEPALIVE_MS = 5000
  ```
  The DOM part: connection line + uptime, mic panel (level meter with the `SILENCE` mark from the JSON's
  threshold if present, else -60), the three beat meters with `th`, mode, meter, tempo, the activation trace
  with beat/downbeat markers from `acts`/`events`, the show panel, the board panel (portal's `BOARD` list),
  a link to `/log`; it sends the text `k` every `KEEPALIVE_MS`. Reuse `portal.html`'s CSS and the trace and
  meter drawing code; drop everything listed in the spec's "Removed relative to portal.html".

- [ ] **Step 1: Write the failing tests** (`tests/test_monitor_page.py`, node, same harness as
  `test_portal_page.py` but on `monitor-logic`):
  ```python
  def test_ws_url_has_no_rate():           # wsUrl('http:', '192.168.1.8') == 'ws://192.168.1.8/ws'
  def test_reconnect_delay_caps_at_8s():   # 0->500, 1->1000, 4->8000, 9->8000
  def test_mode_names():                   # the five cases
  def test_meter_fraction_clamps():        # -120 -> 0, 0 -> 1, -45 -> 0.5
  def test_page_has_no_browser_audio():    # 'getUserMedia', 'AudioWorklet', 'rate=' not in the page; 'KEEPALIVE_MS' in it
  def test_generated_header_names():       # running gen_page.py writes monitor_page.h with kMonitorPageGz / kMonitorPageGzLen
  ```
- [ ] **Step 2: Run to verify they fail.** Expected: FAIL (no page).
- [ ] **Step 3: Implement** the page and the generator change.
- [ ] **Step 4: Verify** — `pytest -q tests/test_monitor_page.py tests/test_portal_page.py` pass (the portal's page is untouched).
- [ ] **Step 5: Commit** `feat(music_layered): monitor page`

---

### Task 6: `mic_audio`, the monitor server and the sketch switch-over

**Files:**
- Create: `Arduino/music_layered/mic_audio.h`, `mic_audio.cpp`, `monitor_server.h`, `monitor_server.cpp`,
  `mic_capture.cpp` (wrapper: `#include "../music_3d/mic_capture.cpp"`)
- Delete: `Arduino/music_layered/net_audio.cpp`, `Arduino/music_layered/portal_server.cpp` (wrappers)
- Modify: `Arduino/music_layered/music_layered.ino`, `Arduino/music_layered/platformio.ini` (comments only)
- Modify: `tests/test_music_layered.py` (source guards)

**Interfaces:**
- Consumes: Tasks 1-5.
- Produces:
  ```cpp
  // mic_audio.h (PortalEvent, BootAlloc, boot_alloc_record, boot_allocs, kEventQueueDepth move here)
  bool mic_audio_reserve();                                 // as net_audio_reserve minus the hop queue
  bool mic_audio_begin(QueueHandle_t events, QueueHandle_t status);  // tasks; waits <= 1 s for the first init
  portal::Snapshot mic_audio_snapshot();
  int mic_audio_drain(portal::Record* out, int max);
  void mic_audio_board_stats(portal::BoardStats* b, float* front_ms, float* back_ms);
  struct MicAudioStats { bool capturing, had_hop; uint32_t overruns, missed, init_failures, restarts, yields;
                         music::MicInit last_init; };
  MicAudioStats mic_audio_stats();
  uint32_t mic_audio_live_gen();                            // 1 after begin
  // monitor_server.h
  bool monitor_reserve();                                   // the 3 KB send buffer (boot allocation)
  bool monitor_begin();                                     // httpd: 4 sockets, LRU purge, the portal's task settings
  void monitor_set_info(const portal::BoardStats& b, float fps, float p99, float fmax, float age_p95,
                        const layered::ShowInfo& li);       // loop, once a second
  ```
  Front task: on `kHop` -> `MicHopper::convert` -> `FrontConsumer::consume(h, 1, &frame)` -> frame queue;
  on `kInitOk`/`kInitFailed`/`kRestart` -> a `tele` event through a callback set by the sketch (the
  sketch's `tele_push`, filtered by `MicEventFilter`); on `kInitFailed`/`kUnavailable` -> safe status. The
  first init's result signals `mic_audio_begin` (a binary semaphore, 1 s timeout). Back task: `net_audio.cpp`'s.
  Server: `GET /` sends `kMonitorPageGz` with `httpd_resp_send_chunk` in chunks of at most 1024 B then the
  empty chunk; `/data` and `/log` as `portal_server.cpp`; `/ws`: viewers in a 2-slot fd table (a third gets
  close 1013), incoming frames read and ignored, a 100 ms `esp_timer` queues one send at a time
  (`httpd_queue_work`, as the portal's sender) that drains at most `kMaxRecordsPerSend` (16) records (the
  rest stay queued for the next send; the queue holds 64) and sends the same `monitor_json` text to every
  viewer, removing (`Viewers::remove`) and closing one whose send fails; if a batch ever does not fit it
  sends the state-only JSON (n = 0) and counts the dropped records in `ring_overflow`.

- [ ] **Step 1: Write the failing source guards** in `tests/test_music_layered.py`:
  ```python
  def test_layered_takes_audio_from_the_mic():
      d = ROOT / "Arduino/music_layered"
      assert not (d / "net_audio.cpp").exists() and not (d / "portal_server.cpp").exists()
      assert (d / "mic_capture.cpp").read_text().strip() == '#include "../music_3d/mic_capture.cpp"  // music_3d\'s source, compiled unchanged into this firmware'
      ino = (d / "music_layered.ino").read_text()
      assert "mic_audio_begin(" in ino and "net_audio" not in ino and "portal_begin(" not in ino
  def test_page_is_sent_in_small_chunks():
      src = (ROOT / "Arduino/music_layered/monitor_server.cpp").read_text()
      assert "httpd_resp_send_chunk" in src and "kPageChunk = 1024" in src
      assert "max_open_sockets = 4" in src
  def test_mic_init_runs_on_the_front_task():
      src = (ROOT / "Arduino/music_layered/mic_audio.cpp").read_text()
      assert "mic_driver()" in src and "xSemaphoreTake" in src  # begin waits for the task's first init
  ```
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement** the files and switch the sketch: `mic_audio_*` for `net_audio_*`, `monitor_*` for
  `portal_*` (boot allocations: `mic_audio_reserve() && monitor_reserve()`), the serial URL line without the
  Chrome-flag hint, the boot report adds `mic: SCK %d WS %d SD %d, %s slot, gain %s`, `audio_live_step`
  fed with `mic_audio_live_gen()`. Telemetry and the serial line keep today's fields in this task.
- [ ] **Step 4: Verify** — `pytest -q tests/test_music_layered.py tests/test_mic_layered.py tests/test_telemetry.py`
  pass; `pio run -d Arduino/music_layered` succeeds (record the RAM/flash lines in the commit message).
- [ ] **Step 5: Commit** `feat(music_layered): the tree microphone as the audio source; monitor server`

---

### Task 7: Diagnostics wiring (serial line, telemetry, boot log)

**Files:**
- Modify: `Arduino/music_layered/music_layered.ino`
- Modify: `tests/test_music_layered.py` (source guards)

**Interfaces:**
- Consumes: `tele::MicNow`, `MicEventFilter`, `streaming_due`, `mic_audio_stats()`, `layered::ShowInfo`.

Changes: the serial stats line replaces `gen %u pos %u` with `mic %d overruns %u missed %u init_fail %u
restarts %u`; `tele_tick` passes `MicNow` (front/back 10 s means, worst age p95) and `over` = overruns +
missed delta, `qpeak` = the frame queue's peak; `boot_log_tick` marks `kStreaming` when `streaming_due
(server_up, full_bright, mic_audio_snapshot().processed != 0)` and keeps the once-a-minute saves for the first 10 min regardless
of audio (the `!streamed` conditions go); `monitor_set_info` gets the `ShowInfo` once a second.

- [ ] **Step 1: Write the failing source guards**:
  ```python
  def test_boot_log_streaming_waits_for_full_brightness():
      ino = (ROOT / "Arduino/music_layered/music_layered.ino").read_text()
      assert "streaming_due(" in ino and "!streamed && now >= next_log_save_us" not in ino
  def test_stats_line_reports_the_mic():
      ino = (ROOT / "Arduino/music_layered/music_layered.ino").read_text()
      assert "init_fail %u restarts %u" in ino and "gen %u pos %u" not in ino
  ```
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Verify** — the three music_layered test files pass; builds succeed for the default and for
  `-DNO_TELEMETRY`, `-DNO_ALEXA`, `-DMIC_GAIN_DB=20`, `-DMIC_SLOT_RIGHT`, `-DMUSIC_FAKE_I2S_FAIL=2`.
- [ ] **Step 5: Commit** `feat(music_layered): mic diagnostics in the stats line, telemetry and boot log`

---

### Task 8: Docs, recipes and the full suite

**Files:**
- Modify: `CLAUDE.md` (`music_layered` entry: mic, monitor page/server, new flags and fields, the boot-stage
  rule; `music_3d` entry: `mic_capture_core.h`/`mic_capture.*`), `README.md` (music_layered usage: no phone,
  open `http://<board>/` to monitor), `docs/music_layered_board_test.md` (the spec's six board checks replace
  the phone-streaming ones), `justfile` (the `lights-music-layered` comment; the `pio` help lines for the mic
  flags list `music_layered` too)

- [ ] **Step 1:** Edit the docs.
- [ ] **Step 2:** Full suite: `PYTHONPATH=src /home/garamizo/xmas-lights/.env/bin/pytest -q` — all pass, 0 unexpected skips.
- [ ] **Step 3:** Builds: `music_3d`, `music_layered` (default + the Task 7 variants), `music_portal`, `mic_test`.
- [ ] **Step 4: Commit** `docs: music_layered with the tree microphone`
