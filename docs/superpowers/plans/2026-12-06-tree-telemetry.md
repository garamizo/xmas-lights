# Tree telemetry and dark boot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** music_layered sends timestamp-free status and event lines over UDP to a relay on the home PC, which
dates them into `events.txt` and `status.txt`; the LEDs stay dark at boot until Alexa's stored on/off state
is known; WiFi transmit power back to 19.5 dBm.

**Architecture:** Two new pure, host-testable headers in `Arduino/music_layered/` (`led_gate.h`: the dark-boot
decision; `telemetry.h`: event ring, 10 s aggregator, line formatters), a restore window in the shared
`Arduino/common/alexa.h` (state-only mode only), the glue in `music_layered.ino`, and a stdlib Python relay
(`src/xmas_lights/board_relay.py`) run as a systemd user service by a `just` recipe.

**Tech Stack:** ESP32 Arduino 3.3 / IDF 5 (pioarduino), FreeRTOS, lwIP `WiFiUDP`; host C++17 tests driven by
pytest; Python 3 stdlib (socket, datetime).

**Spec:** `docs/superpowers/specs/2026-12-06-tree-telemetry-design.md`

## Global Constraints

- Work in the worktree `.worktrees/music-layered` on `feat/music-layered`; never touch master or the main checkout.
- No flash writes, no TLS, no blocking network call on the draw path; the UDP send is non-blocking and never retried.
- `Arduino/common/alexa.h` keeps today's behaviour for every caller outside the restore window and for
  non-state-only callers (`alexa_begin`); existing `tests/test_alexa.py` stays green unchanged.
- Fallback timings: no power callback 5 s after Sinric connects -> on (`no_state`); undecided 60 s after boot -> on (`offline`).
- Ramp 0 -> Alexa's level over 3 s (`kRampUs` 3000000). `BOOT_BRIGHTNESS` is removed.
- `WIFI_TX_POWER` default `WIFI_POWER_19_5dBm`.
- Telemetry: `LOG_HOST` default `"192.168.1.131"`, `LOG_PORT` default 5140, `NO_TELEMETRY` turns it off.
  One line per datagram, < 400 bytes, kind letter then space-separated `key=value`, no spaces inside values,
  every line starts `id= b= up= n=` (random 32-bit boot id from `esp_random()`, boot log seq or 0, uptime ms, line number).
- Status every 10 s, aggregated over all 10 one-second ticks. Event ring depth 32, drop-oldest, counted.
- Relay: UDP 0.0.0.0:5140; files `~/.local/share/xmas-lights/board-log/events.txt` and `status.txt`; each line
  `YYYY-MM-DD HH:MM:SS.mmm` (local) + space + the board's text; offset per boot id = min(arrival - up) over
  status lines only; hold a boot's lines until its first status line, at most 15 s, else write them dated by
  arrival with `~` after the time; `silent` after 30 s without lines, `heard` when they resume.
- Commit trailers: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and
  `Claude-Session: https://claude.ai/code/session_01DAa91zFwuB35A2WzJb4epr`. Never commit `Arduino/common/credentials.h`.
- Tests: `.env/bin/pytest -q` (full suite ~8 min).

## Review Focus

1. A restored "off" arriving with a nonzero restored brightness, in either order, or the brightness arriving
   after the gate decided: the tree must stay dark. Pinned in Task 1 and Task 2.
2. No internet at boot: tree on at 60 s; if the first Sinric connect later restores "off", the tree goes dark.
   Pinned in Task 2 (`late_restore_off`).
3. Events queued during a WiFi drop, then sent: dated by their own `up`, not their arrival. Pinned in Task 5.
4. The relay restarted while the board runs, and the first line it sees is an old event: held until a
   status line dates it. Pinned in Task 5.
5. A pattern name or reason text with spaces, or a long one: the line stays < 400 bytes with no spaces in
   values. Pinned in Task 3.

---

### Task 1: Restore window in `alexa.h`

**Files:**
- Modify: `Arduino/common/alexa.h`
- Modify: `tests/alexa_stubs/SinricPro.h`, `tests/alexa_stubs/stub_state.h` (record the onConnected callback)
- Modify: `tests/alexa_host.cpp`, `tests/test_alexa.py`

**Interfaces:**
- Produces (all `static`, in `alexa.h`):
  - The restore window: `std::atomic<bool>` that starts **open** (so callbacks delivered before the sketch's
    first frame are covered); `void alexa_restore_window(bool open)`. While open and in state-only mode,
    brightness and adjust callbacks change the level only, never the power; power callbacks behave as today.
    Non-state-only callers ignore the window entirely.
  - An observer, called synchronously from inside each callback after the state is updated (on the Sinric task):
    `enum class AlexaCb : uint8_t { kPower, kLevel, kConnected, kDisconnected };`
    `using AlexaObserver = void (*)(AlexaCb what, uint32_t packed_state, bool in_window);`
    `void alexa_set_observer(AlexaObserver)` (set before `alexa_begin_sinric`; null = none). The sketch stamps
    the time and queues the event there, so several callbacks between two frames each keep their own state,
    window flag and time. `alexa_power_of` / `alexa_level_of` already decode `packed_state`.

- [ ] **Step 1: Write the failing tests** in `tests/test_alexa.py` (scenarios added to `alexa_host.cpp`; the
  stub's `onConnected`/`onDisconnected` store their functions so a scenario can fire them; the scenario's
  observer prints each call as `cb<i>=<what>,<power>,<level>,<win>`):

```python
def test_window_starts_open_before_any_frame(host):
    o = host("restore_off_then_level")   # no window call at all; power off; brightness 80
    assert o["bright"] == "0"
    assert o["cb0"] == "power,0,100,1" and o["cb1"] == "level,0,80,1"

def test_restore_window_brightness_then_off_stays_off(host):
    assert host("restore_level_then_off")["bright"] == "0"     # brightness 80; power off

def test_restore_window_on_takes_restored_level(host):
    assert host("restore_level_then_on")["bright"] == "80"     # max 100; brightness 80; power on

def test_after_window_brightness_turns_on_as_before(host):
    o = host("window_closed")            # power off; alexa_restore_window(false); brightness 50
    assert o["bright"] == "50" and o["cb1"] == "level,1,50,0"

def test_observer_sees_connects(host):
    o = host("connects")                 # connected, disconnected, connected
    assert (o["cb0"], o["cb1"], o["cb2"]) == ("connected,1,100,1", "disconnected,1,100,1", "connected,1,100,1")

def test_legacy_ignores_window(host):
    assert host("legacy_window")["fastled"] == "102"   # alexa_begin(255); brightness 40 with the window open: on as before
```

- [ ] **Step 2: Run them, expect failures** (unknown scenario): `.env/bin/pytest tests/test_alexa.py -q`
- [ ] **Step 3: Implement** the window flag, the observer pointer (`std::atomic<AlexaObserver>`), the
  level-only branch in `alexa_on_brightness` / `alexa_on_adjust` when `alexa_state_only && window`, and observer
  calls in the three callbacks and the onConnected/onDisconnected lambdas. Update the file's header comment.
- [ ] **Step 4: Run** `.env/bin/pytest tests/test_alexa.py -q`: all pass, the five existing tests unchanged.
- [ ] **Step 5: Commit** `feat(alexa): restore window: restored brightness never switches the power`.

### Task 2: `led_gate.h`

**Files:**
- Create: `Arduino/music_layered/led_gate.h`
- Create: `tests/telemetry_host.cpp` (host driver for Tasks 2 and 3: `telemetry_host <scenario>`, prints key=value)
- Create: `tests/test_telemetry.py` (builds the driver with `c++ -std=gnu++17 -Wall -pthread -I Arduino/music_layered`, as `test_alexa.py` does)
- Modify: `tests/alexa_host.cpp`, `tests/test_alexa.py` (the combined alexa + gate scenarios below)

**Interfaces:**
- Produces (namespace `gate`, no Arduino includes):
  - `enum class Why : uint8_t { kWaiting, kRestored, kNoState, kOffline, kNoAlexa }`, `const char* why_name(Why)`
    -> `"waiting" "restored" "no_state" "offline" "no_alexa"`.
  - `constexpr int64_t kNoStateUs = 5000000, kOfflineUs = 60000000;`
  - `struct Inputs { int64_t now_us; bool alexa; int64_t connected_us; int64_t power_us; };` (`-1`: not yet;
    `connected_us` is the first Sinric connect, `power_us` the first power callback)
  - `struct LedGate { Why why = Why::kWaiting; int64_t decided_us = -1; bool step(const Inputs&); };` step
    returns true exactly once, on the frame it decides. Order: `!alexa` -> no_alexa; `power_us >= 0` ->
    restored; `connected_us >= 0 && now - connected_us >= kNoStateUs` -> no_state; `now >= kOfflineUs` -> offline.
  - `bool restore_window_open(const Inputs&)`: `alexa && (connected_us < 0 || now - connected_us < kNoStateUs)`.
    **Window policy (the spec is amended to match):** the window runs from boot until 5 s after the first
    Sinric connect, independent of the decision. A restored brightness arriving after the restored power still
    only sets the level. Accepted cost: a real "set brightness" command in those 5 s does not switch the tree
    on; a restore brightness later than 5 s after connect behaves as a live command.

- [ ] **Step 1: Write the failing tests.** Gate-only scenarios in `telemetry_host.cpp` print `why`,
  `decided_ms`, `window`:

```python
def test_gate_restored(t):        assert t("gate_restored") == {"why": "restored", "decided_ms": "2300", "window_at_4s": "1", "window_at_8s": "0"}  # connect 2 s, power 2.3 s
def test_gate_no_state(t):        assert t("gate_no_state")["why"] == "no_state" and t("gate_no_state")["decided_ms"] == "7000"  # connect 2 s
def test_gate_offline(t):         assert t("gate_offline") == {"why": "offline", "decided_ms": "60000", "window_at_70s": "1"}
def test_gate_no_alexa(t):        assert t("gate_no_alexa") == {"why": "no_alexa", "decided_ms": "0"}
def test_gate_decides_once(t):    assert t("gate_once")["decisions"] == "1"
```

  Combined behaviour: `alexa_host.cpp` also includes `../Arduino/music_layered/led_gate.h` and simulates the
  sketch's brightness `min(ramp(now, decided), alexa_brightness())` with the window driven by the gate, at
  `max` 64. Scenarios print `bright_at_<s>`:

```python
def test_combined_restored_off_with_level_before_first_frame(host):
    o = host("combo_off_level_early")    # callbacks at t=0 (before any gate step), connect 2 s
    assert o["bright_at_3"] == "0" and o["bright_at_10"] == "0"

def test_combined_restored_on_ramps(host):
    o = host("combo_on")                 # connect 2 s, brightness 50 at 2.1 s, power on at 2.2 s
    assert o["bright_at_2.2"] == "0" and o["bright_at_6"] == "32"

def test_combined_no_state_then_late_off(host):
    o = host("combo_no_state_late_off")  # connect 2 s, nothing; power off at 9 s
    assert o["bright_at_8"] != "0" and o["bright_at_9.1"] == "0"

def test_combined_offline_then_restore_off(host):
    o = host("combo_offline_restore")    # no connect until 75 s; power off and brightness 80 at 75.5 s
    assert o["bright_at_65"] == "64" and o["bright_at_76"] == "0" and o["bright_at_90"] == "0"

def test_combined_brightness_at_window_edge(host):
    o = host("combo_edge")               # connect 2 s, power off 2.1 s; brightness 80 at 6.9 s and at 7.1 s
    assert o["bright_at_7.0"] == "0" and o["bright_at_7.2"] != "0"   # the documented boundary
```

- [ ] **Step 2: Run** `.env/bin/pytest tests/test_telemetry.py -q`: fails (no header).
- [ ] **Step 3: Implement** `led_gate.h` as specified.
- [ ] **Step 4: Run** again: pass.
- [ ] **Step 5: Commit** `feat(music_layered): LED gate: dark until Alexa's state is known`.

### Task 3: `telemetry.h`

**Files:**
- Create: `Arduino/music_layered/telemetry.h`
- Modify: `tests/telemetry_host.cpp`, `tests/test_telemetry.py`

**Interfaces:**
- Produces (namespace `tele`, no Arduino includes; `<stdint.h> <stdio.h> <string.h>` only):
  - `enum class Ev : uint8_t { kBoot, kLed, kAlexa, kSinric, kWifi, kServer, kAudio, kMusic, kPattern };`
  - `struct Event { uint64_t up_ms; Ev ev; int32_t a, b, c, d; char text[24], text2[16]; };` with per-kind meaning:
    boot `text` reset reason name (`portal::reset_reason_name`), `text2` the previous boot's furthest stage
    name, `a` the previous boot's saved up_s (formatted `rr=<text> prev_stage=<text2> prev_up=<a>`; with no
    previous record `prev_stage=- prev_up=-`, `b = -1`);
    led `text` why name, `a` power 0/1, `b` level 0..100, `c` power callback ms after connect or -1, `d` level
    callback ms or -1; alexa `a` power, `b` level, `c` window 0/1; sinric `a` up; wifi `a` up, `b` rssi or
    reason code, `c` channel; server `a` up; audio `a` live, `b` gen; music `a` on; pattern `text` name.
  - `template <class Lock> struct EventRing { static constexpr int kDepth = 32; void push(const Event&);
    bool pop(Event*); uint32_t take_dropped(); Lock lock; }`: drop-oldest when full. Push (including the
    eviction and the dropped count), pop and take_dropped each hold the same `lock` for their whole body and
    do nothing else inside it (only the ~60-byte copy). `Lock` has `lock()`/`unlock()`; the board's wraps one
    statically initialised `portMUX_TYPE` (`portENTER_CRITICAL`), the host test's a `std::mutex`.
  - `struct Second { uint32_t heap, heap_min, largest; float fps, frame_max_ms; uint32_t overruns, queue_peak, bursts;
    float send_ms; };` (`overruns` is this second's increase: the sketch takes the difference of net_audio's
    since-boot counter; `send_ms` the time this second's UDP sends took)
  - `struct Window { void add(const Second&); void reset(); int n; uint32_t heap_min_10s, largest_min, heap_min_all;
    float fps_min, fps_mean, frame_max_ms, send_max_ms; uint32_t overruns, queue_peak_max, bursts; };`
  - `struct Header { uint32_t id, boot; uint64_t up_ms; uint32_t n; };` (64-bit uptime: no wrap after 49.7 days)
  - `struct Now { int rssi; float tx_dbm; int sinric, power, level, cap, live, music; float bpm; const char* pattern;
    uint32_t dropped, send_failed; };`
  - `int format_status(char* out, size_t cap, const Header&, const Now&, const Window&)`,
    `int format_event(char* out, size_t cap, const Header&, const Event&)`: return the length, or -1 if it
    would not fit; any space or non-printable in a text value becomes `_`, text values are cut at 23 chars.
  - Key set (status): `s id b up n rssi tx heap heapmin big sinric power level cap live music bpm pat fps fpsmin fmax over qpeak bursts sendms drop sendfail`.
    Events: `e id b up n ev=<boot|led|alexa|sinric|wifi|server|audio|music|pattern>` plus the fields above.
  - `constexpr int kMaxLine = 400;`

- [ ] **Step 1: Write the failing tests**:

```python
def test_status_line_keys_and_length(t):
    o = t("status_line")   # prints line=<the line with spaces as ~> len=<n>
    line = o["line"].replace("~", " ")
    assert line.startswith("s id=")
    keys = [kv.split("=")[0] for kv in line.split()[1:]]
    assert keys[:4] == ["id", "b", "up", "n"] and "heapmin" in keys and "fpsmin" in keys
    assert int(o["len"]) < 400

def test_window_keeps_a_dip_in_second_3(t):
    o = t("window_dip")    # 10 seconds, heap 60000 except 41000 in second 3; frame max 13 except 250 in second 3
    assert o["heap_min_10s"] == "41000" and o["frame_max"] == "250.0" and o["fps_min"] == "4.0"

def test_ring_drops_oldest(t):
    o = t("ring_overflow")  # push 40 events with up 1..40, pop all
    assert o["first_up"] == "9" and o["count"] == "32" and o["dropped"] == "8"

def test_ring_concurrent_producers(t):
    o = t("ring_threads")   # 3 threads push 10000 events each while the main thread pops
    assert int(o["popped"]) + int(o["dropped"]) == 30000 and o["order_ok"] == "1"   # per producer, increasing

def test_window_counts_overrun_deltas(t):
    o = t("window_overruns")  # since-boot counter readings 5,6,6,6,...: deltas 0,1,0,...
    assert o["overruns"] == "1"

def test_uptime_past_49_days(t):
    assert t("long_uptime")["up"] == "4320000000"   # 50 days in ms

def test_text_values_have_no_spaces(t):
    o = t("pattern_spaces")  # pattern "candy cane twist with a very long name"
    line = o["line"].replace("~", " ")
    assert "name=candy_cane_twist_with_a" in line and len(line) < 400

def test_event_lines(t):
    o = t("event_lines")     # one of each Ev, printed as l0..l8
    lines = [o[f"l{i}"].replace("~", " ") for i in range(9)]
    assert lines[1].split()[5:] == ["ev=led", "why=restored", "power=0", "level=80", "pwr_ms=310", "lvl_ms=-"]
    assert all(l.startswith("e id=") for l in lines)
```

  (The driver prints values with spaces replaced by `~` so the pytest key=value split works.)
- [ ] **Step 2: Run**: fails.
- [ ] **Step 3: Implement** `telemetry.h`.
- [ ] **Step 4: Run** `.env/bin/pytest tests/test_telemetry.py -q`: pass.
- [ ] **Step 5: Commit** `feat(music_layered): telemetry lines, 10 s window and event ring`.

### Task 4: Sketch integration

**Files:**
- Modify: `Arduino/music_layered/music_layered.ino`
- Modify: `tests/test_music_layered.py` (one source-level guard test, below)

**Interfaces:**
- Consumes: Task 1's `alexa_restore_window`, `alexa_set_observer`, `AlexaCb`; Task 2's `gate::LedGate`,
  `gate::restore_window_open`; Task 3's `tele::*`; existing `portal::boot_brightness`, `portal::reset_reason_name`,
  `g_boot_log`/`boot_rec` (`seq`, previous record; `boot_log.cpp`'s `stage_name` is file-static, so the sketch keeps its own 6-name `BootStage` table with a `static_assert` on `kStreaming == 5`), `show.current()->name`, `detector.music()`, `audio_live`,
  `net_audio_live_gen()`, `portal_begin()`.

- [ ] **Step 1: Write the failing guard test** in `tests/test_music_layered.py`:

```python
def test_sketch_defaults_for_telemetry_and_dark_boot():
    ino = (ROOT / "Arduino/music_layered/music_layered.ino").read_text()
    assert "#define WIFI_TX_POWER WIFI_POWER_19_5dBm" in ino
    assert "BOOT_BRIGHTNESS" not in ino
    assert '#define LOG_HOST "192.168.1.131"' in ino and "#define LOG_PORT 5140" in ino
```

- [ ] **Step 2: Run** it: fails.
- [ ] **Step 3: Implement** in the sketch:
  - Defaults: `WIFI_TX_POWER WIFI_POWER_19_5dBm` (comment: the 220 uF capacitor; lower it if brownouts return),
    `LOG_HOST`, `LOG_PORT`; remove `BOOT_BRIGHTNESS` and its prints.
  - Alexa observer (registered with `alexa_set_observer` before `alexa_begin_sinric`; runs on the Sinric task):
    stamps `esp_timer_get_time()`, pushes an `alexa` or `sinric` event with that callback's own state and
    window flag, and stores the first connect, first power and first level times (int64, written under the
    ring's mux, read by the loop under it). The window starts open (Task 1).
  - Gate: each frame, read those times; `alexa_restore_window(gate::restore_window_open(in))`;
    `if (gate.step(in)) { ramp_start_us = now; push led event; }`.
    Without Alexa (`NO_ALEXA` / `!alexa_up` / `!boot_ok`) the inputs say `alexa = false`.
    Brightness: `std::min(portal::boot_brightness(now, ramp_start_us, 0, LED_BRIGHTNESS, kRampUs), alexa_level())`.
    The server no longer sets `ramp_start_us`.
  - Telemetry (all under `#ifndef NO_TELEMETRY`): `static uint32_t boot_id = esp_random()`; a `tele::EventRing`
    with a `portMUX_TYPE` lock; the destination parsed once in setup (`inet_aton(LOG_HOST)`, numeric only: a
    `static_assert`-free runtime check prints an error and disables telemetry if it does not parse, no DNS);
    one lwIP socket (`socket(AF_INET, SOCK_DGRAM, 0)`, `O_NONBLOCK` via `fcntl`) created once WiFi is up and
    kept; lines formatted into a stack buffer and sent with `sendto` (no WiFiUDP: it allocates and resolves
    names); a negative return counts `send_failed`; push events at: boot (in setup, previous record from the boot log),
    led (gate), alexa and sinric (the observer), wifi (`WiFi.onEvent`, registered before `WiFi.begin`, for `ARDUINO_EVENT_WIFI_STA_GOT_IP` with RSSI and channel and
    `ARDUINO_EVENT_WIFI_STA_DISCONNECTED` with `info.wifi_sta_disconnected.reason`), server (`portal_begin`
    result, first failure and first success only per boot), audio (`audio_live` change, gen), music
    (`detector.music()` change), pattern (`show.current()` pointer change).
  - In `stats_tick` (1 s): `window.add(second)` with this second's numbers (overruns as the difference of the
    since-boot counter; `send_ms` measured around the sends); while `WiFi.status() == WL_CONNECTED`, pop and
    send at most 8 queued events per tick (the rest wait for the next second); every 10th tick format and send
    the status line, then `window.reset()`. Header `n` increments per line attempted. The status line's
    `sendms` (max per second over the window) is the board-side check that sending never stalls the draw loop.
  - Update the sketch's header comment and the flags comment.
- [ ] **Step 4: Run** the guard test, then build for the board: `pio run -d Arduino/music_layered` (must
  compile with no new warnings; note the app size), and `pio run -d Arduino/music_layered -e nodemcu-32s`
  with `PLATFORMIO_BUILD_FLAGS=-DNO_TELEMETRY` and with `-DNO_ALEXA` (both compile).
- [ ] **Step 5: Run** `.env/bin/pytest tests/test_music_layered.py tests/test_alexa.py tests/test_telemetry.py -q`: pass.
- [ ] **Step 6: Commit** `feat(music_layered): dark boot until Alexa's state, UDP telemetry, 19.5 dBm`.

### Task 5: Relay

**Files:**
- Create: `src/xmas_lights/board_relay.py`
- Create: `tests/test_board_relay.py`
- Modify: `pyproject.toml` (`[project.scripts] xmas-board-relay = "xmas_lights.board_relay:main"`)

**Interfaces:**
- Produces:
  - `class Relay: __init__(self, log_dir: Path, *, now: Callable[[], float] = time.time)`; `feed(self, data: bytes,
    arrival: float) -> None`; `tick(self, now: float) -> None` (releases held lines past 15 s, writes `silent`
    after 30 s of nothing, writes the hourly `relay alive lines=<n> bad=<n>`); `bad: int`.
  - `def main(argv: list[str] | None = None) -> int`: `--port` (5140), `--dir` (`~/.local/share/xmas-lights/board-log`);
    binds UDP, writes `relay start port=<p>` to events.txt, loops `recvfrom` with a 1 s timeout, calls `feed`/`tick`.
  - Parsing: UTF-8 (errors -> bad), at most 512 bytes, kind letter `s` or `e`, then `key=value` tokens; `id`
    (0..2^32-1), `up` (0..2^53 ms), `n` (0..2^32-1) required decimal ints in range, else bad. Any exception
    while parsing, dating or formatting one datagram counts it as bad and the relay goes on.
  - Writing: status lines -> `status.txt`, event lines and the relay's own lines -> `events.txt`; line =
    `time.strftime("%Y-%m-%d %H:%M:%S", localtime(t)) + f".{ms:03d}"` + (`~` if approximate) + space + the
    received text (relay lines: `relay <what> ...`). Files opened in append mode, flushed per line.
  - Dating per boot id: offset from status lines only (min of arrival - up/1000); events before the first
    status are held (≤ 15 s), then written in `n` order; duplicates (`n` seen) dropped; `heard` reports the gap
    and `boot=same|new`.

- [ ] **Step 1: Write the failing tests** (`Relay` driven directly with explicit arrival times, files read back):

```python
def test_status_dates_events_sent_late(tmp_path):        # status at arrival 1000.0 up=50000; event up=20000 arrives 1001
    ...; assert events[0].startswith(fmt(950.0 + 20.0))   # dated by up, not arrival
def test_old_event_first_is_held_until_status(tmp_path):  # boot event up=0 arrives at 100 (after 60 s offline); status up=60500 at 100.5
    ...; assert events[0].startswith(fmt(40.0))           # 100.5 - 60.5 + 0
def test_held_lines_without_status_written_approximate(tmp_path):  # event only; tick at +16 s
    ...; assert "~ e " in events[0]
def test_reordered_and_duplicate_lines(tmp_path):         # n=3 before n=2 of the same id, n=2 twice
    ...; assert len(events) == 2
def test_new_boot_id_new_offset(tmp_path): ...
def test_silent_then_heard(tmp_path):                     # nothing for 31 s -> "relay silent"; next line -> "relay heard gap=... boot=new"
    ...
def test_bad_datagrams_counted_and_relay_goes_on(tmp_path):  # b"garbage", b"s up=x", b"s id=1 up=99999999999999999999999 n=1", b"\xff\xfe"; then a valid status
    ...; assert relay.bad == 4 and len(status) == 1
def test_uptime_beyond_49_days(tmp_path):                 # up=4320000000 dated without overflow
    ...
def test_udp_end_to_end(tmp_path):                        # main() in a thread on a free port; send one status; read status.txt
    ...
```

  (`fmt(t)` is the test's helper producing the expected local-time prefix.)
- [ ] **Step 2: Run** `.env/bin/pytest tests/test_board_relay.py -q`: fails.
- [ ] **Step 3: Implement** `board_relay.py`; `pip install -e .` is not needed for the tests (module import),
  but re-run `.env/bin/pip install -e . --no-deps -q` so the console script exists for Task 6.
- [ ] **Step 4: Run**: pass.
- [ ] **Step 5: Commit** `feat(relay): board telemetry relay to events.txt and status.txt`.

### Task 6: Service recipe and docs

**Files:**
- Modify: `justfile` (recipe `board-relay action="status"` with `install|up|down|status|tail`)
- Modify: `CLAUDE.md` (music_layered block: dark boot, `-DLOG_HOST/-DLOG_PORT/-DNO_TELEMETRY`, 19.5 dBm,
  no `BOOT_BRIGHTNESS`; a `board_relay.py` line in the `src/xmas_lights/` list), `README.md` (a short
  "Board telemetry" section: what is logged, where, the firewall rule, the DHCP reservation note)
- Modify: `docs/music_layered_board_test.md` (a dark-boot and telemetry check section, the spec's board check)

**Interfaces:**
- `just board-relay install`: writes `~/.config/systemd/user/xmas-board-relay.service` (`ExecStart=<repo>/.env/bin/xmas-board-relay`,
  `Restart=always`, `WantedBy=default.target`), `systemctl --user daemon-reload`, `enable --now`.
  `up`/`down`/`status`: `systemctl --user start|stop|status`. `tail`: `tail -F` both files.
  The unit points at the worktree it was installed from; the README says to reinstall from the main checkout after merging.

- [ ] **Step 1:** Write the recipe; run `just board-relay install`, then `just board-relay status` (active),
  send a test datagram (`printf 's id=1 b=0 up=1000 n=0 rssi=-50' > /dev/udp/127.0.0.1/5140`), check
  `status.txt` has it, then delete those test lines from the two files (`sed -i '/id=1 b=0/d'`).
- [ ] **Step 2:** Update the docs as listed.
- [ ] **Step 3: Run the full suite** `.env/bin/pytest -q`: all pass.
- [ ] **Step 4: Commit** `feat: board-relay service recipe; docs for telemetry and the dark boot`.

### After the tasks (controller)

- Final reviews per the owner's CLAUDE.md (regular + read-only Codex, in parallel, on `e6c796d..HEAD`, given the suite result).
- Flash when the owner plugs the USB in; the owner runs the firewall rule and the board check in `docs/music_layered_board_test.md`.
