# ESP32-hosted live portal (`music_portal`): design

Date: 2026-12-05. Branch `feat/music-portal`. Follows the handoff
`docs/superpowers/handoffs/2026-12-05-music-3d-board-and-esp32-portal.md` and the music_3d spec
`docs/superpowers/specs/2026-12-05-music-3d-design.md`.

## Intent

The owner has no INMP441 microphone yet, so `music_3d` has never run on a board (plan Task 10 is blocked). They
want a firmware in which **the ESP32 itself serves the live portal page**; the browser (an Android phone,
Chrome) captures its microphone and streams the audio to the ESP32; the ESP32 runs the **same C++ beat tracker**
as `music_3d`, drives **the real tree**, and sends the tracker's stats back to the page. No PC in the loop.

Why (owner's words): test real scenarios (live room sound from the browser's microphone, "it must be from the
browser, so I can test real scenarios"), troubleshoot the board's processing, keep the portal's stats. Side
benefit (handoff): most of Task 10's timing and heap numbers before the microphone arrives.

## Goals

1. A PlatformIO firmware `Arduino/music_portal/` that joins the home WiFi, serves the portal page over plain
   http, accepts one browser's audio stream over a WebSocket, runs `music::BeatTracker` on core 0 and the
   `music_3d` wave/calm show on the real tree on core 1.
2. The page shows the tracker's stats as the PC portal does (level, gain, gate, contrast, regularity,
   strength, mode BEATS/CALM/QUIET/STOPPED, bpm, meter, beat-probability trace, the simulated tree) **plus the
   board's own numbers**: hop time mean/max, free heap now/min/largest block, tracker task stack free (the tighter of the two), draw-loop
   fps/p99/max, event age p95, hop-queue overruns and peak depth, discontinuities/full resets, WiFi RSSI, and
   the board backlog seen by the browser (capture position minus board processed position; see The page).
3. The tracker core (`beat_tracker.h/.cpp`, `fft.h`, `model_data.h`, `wave.h`) is shared with `music_3d`, not
   copied: a fix in one is a fix in both.
4. `just lights-portal <port> [flags]` builds and flashes it; the board prints its URL on serial at boot.

## Non-goals

- No Alexa / Sinric Pro in this firmware (owner: "for this live-portal we should disable sinric and alexa").
- No https, no Tailscale, no PC relay (owner: "let's try without the pc hop first. If the router complaints,
  we try alternatives"). No iPhone/Safari support (owner tests from Android Chrome).
- No I2S microphone path; it does not test the I2S driver, the INMP441 slot mapping, DMA dating, missed
  buffers or the SD-pulled check (those stay in Task 10).
- One browser at a time. No recording, no file playback, no settings UI on the page.
- The PC portal (`spikes/music_beat/live_server.py`, `just live-portal`) stays as it is.

## Anti-goals (a failure even if it works)

- A forked copy of the tracker or the show that can drift from `music_3d`.
- Portal overhead hidden inside the numbers it reports: JSON building, socket I/O and page serving must not run
  on the tracker tasks, so their hop times stay comparable with `music_3d`'s.
- A page that fails silently on the insecure-origin problem: it must say what to do.

## Constraints

- Board: classic ESP32 (nodemcu-32s, ~320 KB SRAM, no PSRAM), pioarduino platform 55.03.31-2 (Arduino-ESP32
  3.3.x, same pin as `music_3d`), FastLED 3.10.3, `min_spiffs.csv`, 80 MHz DIO flash (as `music_3d`).
- The prebuilt Arduino libraries include ESP-IDF's `esp_http_server` with WebSocket support
  (`CONFIG_HTTPD_WS_SUPPORT=y`, checked in `framework-arduinoespressif32-libs/esp32/sdkconfig`).
- **Microphone access needs a secure context.** Chrome opens the mic (and AudioWorklet) only on https or
  localhost. Plain http to the ESP32 works only after the owner adds the board's origin (`http://<ip>`) to
  `chrome://flags/#unsafely-treat-insecure-origin-as-secure` on the phone, once per device. The flag names an
  exact origin, so the board needs a stable address: a DHCP reservation in the router (README), and the board
  prints its URL on serial.
- Heap (estimate, unmeasured): ~170 KB free at boot (static RAM ~82 KB in the current `music_3d` build), tracker
  ~80 KB, WiFi ~30-50 KB; without Sinric (~37 KB TLS) roughly 40-60 KB remain for the web server, the hop queue
  and lwIP. The page reports the real numbers.
- madmom-derived model: CC BY-NC-SA 4.0, non-commercial (as `music_3d`).

## Approaches considered

1. **ESP32 serves plain http; Chrome flag on the phone (chosen).** No TLS on the board, so the heap goes to
   the tracker and the numbers resemble production. Costs: one `chrome://flags` entry per device, Chrome only
   (Android/desktop), the board needs a fixed address.
2. **https on the ESP32 with a self-signed certificate.** Works in every browser after a one-time warning, but
   the prebuilt mbedTLS has fixed 16 KB in + 16 KB out record buffers (~37 KB per connection); with ~40-60 KB
   left and the page plus the WebSocket opening two connections, it needs a one-connection limit or a custom
   library rebuild. Only iPhone would need it. Not chosen; possible later.
3. **PC relay on the tailnet** (`tailscale serve` with a real `*.ts.net` certificate, a localhost `socat` to
   the board's http). No warnings, any browser, tailnet-only access, no board cost. Not chosen for the first
   try (owner wants no PC hop); the fallback if the router causes trouble.
4. **The ESP32 on the tailnet itself (MicroLink).** Ruled out: ~100+ KB SRAM on top of the tracker on a
   no-PSRAM board, an ESP-IDF component (not Arduino), no inbound TCP server API, and no `*.ts.net`
   certificates, so the page would still be insecure http.
5. **Page plays a music file instead of the mic** (no secure context needed). Ruled out by the owner: the
   audio must come from the browser's microphone.

## Design

### Firmware layout

`Arduino/music_portal/` (PlatformIO, `src_dir = .`, same platform/board/flash settings as `music_3d`, no
SinricPro dependency):

- `music_portal.ino` — setup (tracker reserve first, FastLED, WiFi, web server, the two tracker tasks), the draw loop.
  The draw loop is `music_3d`'s (events -> `WaveShow::on_beat`, status mailbox -> `ShowMix`, render, show);
  builder's call whether to factor it into a shared header or keep a thin copy of the ~15-line loop body, but
  the show and the tracker are never copied.
- `net_audio.h/.cpp` — the network audio source and the two tracker tasks (front half on core 0, back half on core 1, priority 3; see the task table).
- `portal_server.h/.cpp` — `esp_http_server` handlers and the stats sender.
- `portal.html` — the page (source of truth); gzipped into a generated `portal_page.h` at build time by a
  PlatformIO `extra_scripts` pre-build script (generated file gitignored).
- Shared core reached by relative path from `../music_3d/` (`beat_tracker.h/.cpp`, `fft.h`, `model_data.h`,
  `wave.h`, plus `../patterns_3d/coordinates.h`); the mechanism (a one-line `.cpp` that includes
  `../music_3d/beat_tracker.cpp`, or a `build_src_filter`/`src_dir` arrangement) is the builder's call.
- WiFi credentials from `../common/credentials.h` (`WIFI_SSID`, `WIFI_PASS`; the Sinric keys are unused).
  `WiFi.setSleep(false)`, auto-reconnect, no blocking wait: the tree shows warm white until a client streams.

### Tasks, cores and priorities

| Task | Core | Priority | Work |
|---|---|---|---|
| audio front (`net_audio`) | 0 | 3 | hop queue -> session fence, gaps -> `TrackerFront` (DC, level, gate, AGC, FFT, features, vote summary) -> frame queue (4) |
| audio back (`net_audio`) | 1 | 3 | frame queue -> `TrackerBack` (stop gate, LSTM, DBN, vote, confidence) -> events queue, status mailbox, telemetry snapshot |
| httpd (`esp_http_server`) | 0 | 2 (below audio; the IDF default 5 would pre-empt the tracker) | page, `/data`, WebSocket receive, JSON building and sends |
| loop (Arduino) | 1 | 1 | `music_3d`'s draw loop, unchanged in content |

Amended after the board test: the whole tracker (~8 ms per 10 ms hop at -O2) did not fit on either core
next to WiFi (core 0 fell behind) or the LEDs (core 1: the draw loop fell to a few fps), so it runs in two
halves with no shared state (`beat_tracker.h`: `TrackerFront`, `TrackerBack`, the `FrontFrame` between
them; a gap's back-half share travels in the next frame, so the pipeline is exact at any lag). Measured
while streaming: front ~3.0 ms on core 0, back ~6.0 ms on core 1, draw ~48 fps, no gaps. The hop queue
went from 16 to 8 hops and the back stack is 4 KB, to pay for the frame queue and the second stack (with
~12 KB less heap, WiFi receive buffers exhausted it mid-stream).

Network stack tasks (lwIP, WiFi) keep their framework priorities, as in production. Hop time is the wall time
of the slower half (`step` of `TrackerFront` or of `TrackerBack`): each half has its own core and the same
10 ms per hop, so the slower one is what must stay under budget (serial prints both). Only tasks above
priority 3 and ISRs can inflate it, the same set as in production minus Sinric (which ran at priority 1).

### Data flow

```
phone mic -> AudioWorklet (22 kHz) -> page batches ~20 ms -> WebSocket binary frame (/ws?rate=22000)
  -> httpd: validate, cut 220-sample hops at stream positions -> hop queue (16 hops)
  -> front task (core 0): session fence, discontinuity if needed -> TrackerFront -> frame queue (4)
  -> back task (core 1): drop frames of a stale session, apply the gap -> TrackerBack
       -> events queue (draw loop, unchanged) + ShowStatus mailbox (draw loop, unchanged)
       -> telemetry: one-slot snapshot mailbox + a small ring of (stream position, activation, event) records
  -> draw loop (core 1): wave/calm show on the tree
  -> httpd, every ~100 ms (a FreeRTOS timer calls httpd_queue_work): read snapshot + drain ring -> JSON -> send
```

### Wire protocol (one WebSocket, `/ws?rate=22000`; a session = one WebSocket connection)

(Updated 2026-12-05 for the 22 kHz input stage, spec `2026-12-05-sample-rate-22k-design.md`: the numbers
below were 44100 Hz, 441-sample hops, 2048-sample frames and an 8-hop queue.) The handshake's query must name
the board's rate; a socket without it, or with another rate (a page left open across a reflash), is closed
with 4004 `wrong sample rate: reload the page` before any session starts, so it never takes the board.

- Page -> board, binary: `uint32 LE first_sample` (stream position of the frame's first sample, 0 at Start)
  then 1..1024 `int16 LE` mono samples at 22000 Hz (frame length 6..2052 bytes, checked from the frame header
  before reading the payload into a fixed receive buffer; anything else closes the socket with a reason).
  int16 halves the bandwidth (44 KB/s); its -96 dBFS floor is far below the -60 dBFS silence gate.
- Board -> page, text JSON about every 100 ms: `records` (per processed hop since the last message: stream end
  position, activation; plus beat events with `down`, `period`, `s`), `level`, `gain`, `gate`, `calm`,
  `stopped`, `ended`, `contrast`, `periodicity`, `strength`, `meter`, `processed` (stream end position of the
  last processed hop), the PC portal's threshold fields, and a `board` object with Goal 2's numbers and the
  telemetry ring's overflow count. Positions make gaps explicit (no "first index + array"). Field names
  follow the PC portal's reply where one exists.
- Close reasons (WebSocket close code + text): 4001 `taken over` (a newer browser connected), 4002 `bad frame`,
  4003 `stale` (see backlog limits), 4004 `wrong sample rate: reload the page`.
- `meter` needs a read-only accessor on `DownbeatVote` (one line in the shared core).

### Stream positions, loss and the board clock (`net_audio`, host-compilable)

Three times are kept apart:

1. **Stream position** (samples since Start) decides everything about the audio: hop boundaries are at
   multiples of 220 from position 0 (after a jump, samples before the next boundary are discarded), and
   **loss is counted from positions only**. When the next accepted hop starts at position `p` and the previous
   pushed hop ended at `e`, the hop carries a discontinuity of `p - e` samples (a multiple of 220): the index
   jump plus any discarded partial hop plus hops dropped from a full queue. Arrival
   times never count as loss, so a WiFi stall with intact audio gives no discontinuity.
2. **Board show time** `t_end_us` passed to `push_hop` (and so to events and the show) maps stream positions
   to the board clock: `t_end = origin + end_position * 1e6 / 22000`. `origin` is anchored at the first
   frame (arrival time minus its position) and follows the minimum observed delay: on every frame
   `origin = min(origin, arrival - position)` (never dated in the future), plus a slow upward correction of
   at most 1 ms per second when every frame of the last 2 s arrived later than its mapping (clock drift
   between phone and board; exact window rule in the plan's Global Constraints). Hops of one batched frame are spaced 10 ms apart, as captured.
3. **Arrival time** (board clock when the frame holding the hop's last sample arrived) is for transport
   diagnostics only: lateness (arrival - show time), and event age = LEDs shown - arrival of the hop that
   carried the beat (the board-side latency `music_3d` measures from DMA completion).

`music::gap_lost_samples` is not used (it reads elapsed time as loss, right for I2S, wrong here).
`discontinuity(lost, t_us)` gets the position count and the mapped time of the previous hop's end.

### Backlog limits (the show stays live; old audio is dropped, never played late)

- **Page:** before sending, if `ws.bufferedAmount` is above ~250 ms of audio, it drops its oldest unsent
  samples and the next frame's `first_sample` jumps past them (the board sees a clean gap). The page counts
  shed samples and shows them.
- **Page, suspended capture:** when the AudioContext's clock falls more than 250 ms behind the wall clock
  (context suspended, tab throttled), the page advances its stream position by the deficit, so the board sees
  a gap instead of seamless old audio. Both clocks come from `AudioContext.getOutputTimestamp()`
  (`contextTime` and `performanceTime`, sampled together), not from when a chunk's message is handled: a busy
  main thread delivers chunks late although the context never stopped. The reference re-bases whenever the
  deficit goes negative.
- **Board:** the receive handler waits up to 50 ms for room in the hop queue (back-pressure into TCP, which
  makes the page shed); after that the hop is dropped and counted in `overruns` (the tracker is behind:
  the comparable meaning to `music_3d`'s overruns, pass mark 0). Socket receive/send timeouts are 1 s, not the
  IDF default 5 s.
- **Board, stale stream:** a hop whose lateness exceeds 1 s is dropped (counted as loss); 2 s of such hops
  closes the session with `stale`.

### Sessions (one at a time, newest wins)

- Each WebSocket connection gets a session generation number. Hops carry it into the queue. On a new
  generation the httpd handler bumps a shared atomic generation; the front task, before each hop, compares the
  hop's generation with the last it served: on a change it rebuilds the front half in its reserved storage (a fresh
  tracker: the previous phone's level, AGC and DC state must not carry over; no allocation) and marks the frame
  as a new session; the back task rebuilds the back half on that frame, empties the events queue, clears the
  telemetry ring, resets the position/clock mapping, and publishes the safe status. Hops of an older generation
  are discarded by the front task, frames of one by the back task, and a frame whose session was taken over
  while it ran publishes nothing. Telemetry records carry
  the generation; the sender drops records that do not match the live session.
- The previous socket is closed with `taken over` (close frame, then `shutdown(fd, SHUT_RDWR)` on the httpd task;
  httpd's select loop then closes the session; never a queued slot close such as `httpd_sess_trigger_close`,
  which can hit a new connection that took the slot); the page then stops, shows "another browser took over" and
  does **not** reconnect until its user presses Start. Unexpected closes reconnect automatically with backoff
  (1, 2, 4 ... 30 s) as a new session; the backoff starts over only after a session's first stats message.
- Stop on the page closes the WebSocket (session over). Start opens a new one.
- Sends: the sender runs only inside httpd (queued work), owns one static send buffer (one pending send at a
  time; a tick that finds the previous send still pending is skipped and counted), and checks the session
  generation and the socket descriptor before sending; a failed send closes the session.

### Failure handling

- No hop for 500 ms: safe status (as `audio_task.cpp`); the show then fades to warm white over ~1.5 s.
- WiFi down: warm white; the page reconnects with backoff.
- Page checks before Start: `window.isSecureContext`, `navigator.mediaDevices` and `audioWorklet`. If missing
  it shows the exact fix: open `chrome://flags/#unsafely-treat-insecure-origin-as-secure`, add
  `location.origin`, relaunch Chrome.
- The page asks for a 22000 Hz `AudioContext`; another rate -> it refuses to start and says so.
- Boot allocation order: tracker back half, front half, the two consumers, hop queue, frame queue,
  telemetry buffers, receive and send buffers, back task, front task, all before `WiFi.begin`. Any failure: no server, warm white, a serial line saying what failed and the largest free
  block. httpd start failure: warm white, serial error, retry every 5 s.
- Serial: boot report (heap, largest block, partition, allocations, IP and URL), session start/end with close
  reason, and the `MUSIC_DEBUG`-style line once per second (always on in this firmware).

### Memory budget (to be measured on the board)

| Item | Bytes |
|---|---|
| Tracker back half (`TrackerBack`) / front half (`TrackerFront`), measured (22 kHz) | 50 704 / 15 584 |
| Hop queue, 16 x 472, measured (22 kHz) | 7 552 |
| Frame queue, 4 x 792, measured | 3 168 |
| Front task stack / back task stack | 8 192 / 4 096 |
| httpd task stack (JSON building runs there) | 6 144 |
| Receive buffer (one frame) + send buffer (one JSON), measured | 2 052 + 3 072 |
| Telemetry ring (~64 records) and snapshot | ~1 500 |
| httpd sockets: `max_open_sockets` 3, `lru_purge_enable` | lwIP, dynamic |

Measured at 22 kHz (2026-12-05, brightness 64, USB): free heap 93.6 KB after the server starts (65 KB at
44.1 kHz), minimum 77.3 KB during a 10 s stream. Bench (`-DTRACKER_PROFILE`): front half 1.83 ms per hop (pre
0.54, front end 1.23, vote 0.06), back half 5.09 ms (LSTM 3.07, DBN 2.02); FFT 0.57 ms. Streaming: front
~1.7 ms on core 0, back ~5.3-6.3 ms on core 1, draw 45.5 fps, 0 overruns, 0 discontinuities.

Acceptance on the board: every boot allocation succeeds, and the minimum free heap over a 10-minute session
stays at or above 20 KB (lwIP and WiFi allocate dynamically). If it does not fit, shrink in this order: hop
queue to 8, telemetry ring, httpd stack.

### The page

Derived from `spikes/music_beat/live.html`: same controls (Start/Stop, mic select), level meter, confidence
bars and mode badge, strip, spectrum, beat-probability trace, and the simulated tree. Changes: WebSocket
transport, `/data` bulb positions from `coordinates.h`, a "board" panel (Goal 2), connection state and close
reasons, the insecure-origin guidance, shed-sample count. The simulated tree is **illustrative**: it draws the
wave show from the board's events in the page's own clock and picks its own burst bulbs, so it will not match
the real tree bulb for bulb. The lag figure is labelled "board backlog seen by the browser" (capture position
minus `processed`, which includes the telemetry interval and return path and excludes the phone's input
latency). Size target: gzipped well under 20 KB of flash.

### Testing

- Host (pytest, compiled C++ like `tests/test_music_3d.py`), on the host-compilable `net_audio` core:
  - a clip fed in random-sized frames (1..1024) gives the same hops and the same beats as the clip in
    220-sample hops;
  - a frame batch of two hops gets show times 10 ms apart; a delivery stall with intact positions gives no
    discontinuity, and the show times keep their spacing;
  - a position jump with a partial hop pending gives one discontinuity equal to the next accepted hop's start
    minus the last pushed hop's end (a multiple of 441), and queue-full drops add their samples to it;
  - a new generation gives a full reset, flushes events, and discards queued hops of the old generation;
  - the origin never dates a hop after its arrival, and the drift correction is bounded;
  - oversized and malformed frames are rejected before any copy.
- Page generation: the pre-build script's output decompresses back to `portal.html` byte for byte.
- Build: `pio run -d Arduino/music_portal` succeeds; record flash use and static RAM in the plan.
- Board (owner, manual): flash, set the Chrome flag (also a smoke test that the mic and AudioWorklet open),
  play music to the phone. Record boot heap, heap after a client connects, minimum heap over 10 min (>= 20 KB),
  hop mean/max, draw p99, event age p95, overruns, shed samples, backlog; check calm on talk, warm white on
  disconnect, takeover by a second phone (no reconnect fight), reconnect after a router restart, a 2-3 s WiFi
  stall (no stale playback, show live again). These go into the music_3d plan's Task 10 notes as "portal mode"
  values, separate from the I2S numbers.

## Decided by the owner

- The audio comes from the browser's microphone, live.
- No Alexa / Sinric Pro in this firmware.
- Direct to the ESP32 first, no PC hop; Tailscale relay only if the router causes trouble.
- Android Chrome is the test device (so plain http + the Chrome flag).

## Calls made here (owner may override)

- Separate firmware directory `music_portal`, not a build flag inside `music_3d` (keeps `music_3d`'s build and
  its I2S task untouched).
- `esp_http_server` with WebSocket (one port for page and audio), httpd on core 0 below the front tracker task.
- Live over lossless: backlog beyond ~250 ms is dropped (page) and stale audio over 1 s is dropped (board).
- Loss counted from stream positions; show times mapped from positions to the board clock; arrival times for
  diagnostics only.
- int16 frames of ~20 ms (max 1024 samples); stats at ~10 Hz; hop queue 16 hops (160 ms) plus the frame queue (4).
- Newest client wins; the displaced page waits for its user.
- No resampling; refuse contexts not at 22 kHz (was 44.1 kHz before the 22 kHz input stage).
- Minimum free heap >= 20 KB over 10 minutes as the board acceptance mark.

## Left to the builder

Exact frame size, ring sizes and stack sizes within the budget, the shared-source mechanism, whether the draw
loop body is factored or copied (~15 lines), JSON building details, the page's internal structure.
