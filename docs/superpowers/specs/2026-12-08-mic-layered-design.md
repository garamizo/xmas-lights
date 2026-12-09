# music_layered with the tree microphone

Date: 2026-12-08. Branch `feat/mic-layered` (from master 5ea26f9, which has the mic bring-up). Size: a project.

## Why

The INMP441 microphone is now installed on the tree and works (`music_3d` ran on the tree; the only fix
needed was Sinric Pro without TLS, merged with the mic bring-up). `music_layered` is the firmware the tree
runs: the layered playlist, Alexa, the dark boot and telemetry, with beat explosions from audio a phone
streams over WiFi. The owner wants the tree's own microphone to be that audio source, so the tree reacts to
music in the room with no phone involved. The page the board serves stays, as a monitor of what the board
hears. The telemetry to the PC and the boot log stay, with the microphone's diagnostics added.

## Goals

1. `music_layered` takes its audio from the I2S microphone (pins from `common/mic_pins.h`: SCK 14, WS 27,
   SD 4), always on from boot; the phone streaming path is removed from this firmware.
2. The tracker keeps its two-core split: front half on core 0, back half on core 1, as today.
3. The board's page becomes a monitor (owner's choice A): what the mic hears, the tracker's state, the show's
   state and the board's health, live. It loads reliably (today the page's body never arrives, see "The page
   fix").
4. Telemetry and the serial stats line report the microphone (capture up, level, gain, drops, restarts,
   init failures) and the tracker's per-half timing; the boot log keeps working.
5. Free heap after boot at least today's (~53 KB with Sinric connected, largest block ~8 KB); the estimate
   below says about the same, a little more.

## Non-goals

- No phone audio in `music_layered` (not even as a fallback; owner's choice A). `music_portal` keeps phone
  streaming, unchanged.
- No change to `music_portal`'s sources, the tracker (`beat_tracker.*`), the show, the song detector, Alexa,
  the dark boot or the LED driver settings.
- No change to `music_3d`'s behavior (its capture code moves into a shared file; see below).
- The page shows no tree preview and no spectrum: both were computed in the browser from the phone's mic.
- No OTA, no TLS, no new PC-side tools (the board relay takes the new fields as they are).

## Anti-goals (a failure even if it works)

- `music_3d`, which works on the tree today, breaks or changes behavior.
- Free heap ends below today's: WiFi reception starved near ~45-50 KB before.
- The tracker stops keeping up (hop time over 10 ms on either core, drops every second).

## Approaches

1. A new capture task feeds `net_audio`'s hop queue, as the WebSocket did; `net_audio` unchanged. Least new
   code, but the DMA buffers (7 KB) and a task stack (~4 KB) arrive while the hop queue (7.4 KB) stays: free
   heap ~4 KB below today's.
2. **Chosen (owner):** the front-half task reads the mic itself. A new `mic_audio.cpp` in `music_layered`
   replaces `net_audio.cpp` there: no hop queue, no extra task, free heap about today's (see "Heap
   estimate"). Costs ~150 lines like `net_audio.cpp`'s task code.
3. `music_3d`'s audio task as is (whole tracker on core 0). Rejected: core 0 next to WiFi had no room for the
   whole tracker; that is why the portal split it.

## Design

### Audio path

```
INMP441 -> I2S DMA (8 x 220 frames) -> MicCapture (music_3d/mic_capture.*, shared)
        -> front task, core 0: MicHop -> portal::Hop (mic_hops.h) -> portal::FrontConsumer -> frame queue
        -> back task, core 1: portal::BackConsumer -> beat events, ShowStatus, snapshot, records (as today)
```

**Shared capture: `Arduino/music_3d/mic_capture.h/.cpp`** (board-only), moved out of `audio_task.cpp` with
its behavior unchanged: the IDF standard-mode channel (22 kHz, 32-bit slots, mono left or `MIC_SLOT_RIGHT`,
8 DMA buffers of one hop, SD pull-down), the IRAM receive and overflow callbacks into the `SampleClock`, the
`HopAssembler`, `MUSIC_FAKE_I2S_FAIL`, init retry every 5 s, "unavailable" after 500 ms without a hop and
channel re-creation after 2 s. Its interface is a class (one instance per firmware; the ISR state stays
file-static) whose step call blocks at most 50 ms and returns either "no hop yet" or one hop: the 220 raw
32-bit samples, the hop's capture end time, whether a gap precedes it and the samples counted lost, and
whether the read waited on DMA (for the overload rule). It also exposes: capturing (a hop within 500 ms),
DMA overruns, coalesced (missed) buffers, init failures, channel re-creations and the last init error (step
and `esp_err_t`). The exact signatures are the builder's call; `music_3d/audio_task.cpp` keeps its tracker,
events, stats and overload yield and calls the class for capture. `music_layered` compiles it through a
one-line wrapper `mic_capture.cpp`, like its other wrappers.

The capture's lifecycle is split so the host can test it: a host-compilable state machine
(`music_3d/mic_capture_core.h`: hop assembly, gap bookkeeping, the 500 ms / 2 s / 5 s timers, init retry,
error handling, the "waited" flag) runs over a small driver interface (start, stop, read with timeout, now);
`mic_capture.cpp` is the board driver (the IDF calls and the ISR) plus the glue. Host tests drive the state
machine with a scripted driver (see Tests), and both firmwares run the same state machine, so `music_3d`'s
capture behavior is pinned by tests rather than by a reflash alone.

**Core affinity.** `SampleClock` assumes the I2S interrupt runs on the reading task's core (the ISR moves the
drop count before it publishes the stamp pair; `sample_clock.h`), and the IDF allocates the interrupt on the
core that initializes the channel. So every init and re-creation happens in the reading task: the front task
on core 0 in `music_layered`, the audio task on core 0 in `music_3d` (as today). `music_layered` still wants
the DMA buffers allocated before WiFi fragments the heap: `mic_audio_begin()` starts the front task during
the boot allocations and waits (up to 1 s) for the front task's first init attempt to report back before
setup goes on to WiFi. A failed first attempt is not fatal (the task retries every 5 s).

**Hop conversion: `Arduino/music_layered/mic_hops.h`** (host-compilable): turns capture hops into
`portal::Hop` so the tested `FrontConsumer`/`BackConsumer` run unchanged. `gen` is always 1 (one session,
forever). `end_pos` advances by `lost + 220` per hop (uint32, wraps after ~54 h; nothing compares positions
across a wrap except the page's trace, which glitches once). `lost` comes from
`music::gap_lost_samples(prev_end_us, t_end_us, counted)` when the capture reports a gap (so a stalled clock
or a re-created channel still advances the tracker's frame counter by real time), else 0. Samples become
int16 as `raw >> 16` (the INMP441's 24 bits sit left-justified in the slot): the same full scale as
`music_3d`'s `(raw >> 8) / 2^23` float, so levels in dBFS match; the int16 floor (~-96 dBFS) is far below
the silence gate (-60). `t_end_us` is the capture time, and `arrival_us` is that same capture time (not the
time the task read the hop): event age = LEDs shown minus the capture of the hop that carried the beat, so
audio that waited in DMA counts, and the age statistic is the mic-to-light latency.

**`Arduino/music_layered/mic_audio.h/.cpp`** replaces `net_audio` in this firmware, with the same shape:
- `mic_audio_reserve()`: the tracker's back half, then front half, the two consumers, the frame queue (4),
  the telemetry queue (64), the snapshot mailbox, recorded as boot allocations (as today, first in setup).
- `mic_audio_begin(events, status)`: sets the live generation to 1, publishes the safe status, starts the
  back task (core 1, priority 3, 4096 B) and the front task (core 0, priority 3, 8192 B), then waits up to
  1 s for the front task's first I2S init (see "Core affinity"); the result is recorded as a boot
  allocation ("mic first I2S init (DMA buffers)": FAILED for any failed or late first init), and a failure
  is not fatal.
- Front task: steps the capture; on a hop: convert, `FrontConsumer::consume`, send the frame (blocking, as
  today). On "no hop" past 500 ms: publish the safe status (the show settles to the warm glow). Overload
  rule from `music_3d`: after 4 hops in a row without a waiting read, or after a counted drop, sleep one
  tick so core 0's IDLE task feeds the watchdog.
- Back task: `net_audio.cpp`'s back task (events, status, snapshot, records, counters), minus the session
  takeover branch, which never fires with one generation (kept harmlessly or removed: builder's call).
- `mic_audio_snapshot()`, `mic_audio_drain()`, `mic_audio_board_stats()` as their `net_audio_*` twins;
  `mic_audio_stats()` returns the capture counters above plus front/back mean hop times.
- `PortalEvent`, `BootAlloc`, `boot_alloc_record`/`boot_allocs` and the queue depths move to `mic_audio.h`
  (`net_audio.h` is no longer included).

`music_layered` stops compiling `net_audio.cpp` and `portal_server.cpp` (their wrappers are deleted); it
keeps `portal_core.cpp` (consumers, stats JSON, boot brightness), `boot_log.cpp` and `beat_tracker.cpp`.
New flags in this firmware: `-DMIC_SCK/WS/SD`, `-DMIC_SLOT_RIGHT`, `-DMIC_GAIN_DB` (unset = AGC),
`-DMUSIC_FAKE_I2S_FAIL=N`; `-DSILENCE_DBFS` stays.

`audio_live` (the song detector's input) keeps its rule (`audio_live_step`): live while hops are processed.
With the mic that is "capture up", silence included; the silence gate, not liveness, tells music from quiet.

### Heap estimate

Removed: the hop queue (16 x 472 B = 7552 B) and the server's receive buffer (2052 B). Added: 8 DMA
buffers (8 x 880 B = 7040 B, plus driver overhead). The portal's 3 KB send buffer and the monitor's cancel.
Net about +2.5 KB of heap before the driver's own overhead and a fourth socket's buffers while it is open;
static RAM roughly cancels (the stream assembler goes, the capture state and one raw hop come). Expect about
today's free heap, not a gain. The board check measures free heap and the largest free block with Sinric
connected and two viewers open; below 53 KB free or 8 KB largest is a finding to report to the owner (no
lever is pre-chosen: the owner picks, as for the earlier heap decisions).

### Web server and page

**`Arduino/music_layered/monitor_server.h/.cpp`** (esp_http_server, the portal's task settings: priority
2, core 0, 6144 B stack, LRU purge; 4 sockets instead of 3, so two viewers leave room for a page load and
its extra connection; lwIP allows 16):
- `GET /`: the monitor page (gzip), **sent in 1 KB chunks** (see "The page fix").
- `GET /data`: unchanged from the portal (bulb positions, chunked).
- `GET /log`: the boot log, unchanged.
- `/ws`: a WebSocket for viewers. Up to 2 at once (a phone and a PC); a third is refused with close 1013
  (try again later). Every 100 ms the board sends each viewer one text frame: `portal::stats_json(...)` with a
  `"layered"` object spliced in before the final `}`. The telemetry records are drained once per send and the
  same JSON goes to every viewer. Binary or text frames from a viewer are ignored; the page sends a short
  text keepalive every 5 s, because esp_http_server's LRU purge only counts received data as use, so a
  silent viewer would always be the first socket purged. Any query string is
  accepted (a portal page left open across the reflash connects with `?rate=22000`; it then shows nothing
  useful, which is fine).
- `"layered"` fields, set once a second by the loop (under a lock, like `portal_set_draw_stats`):
  `pattern`, `music` (0/1), `live` (0/1), `bpm` (song tempo), `bursts` (total), `power`, `level` (Alexa),
  `bright` (FastLED brightness now), `led` (the gate's why, or `-` before it decides), `sinric` (0/1), and
  `mic`: `{capturing, overruns, missed, init_failures, restarts, front_ms, back_ms, err}` (`err`: the last
  init error's text, or `""`).

**The page fix.** Today on the tree, `GET /` sends its headers and then nothing: the 11.4 KB body in one
`httpd_resp_send` never enters lwIP's send buffer (the connection closes cleanly at ~2 s with 0 body bytes,
every time), while `/data` (5 KB in 512 B chunks) and `/log` (947 B) arrive whole. The likely cause is lwIP
refusing the large write for lack of buffers (ERR_MEM, retried only on its ~1 s poll) until the server's
1 s send timeout. Sending the page in 1 KB chunks (`httpd_resp_send_chunk`) avoids the large write; the
board check confirms it (10 loads in a row). If chunks still fail, the next lever is a longer
`send_wait_timeout`, and the cause is not yet understood: say so rather than guess further.

**`Arduino/music_layered/monitor.html`** (new; gzipped by `music_layered/gen_page.py` into a generated,
gitignored `music_layered/monitor_page.h`, using `music_portal/gen_page.py`'s `generate()` as today; the
pre-script no longer regenerates `music_portal/portal_page.h`). Plain http, no secure context needed (no
microphone in the browser). It connects to `/ws`, reconnects with backoff, and shows:
- connection state and the board's uptime;
- the mic: level meter (dBFS, with the silence gate's threshold), gain, capturing, and the mic counters;
- the tracker: the three beat meters (contrast, regularity, strength) with the calm thresholds from `th`,
  the mode (gate / calm / stopped / tracking), the meter, tempo, and the activation trace with beat and
  downbeat markers (from `acts` and `events`);
- the show: pattern, music on/off, song tempo, bursts, Alexa power and level, brightness, LED gate;
- the board panel (the portal's `board` fields: hop times, heap, stack, fps, draw times, RSSI, ...) and a
  link to `/log`.
Removed relative to `portal.html`: the Start button, the device selector, the insecure-origin help, the
rate check, audio capture and encoding, the browser spectrum and the tree preview. The page's pure logic
(JSON to display values, reconnect policy, mode name) sits in a script block the node tests load, as
`portal.html`'s `stream-logic` does.

### Diagnostics

- **Serial stats line** (once a second): today's fields, with the stream fields (`gen`, `pos`) replaced by
  the mic's: `mic <capturing> overruns <n> missed <n> init_fail <n> restarts <n>`; the hop times keep their
  front/back split.
- **Telemetry status line** (every 10 s): `over` becomes the mic's dropped DMA buffers in the window
  (overruns + missed, delta), `qpeak` the frame queue's peak; new fields `mic=<0/1> lvl=<dBFS> gain=<dB>
  disc=<delta> front=<ms> back=<ms> age=<ms>` (the 10 s means of each half; `age`: the window's worst
  one-second p95 of mic-to-light event age). The line must stay under `tele::kMaxLine` (400 B) with every
  field at its widest; a host test checks that.
- **Telemetry events**: new `ev=mic ok=1` on the first successful init and after each re-creation;
  `ev=mic ok=0 step=<short step id> err=<esp_err_t number>` on an init failure: once per distinct (step, error)
  until the next successful init, which resets the dedupe (the count of attempts is in the `init_fail`
  counter); `ev=mic restart=1` when the channel is re-created after 2 s without audio.
  `ev=audio live=<0/1>` stays (now: mic hops flowing), with `gen` always 1.
- **Boot log**: the stages only move forward and `streaming` (music_portal's enum, its `/log` text
  unchanged) is the last, so it must not be marked at the first mic hop (that would happen before WiFi and
  hide every later stage). It is marked only once the server is up, the boot has reached `full_brightness` and the
  tracker has processed a mic hop (the offline LED gate can reach full brightness without WiFi): "the whole firmware came up, audio included". A boot whose mic never works stops at
  `full_brightness`; the mic's own state is in telemetry and on the page. The saves continue at each stage
  and once a minute for the first 10 minutes whether or not audio runs (today they stop once a phone
  streams): with the mic, audio runs from boot, so the old rule would leave every boot's uptime at a few
  seconds. A flash write stalls both cores' cache for a few to tens of ms; the 8 DMA buffers (80 ms) absorb
  it, and a longer stall shows as a counted discontinuity, not a crash.
- The serial boot report prints the mic pins, slot and gain mode, as `music_3d` does.

### Tests

Host tests (pytest; C++ drivers compiled on the PC):
- `mic_capture_core.h` with a scripted driver: a hop from partial reads; a read timeout and an immediate
  error (partial hop discarded, gap marked, a tick's sleep after an immediate error); a counted DMA drop
  (gap, lost samples); 500 ms without a hop (unavailable reported once); 2 s without a hop (stop, then a
  re-init no sooner than 5 s after the last attempt); a failing re-init retried every 5 s, then recovery
  (gap across it from capture times); `MUSIC_FAKE_I2S_FAIL`-style injected failures; the "waited" flag that
  drives the overload yield. These pin the behavior `music_3d`'s loop has today.
- `mic_hops.h`: int16 conversion (full scale, negative, 24-bit LSBs dropped), `end_pos` and `lost` across a
  gap, a re-created channel (gap from capture times larger than the counted loss), the wrap of `end_pos`.
- The stats JSON splice: valid JSON with every field, at the widest values; refuses (empty) rather than
  truncates when the buffer is too small.
- Telemetry: the new status fields, the worst-case length under 400 B, the `mic` events' formats and the
  init-failure dedupe (reset by a success).
- Boot stage: `streaming` is marked only after `full_brightness` and a processed mic hop, in either order
  (mic first, WiFi late; WiFi first, mic late; mic never).
- Page (node): the logic block's display mapping, reconnect policy and mode names; the page has no
  `getUserMedia`, no `AudioWorklet` and connects to `/ws` without a rate.
- Source guards in `tests/test_music_layered.py`: no `net_audio.cpp`/`portal_server.cpp` wrappers; the
  page is sent with `httpd_resp_send_chunk` in chunks <= 1 KB; mic pins come from `common/mic_pins.h`.
- `music_3d`: its existing host tests pass; both firmwares and the `music_layered` flag variants
  (`-DNO_TELEMETRY`, `-DNO_ALEXA`, `-DMIC_GAIN_DB=20`, `-DMIC_SLOT_RIGHT`) build.

Board checks (added to `docs/music_layered_board_test.md`; the owner runs them on the tree):
1. Boot: the boot report lists the allocations (`mic first I2S init (DMA buffers)` among them), mic pins 14/27/4, "I2S
   capture started"; `/log` shows this boot reaching `streaming` once the LEDs are at full brightness.
2. Music near the tree: explosions on the beat, the pattern holds per song; `status.txt` shows `mic=1`,
   `over=0`, `front`/`back` under 10 ms, `age` under 100 ms (8 DMA buffers bound the backlog at 80 ms).
3. Silence: no explosions, the playlist rotates every 30 s.
4. The page from a phone and a PC at once: loads 10 times in a row, both stay connected for 5 minutes,
   meters move with the music; with both open and Sinric connected, free heap >= 53 KB and largest block
   >= 8 KB (`status.txt`: `heap`, `big`).
5. Mic data wire (SD) unplugged: the I2S clock runs on and the pull-down reads zeros, so this checks the
   silent path (level ~-120 dBFS, no beats, the tree keeps playing), not a re-creation (the host tests
   cover that). `-DMUSIC_FAKE_I2S_FAIL=2`: one `ev=mic ok=0` line (the two failures are the same), then
   `ok=1`; the serial line shows `init_fail 2`.
6. One reflash of `music_3d` on the tree: it still reacts to music as before.

## Docs

`CLAUDE.md` (the `music_layered` entry: mic instead of phone streaming, the monitor page and server, new
flags and fields; `music_3d`: the shared `mic_capture.*`), `README.md` (music_layered usage), the board
checklist above.

## Left to the builder

Exact class and function signatures of `MicCapture` and `mic_audio`; whether the back task keeps the
takeover branch; the page's layout and styling (keep `portal.html`'s look); file split of the page's
logic block; how the "layered" fields are passed (a struct under a spinlock is expected).
