# Tree telemetry to this PC, and a dark boot until Alexa's state is known

Status: design, 2026-12-06. Firmware: `Arduino/music_layered` on `feat/music-layered`; relay: this repo.

## Why

The owner reports the tree as "very unstable". What we know (2026-12-06):

- The NVS boot log (`/log`) shows only "power on" resets: no panic, watchdog or brownout reset in 16 boots.
  The firmware never restarts itself. The owner does not think the power was cut.
- One reset followed an Alexa "off", and the tree then lit up again: at boot the firmware draws at once
  (dim, then a ramp to full) and only later, once Sinric Pro connects, applies Alexa's stored state.
- Once, the web server stopped answering while the tree kept drawing; the board had not rebooted. Its link
  was bad for a few minutes (ping 140-320 ms, 40 % loss, some HTTP requests unanswered), then fine again.
- The boot log cannot say when a boot ended (it stops saving once a phone has streamed), has no wall-clock
  times, and records nothing between boots.

We want timestamped records of restarts, mode changes and the board's health, kept on this PC (the home
server, 192.168.1.131) in two text files, so we can look at the data and then decide what to instrument
next. And the tree must not light up at boot when Alexa has it off.

## Goals

1. The board sends a status line every 10 s and an event line as things happen, over UDP, to a relay on
   this PC, which dates them and appends them to `events.txt` and `status.txt`.
2. The LEDs stay dark from power-up until the tree's on/off state is known from Sinric Pro's restore; then
   they ramp to Alexa's level. Fallbacks turn the tree on when the state cannot be had.
3. WiFi transmit power back to the default 19.5 dBm (the owner added a 220 uF capacitor across VIN-GND).

## Non-goals

- Grafana, dashboards, alerts (the owner chose plain files for now).
- Booting into a locally saved Alexa state (NVS). Revisit if the data shows the restore failing.
- The on-board NVS event log discussed earlier: replaced by this design. The existing boot log stays.
- Changes to `music_portal`'s behaviour or to master.

## Anti-goals

- Anything that disturbs the beat tracker or the draw loop: no flash writes, no blocking network calls on
  the draw path beyond a non-blocking UDP send, no TLS on the board.
- Changing how the other firmwares that share `Arduino/common/alexa.h` react to Alexa.

## Approaches

- **Chosen: board -> UDP -> relay on this PC -> two text files.** The PC dates the lines, so the board
  needs no clock; the relay notices when the board goes silent.
- Rejected: an on-board NVS event log (needs SNTP for times, flash writes while streaming, small capacity;
  cannot see its own death).
- Rejected: Grafana Cloud through the PC's Alloy (the owner dropped it for simplicity), and the board
  pushing straight to Grafana Cloud: HTTPS only, and a TLS handshake needs ~40-50 KB of heap with a ~16 KB
  contiguous block, while the board has ~55 KB free and a largest block of ~12 KB once Sinric connects.

## Design

### 1. Firmware (`Arduino/music_layered`)

**Transmit power.** `WIFI_TX_POWER` defaults to `WIFI_POWER_19_5dBm`; the flag stays (lower it again if
brownouts return). CLAUDE.md and the sketch comment are updated.

**Alexa restore window (`alexa.h`, state-only mode only).** Sinric Pro's restore is not a callback of its
own: with `restoreDeviceStates(true)` the handshake asks the server to send the stored state, which arrives
as ordinary `setPowerState` and `setBrightness` requests, separately, in an order we do not know (and not
verified on the board yet). Today a brightness request also sets power (`brightness > 0`), so a restored
"off" followed by a restored brightness of 80 would end on. So, in state-only mode:

- `alexa.h` has a restore window that starts open (before the Sinric task can deliver anything) and runs
  until 5 s after the first Sinric connect, whatever the gate has decided. While it is open, a brightness or
  adjust callback changes only the level, never the power; a power callback sets the power. Outside the
  window, behaviour is as today. Accepted cost: a real "set brightness" in those 5 s does not switch the
  tree on; a restore brightness later than 5 s after connect acts like a live command.
- `alexa.h` calls an optional observer from inside each callback (power, level, connected, disconnected)
  with the resulting state and the window flag; the sketch stamps the time there, so every callback keeps
  its own time and state even when several arrive between two frames.
- Other firmwares (not state-only) are untouched.

**LED gate.** A host-testable pure state machine (`led_gate.h`: inputs are times and the atomics above,
output a brightness cap and, once, a decision) replaces the boot brightness:

- From power-up the cap is 0. The loop keeps drawing and calling `FastLED.show()` with black frames (this
  also clears whatever the bulbs latched at power-up).
- *restored:* a power callback arrived in the window. Off: stays dark. On: ramps 0 -> Alexa's level over
  3 s (`kRampUs`). Decided at once on the power callback; a brightness that arrives after it in the window
  only changes the level the ramp heads for (it is still inside the window).
- *no_state:* Sinric connected, no power callback within 5 s: on, ramp (at a restored level if a
  brightness arrived).
- *offline:* not decided 60 s after boot (WiFi or Sinric not connected): on, ramp. Without the internet
  Alexa cannot turn the tree on, so dark would mean dark for good.
- *no_alexa:* `NO_ALEXA`, the Sinric task failed to start, or the boot allocation failed: on at once, ramp.
- After the decision the cap is `min(ramp, alexa_level())` as today, so a late "off" (after a no_state or
  offline decision) turns the tree off at once.
- `BOOT_BRIGHTNESS` and the "dim until the server is up" stage go away; the server no longer gates the
  ramp. The boot log's stages stay (`kFullBrightness` means the ramp finished).

**Telemetry agent** (`telemetry.h/.cpp`: host-testable line formatter, 10 s aggregator and event queue; the
UDP send in the sketch). Build flags `LOG_HOST` (default `"192.168.1.131"`), `LOG_PORT` (default 5140),
`NO_TELEMETRY`.

- One text line per UDP datagram, < 400 bytes: a kind letter, then `key=value` pairs separated by spaces
  (values never contain spaces; pattern names are already single words, checked by a test). Every line
  starts with `id=` (a random 32-bit boot id from `esp_random()`, which works even when NVS failed),
  `b=` (the boot log's sequence, 0 if NVS failed), `up=` (uptime, ms, 64-bit: no wrap) and `n=` (line number within the
  boot, for loss and reordering).
- *Status* (`s`, every 10 s), aggregated over all 10 one-second stats ticks, not sampled from the last:
  current RSSI and transmit power; minimum free heap, overall minimum free heap and minimum largest free
  block over the 10 s; Sinric connected; Alexa power and level; LED cap; phone audio live; music on; tempo;
  current pattern; minimum and mean fps, and maximum frame time over the 10 s; hop overruns summed, maximum
  queue peak; bursts summed; events dropped and UDP sends failed since the last status.
- *Events* (`e`, `ev=` name plus fields):
  - `boot`: reset reason, and the previous boot's record from the boot log (furthest stage, last saved uptime);
  - `led`: the gate's decision (`restored` on/off, `no_state`, `offline`, `no_alexa`), the level, and the
    callback timings (ms after Sinric connected for power and brightness, `-` if none);
  - `alexa`: power and level after each callback, and whether it came inside the restore window;
  - `sinric`: connected / disconnected;
  - `wifi`: connected (RSSI, channel) / disconnected (the IDF disconnect reason code, from `WiFi.onEvent`);
  - `server`: up / start failed (`portal_begin()` returns only a bool; its error stays on serial);
  - `audio`: live / idle, from the sketch's existing `audio_live` (chunks arriving), with the session
    generation. Socket open, close and takeover are not observable from the sketch without changing the
    shared portal code, so they are left out;
  - `music`: started / stopped (the song detector);
  - `pattern`: name, on each playlist change.
- Events are queued from any task (FreeRTOS queue of fixed structs, depth 32, drop-oldest, counted) and
  sent from the loop task once per second while WiFi is up. Events from while WiFi was down go out after
  it reconnects; their `up` dates them. Sending uses lwIP's non-blocking UDP (`WiFiUDP`); a failed send is
  counted, never retried. The destination must be a numeric address (no DNS), parsed once; one socket is
  created once WiFi is up and kept; at most 3 lines (events and status) go out per
  second, since lwIP holds only 3 packets while it looks up the PC's address and refuses the rest (found on the
  board, 2026-12-06: events 4-6 of every boot were lost at 8 a second); the status line reports the longest
  time the sends took in any second (`sendms`).

### 2. Relay (`src/xmas_lights/board_relay.py`, this repo)

- Listens on UDP 0.0.0.0:5140. Stdlib only.
- Boot identity is `id`. Dating: per boot, `offset = min(arrival - up)` over **status lines only** (they
  are built at send time, so their only delay is the network; events may have waited in the queue).
  A line's time is `offset + up`. Reordered or duplicate lines (`n` already seen) are handled by `id` and
  `n`, never by `up` going backwards.
- Until a boot has its first status line, its lines are held (at most 15 s, longer than one status
  period), then written in `n` order. If no status line comes in 15 s, they are written dated by arrival
  and marked `~` (time approximate). The same applies after a relay restart.
- Files in `~/.local/share/xmas-lights/board-log/` (next to the portal recordings): `events.txt` and
  `status.txt`. Each line: `YYYY-MM-DD HH:MM:SS.mmm` local time of the line, then the board's text.
  Lines are appended in write order; times can step back slightly when a backlog arrives. Status grows by
  ~2-3 MB a day; no rotation (revisit if it matters).
- The relay adds its own lines to `events.txt`: `relay start`, `silent` when nothing has arrived for 30 s
  (with the last line's time and boot), `heard` when lines resume (gap length, same boot or a new one).
- Malformed datagrams (bad UTF-8, out-of-range numbers, missing `id`/`up`/`n`) are counted (in the relay's own periodic line) and skipped.
- Runs as a systemd user service (`xmas-board-relay.service`; the owner's user lingers, so it survives
  reboots), controlled by `just board-relay install|up|down|status|tail`.

### Owner's one-time steps

1. `sudo ufw allow from 192.168.1.0/24 to any port 5140 proto udp`.
2. Optional: a DHCP reservation for 192.168.1.131 on the router (otherwise the board's lines go nowhere if
   this PC's address changes).

## Testing

- Host tests (C++ compiled on the PC, as the existing ones):
  - the line formatter (keys, length under 400 bytes, no spaces in values, pattern names);
  - the 10 s aggregator (a heap dip or a frame stall in second 3 shows in the status line);
  - the event queue (drop-oldest, count);
  - the LED gate on every path, including both callback orders (power then brightness, brightness then
    power), "off" with a nonzero restored brightness, brightness only, no callback, late "off" after
    no_state, and the 60 s offline fallback;
  - `alexa.h`'s restore window: inside it brightness never changes power; outside, today's behaviour.
- Relay tests: datagrams in -> file lines with correct times; an old `boot` event received first, then a
  fresh status, is dated from the status; queued events dated by `up`; reordered and duplicate lines;
  a new boot id starts a new offset; relay restart mid-boot; `silent` / `heard`; malformed input skipped.
- Board check (owner): Alexa off, reset the board: stays dark, `led restored off` in `events.txt`, and the
  callback timings show what the server sends; Alexa on: ramps up. Router off: tree on after 60 s,
  `led offline`. A day of data in the files.

## Left to the builder

The exact keys and their order, the relay's module structure, and the `just` recipe details.
