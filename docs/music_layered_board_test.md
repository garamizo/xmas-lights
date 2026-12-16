# music_layered: board test checklist

The owner's run on the tree (its own supply, brightness 64, the INMP441 mic wired as in `Arduino/common/mic_pins.h`: SCK 14, WS 27,
SD 4, L/R to GND). Pass marks come from the spec (`docs/superpowers/specs/2026-12-08-mic-layered-design.md`,
Tests > Board checks; the older song and flicker rules are from `2026-12-05-music-layered-design.md`). Write the
numbers in the results table at the end. No phone is needed: the monitor page is only for watching.

## Before you start

- `Arduino/common/credentials.h` filled in (WiFi and the Sinric Pro keys).
- Flash: `just lights-music-layered <port> [-D flags]` (`just pio` lists the flags).
- Serial monitor with timestamps (the song test needs them):
  `pio device monitor -d Arduino/music_layered -p <port> -f time` (115200 baud). Leave it running and save the
  output (`... | tee run.log`) for each step.
- `just board-relay tail` on the home PC (the firewall rule in [firmware.md](firmware.md#board-telemetry) first): `status.txt` and `events.txt`.
- The once-per-second stats line. These fields matter here:
  `audio: mic <0/1> overruns <n> missed <n> init_fail <n> restarts <n>, hop <mean>/<max> ms (mean/max; front .. core 0,
  back .. core 1) ... level <dBFS>, gain <dB> ... disc <n>` | `draw: <fps> fps, p99 <ms>, max <ms>, age p95 <ms>` |
  `sinric <0/1> stack_free <B>` | `heap <free> min <lowest since boot> largest <block>` |
  `music <0/1> live <0/1> tempo <bpm>` | `bursts <total> (+<this second>, max str <strongest this second>)`.
- Telemetry status line (every 10 s) mic fields: `mic=<0/1> lvl=<dBFS> gain=<dB> disc=<delta> front=<ms> back=<ms>
  age=<ms>` (`front`/`back`: means over the seconds of the 10 that saw hops, 0 if none did); also `over`, `heap`, `big`.
- The monitor page's top line: `live` while data arrives, `stalled: no data for <n> s` after 2 s without a message
  on an open connection, `disconnected; retrying ...` once it closes.
- Patterns by index (for `FORCE_PAIR`): 0 stripes, 1 windmill, 2 fireworks, 3 spiral, 4 rings, 5 splash,
  6 rays, 7 candycane, 8 fire, 9 clouds, 10 snow, 11 fill.

## M. Microphone checks (the spec's six)

**M1. Boot.** Default build. Serial: every `boot allocation ... ok` (`mic first I2S init (DMA buffers)` among them),
`music_layered: mic: SCK 14 WS 27 SD 4, left slot, gain AGC` (`fixed <n> dB` with `-DMIC_GAIN_DB`; `right slot`
with `-DMIC_SLOT_RIGHT`), and the capture's own line `music: I2S capture started (SCK 14, WS 27, SD 4, left slot)`.
Open `http://<ip>/log`: this boot reaches `streaming` once the LEDs are at full brightness (`streaming` needs the
server up, full brightness and a processed mic hop; the log also saves once a minute for the first 10 minutes).
Pass: all of that; `status.txt` has `mic=1` and `events.txt` has `ev=mic ok=1`.

**M2. Music near the tree.** Explosions on the beat, the pattern holds per song. `status.txt`: `mic=1`, `over=0`,
`front` and `back` under 10 ms, `age` under 100 ms (8 DMA buffers bound the backlog at 80 ms).

**M3. Silence.** No explosions (`bursts` total unchanged), the playlist rotates every 30 s.

**M4. The page, two viewers.** Open `http://<ip>/` on a phone and a PC at once. Reload it 10 times in a row (each
load shows the page; a failed load is a fail, and say so rather than guess the cause). Both stay connected for 5
minutes (serial: `music_layered: viewer connected (1 of 2)`, `(2 of 2)`, no `viewer send failed`); meters move with
the music. A third browser is refused with close 1013 (serial `a third viewer refused (1013)`; the page says to try
again later). With both open and Sinric connected: free heap >= 53 KB and largest block >= 8 KB (`status.txt`:
`heap`, `big`).

**M5. Mic failure paths.**
1. Unplug the data wire (SD): the I2S clock runs on and the pull-down reads zeros, so this is the silent path, not a
   re-creation: level about -120 dBFS, no beats, the tree keeps playing. Replug.
2. Flash `-DMUSIC_FAKE_I2S_FAIL=2`: serial `music: I2S init failed: injected (MUSIC_FAKE_I2S_FAIL); retry in 5 s`
   twice, then `music: I2S capture started (...)`; one `ev=mic ok=0 step=fake err=0` line (the two failures are the
   same, so one event), then `ev=mic ok=1`; the stats line shows `init_fail 2`. Expected in this build: the boot
   report prints `boot allocation mic first I2S init (DMA buffers), 7040 bytes: FAILED` (the record is the first
   init's result, and the injected failure is that init; the heap is fine), and the boot still goes on to WiFi.

## 1. Heap gate (first: nothing else counts if it fails)

Default build: `just lights-music-layered <port>`.

1. Boot. Check: every `boot allocation ... ok`; the tree stays dark until the LED gate decides (`ev=led why=...`:
   `restored` when Sinric Pro sends the stored power state, `no_state` 5 s after connecting without one, `offline`
   60 s after boot, `no_alexa` at once without Alexa, e.g. `-DNO_ALEXA`). When on, it ramps up over 3 s.
   The playlist runs with no viewer connected. Record the boot line `free heap ... largest block`.
2. Record `heap` and `largest` from the first stats line after `server up`, and again from the first line
   with `sinric 1`.
3. Play music near the tree for 10 minutes, with the page open on a phone and a PC. During the run:
   - turn the home router's WiFi off for 30 s, then on (Sinric must reconnect: `sinric 0` then `sinric 1`);
   - give a few Alexa commands (on, off, a level).
4. At the end record: the last line's `min` (lowest free heap since boot), the lowest `largest` you saw,
   `stack_free` (Sinric task stack high-water mark), and the worst `fps` and `p99` of the run (step 2 uses
   them too). Open `http://<ip>/log` and record the boot list.

Pass: with Sinric connected and both viewers open, free heap >= 53 KB and lowest `largest` >= 8 KB (`status.txt`
`heap`/`big`, as M4; the spec's "Heap estimate"), the page's stats kept arriving (no `stalled` label over a few
seconds, apart from the router-off 30 s), no new reset in `/log`. Record the run's `min` too.

Sinric stack: set the `SINRIC_STACK` default in `music_layered.ino` to `8192 - stack_free + 2048` (the need plus
2 KB), rounded up to 256.

If it fails: record the numbers, flash `-DNO_ALEXA` and repeat (tells a Sinric problem from the rest), then stop
and report to the owner: no lever is pre-chosen (spec "Heap estimate"); the owner picks, as for the earlier heap
decisions.

## 2. Draw rate with music

From the 10-minute run of step 1.

Pass: `fps` >= 30 and `p99` <= 50 ms in every stats line of the run.

## 3. Draw profile and the slowest crossfade pair

1. Flash `just lights-music-layered <port> -DDRAW_PROFILE`. At boot (before WiFi) it prints `profile:` lines:
   each pattern's draw, every ordered crossfade pair, `bursts x3`, `compose (glow + star)`, then
   `profile: slowest pair A -> B ...` with an estimate of the full frame (132 pairs x 50 frames: expect a
   minute or two with the tree dark). Save all of them. It then runs normally.
2. Flash `just lights-music-layered <port> -DFORCE_PAIR=A,B` with A and B from the slowest pair. The playlist
   alternates those two, crossfading every 30 s, also while music plays. Play music near the tree for 3 minutes (6
   crossfades) so explosions are on screen (`bursts (+N)` > 0 most seconds).

Pass: `fps` >= 30 in every stats line of the 3 minutes (the crossfade seconds included).

(`FORCE_PAIR` builds leave the other patterns out, so their heap numbers are not comparable with step 1.)

## 4. Event age and audio health

From the 10-minute run of step 1 and check M2.

Pass: `age p95` (stats line) under 100 ms, `overruns` and `missed` 0 and `disc` not growing in steady state.

## 5. Alexa

Default build, music playing.

1. "Alexa, turn on / off <device>", "set <device> to 30 %", "brighten <device>" (the Sinric Pro device
   name). Each acts within a few seconds; the music reaction and the page keep running.
2. Dark boot. Run `just board-relay tail` on the home PC (the firewall rule in [firmware.md](firmware.md#board-telemetry) first).
   - Alexa on at 100 %, reset the board: dark, then a 3 s ramp; `events.txt` has `ev=led why=restored power=1`.
   - Turn the tree off. Wait for `ev=power op=save power=0`. Reset the board and verify
     `ev=power op=load power=0` and `ev=led why=restored power=0`. The tree stays dark.
   - Reset with WiFi unavailable. A saved OFF should stay dark past 60 s. Restore WiFi and check for
     `ev=led why=offline power=0`. Repeat with a saved ON and expect a ramp after 60 s.
3. With the tree off, let Sinric reconnect twice without resetting the board. Check for `ev=sinric link=0`
   followed by `link=1` with the same boot number. For the first 5 s, a restored brightness logs
   `cmd=level` and an incoming ON logs `cmd=blocked_on`. Both should have `win=1` and `power=0` in the log
   and neither should light the LEDs. After 5 s, set brightness to 50 %. Expect the LEDs to turn on and
   one `ev=power op=save power=1`. Changing to 60 % should produce no further save.

Pass if OFF survives restarts and reconnects, and live commands work after the restore interval.

## 6. Flicker (pass/fail), then music

Default build.

1. Quiet room (no music, normal room noise), the music off, 2 minutes. Watch the tree and the stats.
   Pass: `bursts <total>` does not change over the 2 minutes (every line `+0`), and the tree looks the same as
   the playlist alone (no flashes, no dimming).
2. If it fails: note the `max str` values of the lines with `+N` > 0. Rebuild with
   `-DMIN_BURST_STRENGTH=X`, X a little above the largest of them (e.g. + 0.05), and repeat 6.1.
3. Then play music: explosions on the beats within a few seconds (`music 1`, `bursts (+N)` > 0).

Record: pass/fail, the `max str` values seen, the `MIN_BURST_STRENGTH` used (if any).

## 7. Song changes

Default build (with the `MIN_BURST_STRENGTH` from step 6, if one was needed).

Playlist of 5 songs, each at least 30 s, played from another device near the tree: pauses of at least 3 s
between most songs, and one pair crossfaded with no pause at clearly different tempi (both at least 70 bpm).
Note the wall time of each song boundary (start of each pause, end of each pause, the crossfade).

A switch is a `song: change <gap|tempo|cap> after <s> s, tempo <old> -> <new> bpm` line (timestamped by the
monitor); the tree's crossfade starts then. `after` is how long the outgoing pattern was on screen (it may
predate the song); a tempo the detector does not know prints `-` (the new tempo of a gap or cap switch is
always `-`). A `cap` switch comes at most 4 min after the pattern came on screen, whatever the music does
(no pattern stays longer); it is not a song boundary and counts as neither a hit nor a miss below.

Pass:
- every boundary with a pause of 3 s or more switches during the pause or within 1 s after it;
- the crossfaded pair switches within 15 s of the new song;
- boundaries within 20 s of the previous switch are exempt;
- at most one switch inside a song over the whole run.

Record: each boundary's time, each switch line, and which rule each one meets.

## 8. WiFi drop mid-song

Music playing (any song, at least 20 s since the last switch). Turn the home router's WiFi off for a few
seconds, then on. The mic does not depend on WiFi.

Pass: no `song: change` line from it; `live 1` and `music 1` throughout (the stats line keeps coming on serial; the
page and telemetry reconnect when WiFi returns).

## 9. Telemetry

A day with the relay running (`just board-relay status`: active). `status.txt` has a line every 10 s while the
board is up; `events.txt` has its boots, Alexa commands, WiFi drops, microphone init failures and restarts, music and patterns.
`sendms` in the status lines stays under a few ms (sending never stalls the draw loop).

## Results

| item | value |
|---|---|
| boot: free heap / largest block | |
| after server up: heap / largest | |
| after Sinric connects: heap / largest | |
| 10-min run: min free heap / lowest largest | |
| Sinric stack_free (high-water) -> new `SINRIC_STACK` | |
| 10-min run: worst fps / worst p99 | |
| `/log` resets | |
| profile: slowest pair, mean / max ms, estimated frame | |
| `FORCE_PAIR` run: worst fps | |
| age p95, `age=` in status.txt | |
| overruns, missed, disc | |
| M1 boot lines, `streaming` in `/log` | |
| M4 page loads (of 10), viewers, heap / big with two viewers | |
| M5 SD unplugged level, FAKE_I2S_FAIL events | |
| Alexa commands, boot ramp | |
| flicker: pass/fail, max str, `MIN_BURST_STRENGTH` | |
| song changes: boundaries, switches, pass/fail | |
| WiFi drop: switch? | |
