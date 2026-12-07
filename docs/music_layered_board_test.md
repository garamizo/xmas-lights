# music_layered: board test checklist

The owner's run on the tree (its own supply, brightness 64, an Android phone with Chrome). Pass marks come from
the spec (`docs/superpowers/specs/2026-12-05-music-layered-design.md`, Testing > Board). Write the numbers in
the results table at the end.

## Before you start

- `Arduino/common/credentials.h` filled in (WiFi and the Sinric Pro keys).
- Chrome on the phone: `chrome://flags/#unsafely-treat-insecure-origin-as-secure`, add the board's address
  (`http://<ip>`, printed at boot), relaunch Chrome. The page needs this for the microphone.
- Flash: `just lights-music-layered <port> [-D flags]` (`just pio` lists the flags).
- Serial monitor with timestamps (the song test needs them):
  `pio device monitor -d Arduino/music_layered -p <port> -f time` (115200 baud). Leave it running and save the
  output (`... | tee run.log`) for each step.
- The once-per-second stats line. These fields matter here:
  `draw: <fps> fps, p99 <ms>, max <ms>, age p95 <ms>` | `sinric <0/1> stack_free <B>` |
  `heap <free> min <lowest since boot> largest <block>` | `music <0/1> live <0/1> tempo <bpm>` |
  `bursts <total> (+<this second>, max str <strongest this second>)`. Earlier in the line: `overruns`, `disc`.
- Patterns by index (for `FORCE_PAIR`): 0 stripes, 1 windmill, 2 fireworks, 3 spiral, 4 rings, 5 splash,
  6 rays, 7 candycane, 8 fire, 9 clouds, 10 snow, 11 fill.

## 1. Heap gate (first: nothing else counts if it fails)

Default build: `just lights-music-layered <port>`.

1. Boot, no phone. Check: every `boot allocation ... ok`; the tree comes up dim, then ramps over 3 s after
   `server up`; the playlist runs with no phone connected. Record the boot line `free heap ... largest block`.
2. Record `heap` and `largest` from the first stats line after `server up`, and again from the first line
   with `sinric 1`.
3. Open the page on the phone, start streaming music, and keep it streaming for 10 minutes. During the run:
   - turn the home router's WiFi off for 30 s, then on (Sinric must reconnect: `sinric 0` then `sinric 1`);
   - give a few Alexa commands (on, off, a level).
4. At the end record: the last line's `min` (lowest free heap since boot), the lowest `largest` you saw,
   `stack_free` (Sinric task stack high-water mark), and the worst `fps` and `p99` of the run (step 2 uses
   them too). Open `http://<ip>/log` and record the boot list.

Pass: `min` >= 20480 (20 KB), lowest `largest` >= 12288 (12 KB), the page's stats kept arriving (no stall over
a few seconds, apart from the router-off 30 s), no new reset in `/log`.

Sinric stack: set the `SINRIC_STACK` default in `music_layered.ino` to `8192 - stack_free + 2048` (the need plus
2 KB), rounded up to 256.

If it fails: flash `-DNO_ALEXA` and repeat (tells a Sinric problem from the rest); try a smaller
`-DSINRIC_STACK=N`; then heap lever 4 (spec "Heap levers"). If still failing, stop: the owner chooses between
a shorter hop queue and Alexa off.

## 2. Draw rate while streaming

From the 10-minute run of step 1.

Pass: `fps` >= 30 and `p99` <= 50 ms in every stats line of the run.

## 3. Draw profile and the slowest crossfade pair

1. Flash `just lights-music-layered <port> -DDRAW_PROFILE`. At boot (before WiFi) it prints `profile:` lines:
   each pattern's draw, every ordered crossfade pair, `bursts x3`, `compose (glow + star)`, then
   `profile: slowest pair A -> B ...` with an estimate of the full frame (132 pairs x 50 frames: expect a
   minute or two with the tree dark). Save all of them. It then runs normally.
2. Flash `just lights-music-layered <port> -DFORCE_PAIR=A,B` with A and B from the slowest pair. The playlist
   alternates those two, crossfading every 30 s, also while music plays. Stream music for 3 minutes (6
   crossfades) so explosions are on screen (`bursts (+N)` > 0 most seconds).

Pass: `fps` >= 30 in every stats line of the 3 minutes (the crossfade seconds included).

(`FORCE_PAIR` builds leave the other patterns out, so their heap numbers are not comparable with step 1.)

## 4. Event age and audio health vs music_portal

Same phone, room, music and phone position for both.

1. `just lights-portal <port>`, stream the same music for 3 minutes. Record the median of `age p95` over the
   run, and `overruns` and `disc` at the end.
2. `just lights-music-layered <port>`, the same 3 minutes. Record the same.

Pass: music_layered's `age p95` at most 10 ms above music_portal's; its `overruns` and `disc` not above
music_portal's.

## 5. Alexa

Default build, streaming music.

1. "Alexa, turn on / off <device>", "set <device> to 30 %", "brighten <device>" (the Sinric Pro device
   name). Each acts within a few seconds; the music and the page keep running.
2. Dark boot. Run `just board-relay tail` on the home PC (the firewall rule in the README first).
   - Alexa on at 100 %, reset the board: dark, then a 3 s ramp; `events.txt` has `ev=led why=restored power=1`.
   - "Alexa, turn off <device>", reset the board: it stays dark; `ev=led why=restored power=0`. The `pwr_ms` and
     `lvl_ms` fields say how long after connecting Sinric sent the stored state.
   - Router off, reset the board: dark for 60 s, then on; with the router back, `ev=led why=offline` arrives
     (queued meanwhile).

Pass: all commands act; no light before the decision; a restored "off" stays dark.

## 6. Flicker (pass/fail), then music

Default build.

1. Quiet room (no music, normal room noise), the phone streaming, 2 minutes. Watch the tree and the stats.
   Pass: `bursts <total>` does not change over the 2 minutes (every line `+0`), and the tree looks the same as
   the playlist alone (no flashes, no dimming).
2. If it fails: note the `max str` values of the lines with `+N` > 0. Rebuild with
   `-DMIN_BURST_STRENGTH=X`, X a little above the largest of them (e.g. + 0.05), and repeat 6.1.
3. Then play music: explosions on the beats within a few seconds (`music 1`, `bursts (+N)` > 0).

Record: pass/fail, the `max str` values seen, the `MIN_BURST_STRENGTH` used (if any).

## 7. Song changes

Default build (with the `MIN_BURST_STRENGTH` from step 6, if one was needed).

Playlist of 5 songs, each at least 30 s, played from another device near the phone: pauses of at least 3 s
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

Still streaming music (any song, at least 20 s since the last switch). Turn the phone's WiFi off for a few
seconds, then on, and restart streaming on the page if it stopped.

Pass: no `song: change` line from it. During the drop the stats show `live 0`; `music` stays 1 if the drop is
shorter than 8 s.

## 9. Telemetry

A day with the relay running (`just board-relay status`: active). `status.txt` has a line every 10 s while the
board is up; `events.txt` has its boots, Alexa commands, WiFi drops, phone sessions, music and patterns.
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
| age p95: music_portal / music_layered | |
| overruns, disc: music_portal / music_layered | |
| Alexa commands, boot ramp | |
| flicker: pass/fail, max str, `MIN_BURST_STRENGTH` | |
| song changes: boundaries, switches, pass/fail | |
| WiFi drop: switch? | |
