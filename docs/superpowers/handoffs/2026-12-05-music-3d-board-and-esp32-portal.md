# Handoff: music_3d (board testing debt) and the ESP32-hosted live portal idea

Date: 2026-12-05. Branch `feat/music-beat`, worktree `/home/garamizo/xmas-lights/.worktrees/music-beat`, head
after this note's commit. **Not merged into master**: merging is the owner's call after the board test.

Read first: spec `docs/superpowers/specs/2026-12-05-music-3d-design.md`, plan
`docs/superpowers/plans/2026-12-05-music-3d.md` (Task 10 and the Review record), README "Music show".

## State

- Plan Tasks 1-9, 11 and 12 are done; the final whole-branch review (code review + Codex) and its fix wave
  are done and re-reviewed. `.env/bin/pytest -q`: 294 passed, 0 skipped (a0b5810). `pio run -d
  Arduino/music_3d` builds: app 69.6 % of 1.875 MB (`min_spiffs`), static RAM ~81.6 kB, flash 80 MHz DIO.
- Nothing has run on an ESP32 yet. **The owner has no INMP441 microphone yet**, so Task 10 is blocked.
- Live portal kept as a tool: `just live-portal up|down [port]` (`spikes/music_beat/live_server.py` +
  `live.html`, Python twin of the firmware, https on the tailnet). Spike lab and gallery were removed.
- Owner-facing facts: the golden fixture `tests/data/music_golden.npz` is 743 KB (each regeneration adds
  ~0.5 MB to history); the project `.env` has torch/CUDA installed; master's `patterns_layered` work is
  merged into this branch.

## Debt 1: Task 10, the on-board test (blocked on the microphone)

The full checklist is in the plan's Task 10. In short:

- Wire INMP441: VDD 3.3 V, GND, L/R to GND, SCK GPIO 26, WS GPIO 25, SD GPIO 33.
- `just lights-music <port> -DMUSIC_DEBUG=1`, log `pio device monitor -d Arduino/music_3d | tee music_log.txt`.
- Pass marks: free heap >= 40 KB after "Connected to SinricPro" (`heap`/`min`); `stack free` > 1 KB; over
  10 min of music hop mean < 5 ms, max < 9 ms, 0 overruns, 0 `missed`, 0 `yields`; draw p99 < 25 ms, max
  < 40 ms; event age p95 < 60 ms; repeat with router off/on, Sinric reconnect, Alexa on/off and dimming.
- Visual: beats in time from 2-3 m; warm white after 3 s of quiet; talk gives calm within ~9 s; a music
  stop fades within ~1.5 s and returns; SD wire pulled -> warm white within ~4 s;
  `-DMUSIC_FAKE_I2S_FAIL=3` -> three init errors 5 s apart, warm white, Alexa works, then music.
- Level stuck near -120 dBFS with the mic wired -> rebuild with `-DMIC_SLOT_RIGHT`.
- If hop time fails: QIO flash (if the module supports it), then compacted DBN / LSTM tables copied to
  heap (re-check heap >= 40 KB), then float accumulation for the confidence autocorrelation.
- Record results in a note appended to the plan.

Untested-until-board risks: the I2S mono-left slot mapping; the per-hop time (tables read from flash,
soft-float doubles in the confidence autocorrelation, ~1-1.5 ms per scored beat estimated); heap with WiFi +
Sinric; `TypicalLEDStrip` colour correction makes the tree warmer than the portal's rendering.

## Debt 2: decisions made without the owner (rulings), each with its cost if wrong

1. Beat F 0.859 accepted (mark 0.88 +- 0.02; spike 0.876). A fixed-gain sweep -12..+12 dB gives 7-clip
   means 0.795-0.877 with no trend, so it is gain noise on 7 clips; the board needs AGC. Cost: slightly
   fewer on-beat bursts on soft orchestral music. Revisit on the tree.
2. `BeatTracker` (~80 kB) is heap-allocated once at boot (`audio_reserve()`, before WiFi): it overflows
   `.dram0.bss` as a static. Cost: free heap, measured in Task 10.
3. LSTM int8 weights stay in flash and are dequantised per use (no 115 KB float table). Cost: hop time.
4. Level ring, AGC gain and DC state survive a tracker full reset. Cost: a one-line change.
5. The regularity (autocorrelation) score drains after short gaps, as in the portal. Cost: a few faint
   beats after an overrun burst.
6. Parked: the missed-DMA-buffer rule (`sample_clock.h`, `round(spacing / period) - 1` from the previous ISR
   stamp) counts a 5-10 ms late, not coalesced interrupt as one lost buffer (~50-70 ms tracker refill) and
   overcounts a late coalesced one by one; dating stays correct. If Task 10 shows `missed` > 0 with 0
   overruns, anchor to the estimated completion time `e`: `missed = floor((t - e) / period) - 1`,
   `e = min(t, e + (missed + 1) * period + period / 64)` (plan Review record).
7. Test-design rulings (T1 fixture order, T4 saturation test = recovery not identical state, T7 driver
   columns). Cost: none for the firmware.

## Debt 3: minor findings left as they are (final review triage "can stay")

- Exporter: LSTM peephole comment wording; madmom-commit mismatch prints a warning and may record
  "unknown"; `clip_sha256` platform note.
- `fft.h` hard-codes 10 bits (a `static_assert` would do); `push_hop` always returns true; the twin's FFT
  magnitude is only shape-checked.
- Saturation test does not prove the guard fired; the activation is unclamped (the guard catches it).
- Downbeat vote: float32 tie risk; the meter-3 branch is untested (the waltz fails downbeats as in the
  spike, F 0.125); `powf` per beat; one chroma vote double-counted after a gap; no tests for votes while
  the gate is closed or for the gain freeze on closing.
- NaN input would poison the DC filter state (I2S delivers integers).
- Confidence: the 4 s rule is integer vs the portal's float; no trace pins the `unsure >= 8` branch or
  no-scoring-while-stopped; the 3 s quiet rule is not isolated in a test; jittered `dt` untested.
- Board-include test is a denylist (an allowlist would be stronger); a redundant `slot_mask` line; the DMA
  slack comment says ~80 ms where it may be ~70 ms.

## Next idea: the live portal served by the ESP32 (owner's request, not designed yet)

Owner, 2026-12-05: "I don't have the microphone yet. But we could stream the sound to the esp32 from the
live-portal, then let the esp32 do the processing. We could keep the stats from the portal. In this case,
it would be a firmware that implements the live-portal on the esp32 server (no pc server), we can use it
to troubleshoot processing. The audio source comes from the client."

So: a firmware (or a build mode of `music_3d`) where the ESP32 serves the portal page itself, the browser
captures its microphone and streams the audio to the ESP32, the ESP32 runs the C++ tracker and drives the
real tree, and the page shows the tracker's stats (level, gain, gate, contrast, regularity, strength,
mode BEATS/CALM/QUIET/STOPPED) as the PC portal does. Use: run and troubleshoot the board's processing
without the microphone, and get most of Task 10's timing/heap numbers early.

**Start with `superpowers:brainstorming`** (this is a new feature). Facts found so far that bear on it:

- **Secure context.** Browsers open the microphone only on https or localhost. A page served by the ESP32
  over plain http on the LAN cannot call `getUserMedia`. An https page served elsewhere cannot talk to
  `ws://`/`http://` on the ESP32 either (mixed content). Options to weigh: TLS on the ESP32 (ESP-IDF
  `esp_https_server`, self-signed cert; costs heap, ~40 KB order, and whether a clicked-through cert
  warning still counts as a secure context must be checked per browser); a browser flag for testing
  (Chrome `unsafely-treat-insecure-origin-as-secure` for the ESP32's address); or a page on a trusted
  https origin that talks to the ESP32 another way. This decides most of the design.
- **Audio over the network.** 44.1 kHz mono is 88 KB/s as int16 (176 KB/s float32): fine for WiFi.
  Network delivery is bursty, so the ESP32 needs a jitter buffer; lost or late packets map onto the
  existing `BeatTracker::discontinuity` path. The client's AudioContext may run at 48 kHz (phones): the PC
  portal resamples on the server (soxr); on the ESP32, resampling in the browser's AudioWorklet is the
  likely choice.
- **Timing.** Network delay makes the lights lag the music (tens of ms, variable). Fine for
  troubleshooting; the event-age stat should be measured from the audio sample's arrival.
- **Fits the core.** The C++ core (`beat_tracker.h`, `wave.h`, `sample_clock.h`) has no board includes;
  only `audio_task.cpp` is I2S-specific. A network audio source can feed the same `push_hop` / event
  queue / `ShowStatus` mailbox, and the tracker's accessors already give every stat the portal shows.
- **Budget.** Heap: tracker ~80 kB + WiFi + web server (+ TLS) (+ Sinric, which this mode might drop).
  Flash: app at 69.6 % of 1.875 MB; `live.html` is ~19 KB (gzip smaller). The page also needs the bulb
  positions (`coordinates.h` -> a JSON endpoint) if it keeps drawing the simulated tree.
- **What it can and cannot replace in Task 10.** It can measure hop time, heap, stack, draw loop,
  Alexa/WiFi coexistence (with extra WiFi load from streaming). It cannot test the I2S driver, the
  INMP441 slot mapping, DMA clock dating, missed buffers or the SD-pulled check: those still need the mic.
