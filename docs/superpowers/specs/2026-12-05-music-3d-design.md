# Music-reactive tree firmware (`music_3d`)

Project: full design. Spike: `spikes/music_beat/` on this branch (`feat/music-beat`), with the live
player, the lab and the gallery it was judged in (the lab and gallery were removed before merge; git history has them).

## Intent

An I2S microphone on the tree's ESP32 listens to the room. When music plays, the tree shows the
"wave" light show the spike settled on: a colour band rising from the base on every downbeat
(one Christmas colour per bar) and a small firework burst at a random bulb on every beat. It must
work on live music, with no PC or phone in the loop. The owner flashes it for the season or a
party; the everyday patterns stay in `patterns_3d`.

Why this design: the spike compared seven trackers on five CC songs, two speech-over-music mixes
and speech alone, scored against madmom's offline beat/downbeat tracker. One of madmom's eight
online beat networks, with 8-bit weights, plus madmom's online DBN ("madmom lite") scored beat
F 0.88 with past-only frames, against 0.91 for the PC ensemble and 0.78 for the best hand-made
tracker, and is small enough for the ESP32 (estimate below). The owner watched it in the player and
chose it. Use is non-commercial, so madmom's CC BY-NC-SA models may be used and modified.

## Goals

- G1. New PlatformIO firmware `Arduino/music_3d/` that runs madmom lite on live I2S audio and draws
  the wave show on the calibrated bulbs (`Arduino/patterns_3d/coordinates.h`).
- G2. Alexa on/off and brightness through the shared `Arduino/common/alexa.h`, unchanged (same Sinric
  Pro device as the other firmwares).
- G3. The C++ beat tracker is proven against Python before it touches the board: host-compiled
  tests compare every stage with golden data produced from madmom (as `tests/test_blinkcode.py`
  compiles `blinkcode.h`).
- G4. Drawing never stutters because of audio work; audio never drops samples because of drawing.
- G5. `just lights-music <port> [-D flags]` builds and flashes it; README and CLAUDE.md document the
  wiring, flags and regeneration.

## Non-goals

- Switching between patterns and music by Alexa, or automatically (a music-or-speech detector).
  The firmware is music-only. Speech and other unsure beats get the calm show through the beat
  confidence (below), not a classifier.
- Off-beats, left/right flashes, other styles (tick-tock, fireworks, pulse, sweep): spike only.
- The hand-made BTrack-like tracker as a firmware fallback.
- Predictive firing to cancel latency (see Latency).
- Changing `patterns_3d`, `patterns_1d`, `alexa.h` or their partition tables.
- Replacing Sinric Pro (Espalexa saves ~145 KB but is not needed after the partition change).

## Anti-goals

- A tree that freezes, flickers or drops frames while the audio task runs.
- A C++ port that "looks about right" but was never compared number-for-number with madmom.
- Breaking another firmware's build (shared `alexa.h`, `coordinates.h`, pinned libraries).

## Constraints

- Board `nodemcu-32s` (classic ESP32, dual core 240 MHz, 4 MB flash, ~320 KB DRAM, no ESP32-S3 vector
  unit). LEDs: WS2811 RGB on GPIO 13, 450 bulbs; one `FastLED.show()` takes ~13.5 ms.
- Flash: today's `patterns_3d` (WiFi + Sinric Pro) is 1.26 MB of the default 1.25 MB app slot (96%);
  measured: FastLED + core 373 KB, WiFi adds 616 KB, Sinric Pro with TLS and the patterns ~272 KB.
  `music_3d` uses `board_build.partitions = min_spiffs.csv`: two 1.875 MB OTA app slots, 128 KB
  SPIFFS (no firmware here uses a filesystem). OTA stays possible.
- Same toolchain pins as `patterns_3d`: the pioarduino platform URL, FastLED 3.10.3, ArduinoJson
  7.4.3, WebSockets 2.7.3, SinricPro 3.5.2. Build flags use the names `LED_PIN`, `LED_BRIGHTNESS`
  (never `DATA_PIN`/`NUM_LEDS`: they reach FastLED too).
- Models: `madmom/models/beats/2016/beats_lstm_1.pkl` (`BEATS_LSTM[0]`), licence CC BY-NC-SA 4.0. The
  generated header carries the attribution and licence; the repo README notes it.
- madmom is not a project dependency today and installs from git only (`pip install cython setuptools`
  then `pip install --no-build-isolation "madmom @ git+https://github.com/CPJKU/madmom"`; the
  spike's `.env` did this). Tests must not need it (golden data is committed); only regeneration does.

## Approaches

The owner picked **A**.

- **A. Hand port of madmom lite to plain C++** (picked). A Python exporter writes the network's
  int8 weights, the filterbank and the DBN tables into a generated header; ~600 lines of
  dependency-free C++ that compiles both on the host (tests) and the board. Most code to write, but
  every stage can be checked against madmom.
- B. TensorFlow Lite Micro / ESP-DL for the LSTM. LSTM support on the classic ESP32 is patchy, adds
  hundreds of KB, and the DBN still needs a hand port.
- C. Port the hand-made BTrack-like v2. A third of the code and compute, licence-free, but beat F
  0.78 and weak on vocals and soft music.

## Design

### Hardware

INMP441 I2S MEMS microphone breakout: VDD 3.3 V, GND, L/R to GND (left channel), SCK to GPIO 26,
WS to GPIO 25, SD to GPIO 33. Pins overridable with `-DMIC_SCK=`, `-DMIC_WS=`, `-DMIC_SD=` (all
`#ifndef`-guarded, like `LED_PIN`). None of 25/26/33 is a strapping pin; 13 stays the LED pin. The
README gets a wiring table and a note to mount the mic away from the LED power supply and facing
the room.

### Data flow

```
I2S DMA (44.1 kHz, 32-bit slots, left) --> audio task (core 0) ------------------------------+
  every 441 samples (10 ms):                                                                  |
  DC removal -> level meter (pre-gain, for the silence gate) -> AGC gain -> ring buffer 2048  |
  -> Hann 2048 -> real FFT -> |X| (1024 bins) -> log filterbank (81 bands) -> log10(1 + x)    |
  -> positive diff vs previous frame -> 162 features -> LSTM x3 (25) -> sigmoid activation    |
  -> online DBN forward step (5617 states) -> beat? (min-interval rule)                       |
  -> downbeat vote, confidence (scored 3 frames later) -> emit unless silence or stop gate      |
  (stop gate and silence gate are updated from the hop energy first: see the per-hop schedule)  |
  -> BeatEvent{t_us, downbeat, strength, period_s} into a single-producer queue -------------+
                                                                                              v
  + every hop: {level, gate, calm, stopped} into a one-slot mailbox -------------------------+
draw loop (core 1, Arduino loop): pop events -> keep last few beats, bar count, last downbeat
  -> wave colours mixed with the calm show for 450 bulbs at now -> leds[] -> FastLED.show()  (~50-60 frames/s)
alexa.h: Sinric Pro task on core 0 (priority 1), sets FastLED brightness only (as today)
```

### Audio front end (must match madmom exactly where marked =madmom)

- I2S: the ESP-IDF standard-mode driver directly (`driver/i2s_std.h`: `i2s_new_channel`,
  `i2s_channel_init_std_mode`, `i2s_channel_read`), not Arduino's `ESP_I2S`/`I2SClass`, whose DMA depth
  is fixed at 6 x 240 frames (~33 ms, `ESP_I2S.cpp` `I2S_DEFAULT_CFG`) with no setter. Philips mode,
  44100 Hz, 32-bit slots, mono left, `dma_desc_num` x `dma_frame_num` >= 60 ms (e.g. 8 x 441 = 80 ms) so
  core-0 WiFi bursts cannot overrun it; an `on_recv_q_ovf` callback counts overruns. INMP441 data is
  24-bit left-justified: sample = `(int32 >> 8) / 2^23` as float in [-1, 1).
- Hop assembly and time: the task reads until it holds exactly 441 new samples (read timeout 50 ms).
  Each hop gets a capture time from a sample clock: `t_end_us = t_anchor_us + 1e6 * samples_since_anchor
  / 44100`, anchored at start to `esp_timer_get_time()` minus the audio still queued in DMA, and
  re-anchored after any discontinuity or when it drifts more than 20 ms from `esp_timer` (checked once a
  second). Events carry this capture time, never the processing time, so late-processed audio is not
  dated as current.
- Discontinuities (an overrun, a read error or timeout): count it; up to 100 ms lost: reset the frame
  ring buffer and the previous-spectrum (difference) state, re-anchor the clock, keep the LSTM, DBN and
  downbeat state; more than 1 s lost (or 10 discontinuities in 10 s): also reset the LSTM state, the DBN
  to its initial distribution, the minimum-interval rule and the downbeat votes, and drop queued events.
- I2S init failure (channel create or init returns an error): print it on serial, run the idle show
  (below) and retry every 5 s. Alexa keeps working.
- DC removal: one-pole high-pass at ~10 Hz (the INMP441 has a DC offset; the filterbank starts at
  30 Hz so this does not change features in the passband). Not in the conformance path (see Tests).
- Level meter: RMS over the last 250 ms of the high-passed, pre-gain signal, in dBFS.
- AGC: gain g so the RMS approaches -20 dBFS (the spike's songs sit near there; madmom's `log10(1 + x)`
  features depend on absolute level). Range -20..+40 dB (attenuates loud input too). Gain changes are
  smoothed: down (input got louder than target + 6 dB) with a 0.3 s time constant, up with 3 s, and
  frozen while the silence gate is closed. A `-DMIC_GAIN_DB=<n>` flag replaces the AGC with a fixed gain
  (bring-up, and for comparing). The AGC is applied before the ring buffer; the level meter, gate and AGC
  live in the host-compilable core (below) so they are tested; conformance tests run with gain fixed at
  0 dB.
- Framing (=madmom, online): hop 441 samples (100 frames/s), frame 2048 samples ending at the newest
  sample (`FramedSignalProcessor(origin='online')`; madmom's default centres the frame on its
  timestamp and so reads 23 ms of future audio; the spike's final numbers use `online`).
- STFT (=madmom `ShortTimeFourierTransform`): `np.hanning(2048)` window on float samples in [-1, 1)
  (madmom scales integer audio by 1/32767 the same way), FFT size 2048, bins 0..1023 (no Nyquist),
  magnitude. The FFT is the builder's (a portable radix-2 real FFT shared by host and board; esp-dsp
  is allowed later behind the same function if the budget needs it).
- Filterbank (=madmom `LogarithmicFilterbank(num_bands=12, fmin=30, fmax=17000, norm_filters=True,
  unique_filters=True)` on 1024 bins at 44.1 kHz): 81 bands. Exported from Python as, per band, first
  bin, bin count and weights (not re-derived in C++).
- `log10(1 + x)` (mul 1, add 1), then positive difference with the previous frame (diff_frames 1:
  `diff_ratio` 0.5 on a 2048 Hann window at hop 441), stacked as `[spec(81), diff(81)]` = 162 inputs.
  The first frame's diff is 0 (=madmom).

### Network

- `BEATS_LSTM[0]`: three `LSTMLayer`s of 25 units (input 162, then 25, 25) and a `FeedForwardLayer`
  25 -> 1 with sigmoid. LSTM equations as `madmom/ml/nn/layers.py`: input, forget and output gates are
  sigmoid of `x·W + h_prev·R + b + peephole ⊙ c` (input and forget gates use the previous cell state,
  the output gate the new one); cell candidate tanh of `x·W + h_prev·R + b`; `c = cand ⊙ ig + c_prev ⊙ fg`;
  `h = tanh(c) ⊙ og`. Initial h and c are the layer's `init`/`cell_init` vectors (zeros in this model).
- Weights: every weight, recurrent-weight and peephole matrix quantised to int8 with one symmetric
  scale per matrix (`scale = max|w| / 127`), biases kept float. ~30.2k parameters: ~30 KB int8 in DRAM
  (copied from flash at boot), arithmetic in float32. The spike measured int8 vs float32: beat F 0.86
  vs 0.87 (centred frames), no material loss.

### Beat tracking (=madmom `DBNBeatTrackingProcessor(fps=100, online=True)`, defaults)

- State space: tempo 55-215 bpm -> beat intervals 28..109 frames, 82 tempi, 5617 states;
  `transition_lambda` 100; `RNNBeatTrackingObservationModel(observation_lambda=16)`: 389 "beat" states
  (pointer 1) get density `activation`, the rest `(1 - activation) / (16 - 1)`.
- Exported, not re-derived: the transition model's CSR arrays (`states`, `pointers`, `probabilities`:
  8934 transitions into 5617 states) and the observation pointers. Most transitions are a
  deterministic one-step advance with probability 1; the builder may store only the tempo-change
  transitions explicitly as long as the forward step is unchanged.
- Forward step per frame: `fwd[s] = obs(s) * sum_k prev[states[k]] * prob[k]` over `k` in
  `pointers[s]..pointers[s+1]`, then normalise to sum 1. Initial distribution uniform. float32 on the
  board (madmom uses float64; tests allow for it, below).
- Beat decision (=madmom `process_online`): state = argmax(fwd); a candidate when that state's
  observation pointer is 1, at time `frame / 100` s (frame counted from the tracker's start or last full
  reset). With `last_beat` starting at 0 s, a candidate is reported when `t >= last_beat + 60 / 215`,
  then `last_beat = t`. So no candidate before 0.279 s is reported, and the first one after it is (a
  probe with strong activations every 50 frames reports 0.50, 1.00, 1.50 s). Tempo = 60 / (this beat -
  previous reported beat). The board stamps each beat with its frame's capture time (above).
- Silence gate (not madmom): a reported beat is dropped while the level meter is below
  `SILENCE_DBFS` (default -60, `-DSILENCE_DBFS=`) or the stop gate (below) is closed. The DBN keeps
  running so it stays locked.
- Beat strength comes from the beat confidence (section "Beat confidence, stop gate and calm show").
  It replaces v1's strength 1, at the owner's request after the live portal.

### Downbeat (a revised, causal version of the spike's vote)

The spike's `downbeat_vote` (`spikes/music_beat/beatlab.py`) used its own 16 kHz / 512-point front end,
librosa chroma and a whole-song percentile for the bass (which needs the future). The firmware uses a
revised, causal vote on this front end's features, so it needs no second STFT:

- Bass onset per frame = the sum of the 162-feature vector's difference half (`log10(1 + x)` scale) over
  the bands whose centre frequency is <= 200 Hz. Bass strength of beat j = the sum of that over frames
  `[j-3, j+2]` (2 frames after the beat: the vote for beat j is only used from beat j+1 on, so this is
  causal).
- Chroma per frame = the energy `|X|²` of FFT bins 60 Hz-5 kHz summed into 12 pitch classes by nearest
  semitone (A4 = 440 Hz), normalised to sum 1.
- Normalisation: `bass_ref` = a running max of beat bass strength that decays by 0.995 per beat (floor
  1e-6); the bass term is `bass(j) / bass_ref`.
- When beat j arrives, beat j-1's vote is complete: `v = 0.5 * bass(j-1) / bass_ref + 4.0 * (1 -
  cos(chroma mean over [j-2, j-1], chroma mean over [j-1, j]))`. Votes accumulate per bar position for
  meters 3 and 4 with decay 0.85 per bar; meter "auto" picks 3 when its contrast `(max - mean) / mean`
  exceeds 1.25 x that of 4 (from the 8th beat); a beat is a downbeat when its position (beat index mod
  meter) has the most votes (from the 5th beat on).
- Quality bar (test 8): with the C++ beats on the spike's five songs and two mixes, mean downbeat F >=
  0.33 (the spike's madmom lite figure). The waltz's result is reported separately (the spike failed it).
  If the revised vote falls short, tuning its weights and decays is in scope; the chosen values are
  then written back into this section and the Python twin.

### Light show: wave

Exactly the spike's `colors(..., "wave")` (`beatlab.py`), on bulb positions from `coordinates.h`
(int8 x, y, z with z up; all 450 rows calibrated since `master`'s faf3b52, merged into this branch):

- `z_n = z / max(z)`. Bar colour = HSV(hue `XMAS_HUES[bars % 4]`, saturation 0.9), hues
  `[0.0, 0.33, 0.12, 0.58]` (red, green, gold, ice blue); `bars` = downbeats so far. Base glow 0.02
  plus 0.05 x bar colour on every bulb.
- Downbeat band: with `a` = time since the last downbeat and `P` = beat period (last tempo, else the
  median of the last 8 intervals, else 0.5 s): while `a < 1.6 P`, front height
  `h = 0.7 * min(1, a / (1.1 P))`, fade `(1 - a / 1.6P)^1.5`, add
  `fade * (exp(-((z_n - h) / 0.09)^2) + 0.35 * [z_n < h]) * bar colour`.
- Burst on every beat (downbeats too), for the last 3 beats younger than 0.9 s: centre bulb
  `((round(t_ms) * 2654435761) mod 2^32) * N >> 32` (t = the beat's capture time in ms since boot,
  N = `NUM_LEDS`), radius `32 * (1 - exp(-a / 0.18)) * (0.6 + 0.4 * strength)` (= 32 with strength 1), add
  `1.5 * (exp(-((d - r) / 6)^2) * (1 - a / 0.9)^2 + exp(-(d / 8)^2) * exp(-a / 0.08)) * (0.6 * bar colour + 0.4)`
  (d = distance to the centre bulb in coordinate units).
- Clip to [0, 1], scale to 0..255 per channel. `FastLED.setCorrection(TypicalLEDStrip)` as
  `patterns_3d`; brightness from `alexa.h` (`LED_BRIGHTNESS` = Alexa's 100 %, default 255). No gamma in
  v1; tune on the tree.
- Event times on the board are the frame's capture time in `esp_timer` microseconds; the draw loop
  renders at `now`, so latency = capture-to-detection (below) + draw.
- Idle show (owner's choice): steady warm white, `WARM` = RGB (1.0, 0.62, 0.25) x 0.6 (tune on the
  tree). It is the calm show in silence. The calm show, the strength scaling and the mix that replaces
  v1's idle ramp are in the next section. The same show runs while the I2S init keeps failing.
  Brightness from Alexa applies as for the wave.

### Beat confidence, stop gate and calm show (owner request, 2026-12-05, after the live portal)

The owner tried the show live in the spike's portal (`spikes/music_beat/live_server.py` and `live.html`,
commits 8350b52..5a3e098; the portal at 5a3e098, with the 1 s stop hold, is the reference) and asked for three things: stop blinking when the beat confidence or the
volume is low and show a calmer pattern instead; burst unsure beats more faintly, so the change is
gradual; and fade out quickly when the music suddenly stops. The definitions below are the portal's
(`Session._hop`, `Session._confidence`, `idleStep`, `calmColor`, `colors`), which the owner approved;
the Python twin restates them. Confidence and the stop gate live in the host-compilable `BeatTracker`,
the calm show in `wave.h`, so all of it is tested on the host.

**Beat confidence.** It is computed for every beat the DBN reports, gated or not. `act` is the
network's activation per frame, kept for the last 600 frames.

- Scoring time: a beat at frame f whose previous reported beat is at f0 is scored at frame f + 3. On
  music the activation peak lands 0-3 frames after the fired beat. A beat with no previous beat, or
  with fewer than 20 frames of history, is not scored.
- `contrast = max(act[f-3 .. f+3]) - median(act over frames f0+4 .. f-4)`. If that range is empty, the
  contrast is 0.
- `periodicity` = the normalised autocorrelation, at lag `L = f - f0`, of the last 500 frames of `act`
  up to the scoring frame, with the mean removed:
  `sum(w[L:] * w[:-L]) / (sqrt(sum(w[L:]^2) * sum(w[:-L]^2)) + 1e-9)`. It is 0 unless `L > 10` and the
  window holds more than `L + 50` frames.
- C and R are moving averages over scored beats, `x = 0.75 x + 0.25 new`, starting at 0.
- Beat strength: `s = clip(max((C - 0.15) / 0.40, (R - 0.10) / 0.50), 0, 1)`. An event carries the `s`
  current when it is emitted, which comes from the beats scored before it.
- A scored beat is unsure when `C < 0.30` and `R < 0.35`. `calm` starts true. It becomes true after 8
  unsure scored beats in a row, and false after 2 sure ones in a row. It also becomes true, and the
  sure count resets, when no beat has been reported for 4 s.
- `calm` never drops events; it only drives the show.

**Stop gate.** It runs per hop, on the same high-passed, pre-gain hop energy as the level meter.

- `fast` = 10 log10 of the mean of the last 10 hops' mean squares (100 ms), with a floor of 1e-12.
- `ref` = a peak hold of `fast` that decays 3 dB/s: `ref = max(fast, ref - 0.03)` per hop. It is frozen
  during a stop until the stop has lasted 2 s.
- Order per hop, which the twin follows exactly:
  1. Update `ref` unless stopped for at most 200 hops.
  2. `below` = count of consecutive hops with `fast < ref - 18`.
  3. If not stopped, `below > 100` (the sound has stayed down for 1 s, so breaks inside a song do not
     count; the owner's choice) and `ref > -60`: stopped, and remember this hop.
  4. Else, if stopped and `fast > ref - 6`: released. The music is back, and the show returns without
     waiting for confidence.
  5. `ended` = stopped for more than 200 hops (2 s). Then `calm` = true and the sure count resets.
- Events are not emitted while stopped, as with the silence gate. Beats are not scored while stopped
  and not ended, so a break in the music does not lower the confidence.
- `TrackerConfig.stop_gate` is on by default. It is off in conformance tests 1-5, so their beats are
  unchanged.
- In the spike:
  - A cut to room noise (-50 dBFS) is caught 1.05 s after the cut.
  - All five songs trigger it only at their real endings; "Choice"'s 0.2-0.5 s breaks, 30 dB deep, do
    not.
  - A cut to speech 12 dB down does not trigger it: voices keep the sound up within any 1 s. The beat
    confidence handles it instead: bursts are faint (strength < 0.3) within 2-4 s, and the show is
    calm after 6.5-9 s.

**Per-hop schedule** (the portal's `Session._hop` order; the twin follows it exactly):

1. Hop energy (high-passed, pre-gain) -> level meter, silence gate, then the stop gate's steps 1-5,
   then the AGC.
2. Features -> network -> `act`, appended to the activation history.
3. Downbeat bookkeeping and the DBN step, as in Tasks 5-6 (unchanged).
4. If the DBN reported a beat: remember it for scoring (if there is a previous beat), run the
   downbeat vote, update the last-beat frame and the tempo. Emit the event only if the silence gate is
   open and not stopped, carrying the current `s`.
5. On every hop, beat or not: if a beat is waiting and this frame is at least 3 frames after it, score
   it (unless stopped and not ended) and clear it.
6. On every hop: if there has been a beat and none for more than 4 s, `calm` = true and the sure count
   resets.

**Gaps and resets** (extends the Discontinuities rule):

- Short gap: the frame counter advances as before. Clear the activation history and any beat waiting
  to be scored, so no score spans missing frames. Clear the stop gate's 100 ms energy window and
  `below`. Keep C, R, `s`, `calm`, the sure and unsure counts, `ref`, `stopped`, and the stop's start
  frame. The frame counter advanced, so the 2 s end rule and the 4 s rule stay correct.
- Full reset (the frame counter returns to 0): clear the history and the waiting beat. Forget the last
  beat, so the 4 s rule waits for a new one. Set `stopped` and `ended` false, `below` 0 and
  `ref = -120`, and set `calm` true with both counts 0. C, R and `s` are kept, so music that resumes
  shows beats again after 2 sure beats.

**Calm show and the mix** (`wave.h`). Bar colour, `z_n` and WARM are as in the wave section above.

- Bursts and band scale with strength:
  - a burst's radius is multiplied by `(0.6 + 0.4 s)`, as before;
  - both of a burst's brightness terms are multiplied by `(0.12 + 0.88 s)`;
  - the downbeat band's fade is multiplied by `(0.15 + 0.85 s_d)`, where `s_d` is the last downbeat's
    strength.
- Calm colour per bulb:
  - `band = max(0, sin(2 pi (0.8 z_n - t / 8)))^3`, with `t / 8` taken modulo 1 from integer
    microseconds since boot, so long uptimes keep precision;
  - `calm = min(1, (1 + 0.25 b) WARM + 0.35 band b bar_colour)`.
- Breath `b`: `loud = gate_open ? clip((level_dbfs + 50) / 30, 0, 1) : 0`, then per draw frame
  `b += (loud - b) min(1, dt / 1 s)`. In silence `b` is 0 and the calm show is exactly WARM, the owner's
  steady warm white.
- Mix: `out = (1 - m) wave + m calm`. Per draw frame, `m` follows the first matching rule, then is
  clamped to 0..1:
  1. Stopped: `m += dt / 0.25`.
  2. Quiet (the gate has been closed for at least 3 s with no beat since) or calm: `m += dt / 1.5`.
  3. The last beat came at or after the gate last reopened (`>=`, as the portal): `m -= dt / 0.3`.

  Boot starts at `m = 1` and calm. This replaces the idle ramp. In quiet, and on I2S failure, the
  breath decays to 0 (time constant 1 s), so the show settles to steady warm white within a few
  seconds. It is not reset abruptly, so there is no jump.
- The draw loop reads `ShowStatus{level_dbfs, gate_open, calm, stopped, gate_opened_us,
  gate_closed_us}` from a one-slot mailbox (`xQueueOverwrite`, length 1) that the audio task overwrites
  every hop. The two edge times are the capture times of the gate's last reopen and close, kept by the
  audio task. An overwrite cannot then hide an edge, and a beat captured just after a reopen counts as
  after it. The mix uses these times, not the time the draw loop sees the change.
- Before the first hop, and whenever capture is unavailable (I2S init failing, or no complete hop for
  500 ms), the audio task publishes a safe status: level -120, gate closed (with `gate_closed_us` = the
  time capture stopped), calm, not stopped. The show then settles to warm white.

### Tasks, timing, memory

- Audio task pinned to core 0, priority 3 (above Sinric Pro's 1, below WiFi's), stack ~8 KB. Draw loop
  is the Arduino loop on core 1 (as `patterns_3d`). Events cross cores through a small FreeRTOS queue
  (depth ~16, non-blocking send; a full queue drops the oldest).
- Budget (estimate, to be measured): per 10 ms hop ~80k float operations (FFT ~25k, filterbank ~1k,
  LSTM ~30k MAC, DBN ~9k, rest small) -> 2-4 ms on core 0. Pass marks over 10 minutes of music:
  audio hop mean < 5 ms and max < 9 ms; no I2S overruns; draw-frame interval p99 < 25 ms and max
  < 40 ms; event age at first display (capture time to the frame that first shows it) p95 < 60 ms.
  The same marks hold while WiFi drops and reconnects (router off/on), Sinric Pro reconnects, and Alexa
  on/off and dimming commands are sent during playback.
- RAM: int8 weights ~30 KB, DBN forward vectors 2 x 22 KB, transition tables (float32 + uint16)
  <= 65 KB (less if compacted), FFT and frame buffers ~24 KB: target <= 160 KB. Pass mark: free heap
  after boot (WiFi and Sinric connected) >= 40 KB, printed at boot.
- Flash: `patterns_3d` is already 1.26 MB, so `music_3d` is expected near 1.4 MB. Pass mark: < 85 % of
  the 1.875 MB slot (compact the DBN tables first if it is over).

### Latency

Past-only frames make madmom lite report beats ~20 ms after the reference (spike), plus up to 10 ms of
hop alignment and processing, plus one draw frame and `show()` (~15-30 ms): the lights trail the
sound by roughly 40-60 ms. Accepted for v1; lights trailing sound are less noticeable than leading.
A later version may fire early from the DBN's tempo (non-goal now).

### Bring-up and debugging

- Serial (115200) at boot: free heap, partition, mic pins, gain mode.
- `-DMUSIC_DEBUG=1`: once per second, the audio task's mean/max hop time, I2S overruns and
  discontinuities, level dBFS, AGC gain, tempo, beats and downbeats in that second, the draw loop's
  p99/max frame interval and the p95 event age.

### Files

- `Arduino/music_3d/`: `platformio.ini` (`src_dir = .`, `min_spiffs.csv`, the pinned libraries),
  `music_3d.ino` (setup, draw loop), `wave.h` (the wave colours, calm show and mix, host-compilable),
  `beat_tracker.h/.cpp` (level meter, gate, AGC, front end, network, DBN, downbeat, discontinuity
  resets; no Arduino or FreeRTOS includes, so the host can compile it), `audio_task.h/.cpp` (I2S,
  sample clock, queue; board only), `model_data.h` (generated: weights, scales, filterbank, DBN tables,
  licence and attribution comment, the model file's SHA-256, the madmom commit, the exporter version).
  Includes `../patterns_3d/coordinates.h` and `../common/alexa.h`.
- `src/xmas_lights/music.py`: the Python twin and exporter. `export_header(path)` writes
  `model_data.h` from madmom; `golden(path)` writes the test fixture; `downbeat_vote` and
  `wave_colors` twins matching the C++ definitions above, plus the confidence/stop-gate and calm-show
  twins. Imports madmom lazily (only the exporter
  and `golden` need it). CLI: `xmas-music-export [--header PATH] [--golden PATH]`.
- `tests/data/music_golden.npz` (committed, small): a deterministic synthetic 12 s clip (generated
  from a seed by `music.py`: kick/snare/hat pattern at 128 bpm in 4/4 with a bass line and chord
  changes every bar, then 2 s of near-silence), and for it madmom's per-frame features (162), the int8
  network's activations, the DBN's beat frames, the downbeat flags, and wave colours at a few hundred
  instants. The fixture stores its own copy of the bulb positions used for the colours, so a later
  `xmas-calibrate` run that rewrites `coordinates.h` does not break it.
- `tests/test_music_3d.py`: host compile of `beat_tracker.cpp` with `c++` (skipped without a compiler,
  like `test_blinkcode.py`) plus a small C++ driver; Python-only tests of `music.py`.
- `justfile`: `lights-music *args` (like `lights-3d`), and `just pio` lists `music_3d` and its flags.
- `pyproject.toml`: an optional extra `music = ["librosa"]`; madmom documented as a manual git install
  pinned to one commit (it does not build with the normal isolation; the commit is recorded in
  `model_data.h`). `xmas-music-export` script entry.
- README: wiring, flags, licence, regeneration; CLAUDE.md: layout entry and the madmom gotchas
  (online framing, git install).

### Tests (what "proven" means)

All against the golden fixture unless noted; tolerances absorb float32 vs float64 only.

1. Features: C++ front end (gain 0 dB, no DC filter) vs madmom's 162 features, every frame, max abs
   error < 1e-4.
2. Network: C++ LSTM on the golden features vs the int8 model's activations, max abs error < 1e-4.
3. DBN: C++ forward + beat rule on the golden activations vs madmom's beat frames: identical frames,
   or at most one frame off for at most 2 % of beats (argmax ties in float32).
4. End to end: audio in -> beat frames out, same rule as 3.
5. Downbeat: C++ vote vs `music.downbeat_vote` on the golden beats: identical flags.
6. Wave and calm show: C++ colours vs the twin (`music.wave_colors` plus the calm show and the mix,
   including strengths, calm, the stop fade, breath and the silent tail) at the fixture's instants: max
   abs error < 1e-3 (0..1).
7. Header and fixture (ordinary CI, no madmom): `model_data.h` parses back to the tensors stored in the
   fixture, and the model hash and madmom commit it records match the fixture's. Regeneration from
   madmom (byte-for-byte equal header and fixture) is a separate test, skipped unless madmom at the
   pinned commit is importable.
8. Accuracy (not CI, documented command): the spike's evaluation on the five songs and two mixes,
   run through the C++ via the host driver: beat F within 0.02 of the spike's 0.88; downbeat F per the
   quality bar above; the waltz reported.
9. Level and recovery (host, CI): the gate, AGC and discontinuity resets on deterministic input: a
   step of +20 dB and -20 dB settles within the stated time constants and stays within -20..+40 dB;
   a signal below the gate yields no beats; a simulated 50 ms and a 2 s gap reset exactly the state
   listed under Discontinuities. Stop gate:
   - the clip cut to -50 dBFS noise is stopped within 110 hops of the cut, with no event after it;
   - a 300 ms break at -70 dBFS inside the clip is not stopped;
   - a 1.5 s break at -70 dBFS is stopped, then released within 25 hops of the music's return (the
     100 ms energy window has to refill), with
     `calm` unchanged;
   - a stop longer than 2 s sets `calm`.
10. On the board (manual, recorded in the plan's checklist): build and flash, boot report within the
    RAM/flash pass marks, `MUSIC_DEBUG` within the CPU, draw and event-age pass marks for 10 minutes of
    music including the WiFi, Sinric and Alexa disturbances, beats visibly in time from 2-3 m away,
    Alexa on/off and dimming still work, I2S unplugged at boot gives the idle show and a serial error,
    talking near the tree gives the calm show, and stopping the music fades the show within ~1.5 s.
11. Confidence (host, CI), two parts:
    - Portal pinning: the fixture stores a per-hop trace from the reference portal's `Session` (commit
      5a3e098) on the golden clip followed by 4 s of -50 dBFS noise (seed 1), then the clip's first 3 s,
      and on the clip with a 1.5 s, -70 dBFS break at 5 s. Inputs: `act`, reported beat, and hop mean
      square. Outputs: calm, stopped, ended, emitted, contrast, periodicity and strength. The twin, fed
      the portal's inputs, reproduces the flags exactly, and the values within 1e-6.
    - C++ vs twin: per hop, on the same inputs. The twin is fed the C++'s own activations, reported
      beats and hop energies. calm, stopped, ended and emitted must be identical; contrast,
      periodicity and strength within 1e-4.
    - Gaps: a short gap 2 frames after a beat, and a full reset while stopped, give the reset states
      listed under "Gaps and resets".

    The calm show's formulas are explicit, so test 6 adds hand-computed values for them (WARM in
    silence, band phase, mix rates) instead of a portal trace.
12. Calm and stop accuracy (not CI, with test 8): with the C++ on the spike's clips (`beatlab.load(clip,
    44100)`, whole clip, fresh tracker, board defaults), the calm fraction after 8 s is within 0.10 of
    the portal's figures. The calm fraction is the share of hops whose `calm` flag is set, not the
    rendered mix:

    | Clip | Portal calm fraction |
    |---|---|
    | choice | 0.00 |
    | vibeace | 0.09 |
    | fishin | 0.00 |
    | nutcracker | 0.25 |
    | sweetwaltz | 0.00 |
    | vibeace_talk | 0.70 |
    | nutcracker_talk | 0.60 |
    | talk | 1.00 |

    choice, vibeace and nutcracker, each cut at 15 s and followed by 6 s of `N(0, 1) x 10^(-50/20)` noise
    (seed 0), are stopped within 1.2 s of the cut. No song stops before its last 3 s.

## Left to the builder

- FFT implementation and data layout; compact DBN transition encoding.
- Exact task stack size, queue depth, DMA buffer counts, within the pass marks.
- AGC constants within the stated behaviour; DC filter form.
- The synthetic clip's exact instrumentation, as long as it has a steady 4/4 beat, bass and chord
  changes and a silent tail.
- Code structure inside the files listed.

## Calls made in the conversation (owner's decisions)

- Separate firmware, music-only; patterns stay in `patterns_3d` (option 1 of three).
- Keep Sinric Pro; `min_spiffs` partition for `music_3d` only.
- madmom lite (one network, int8) ported by hand (approach A); non-commercial use of madmom models.
- Idle (no music): steady warm white, fading in after 3 s of quiet.
- Microphone: INMP441.
- Wave style: downbeat band rising from the base, a burst at a random bulb on every beat including
  downbeats, no off-beats, no left/right.
- After the live portal (2026-12-05): a calm show when the beat confidence or the volume is low;
  unsure beats drawn fainter (beat strength from the confidence); a fast fade when the music suddenly
  stops. Approved in the portal, which is the reference.

## Calls made by the designer (correct these if wrong)

- INMP441 on GPIO 26/25/33; silence gate at -60 dBFS; AGC target -20 dBFS, range -20..+40 dB.
- No gamma; burst colour = the bar colour lightened (not random per burst).
- Calm show in silence = exactly WARM, so the owner's steady warm white still holds; the stop gate
  freezes its reference during a stop and releases at 6 dB, so talk after a song does not restart
  the show (both tuned in the portal).
- The downbeat is a revised causal vote (definitions above) with a quality bar, not a literal port.
- Bulb positions: all 450 from `master`'s recalibrated `coordinates.h` (merged); the test fixture keeps
  its own frozen copy.

## Owner's answers after review

- Answered 2026-12-05: idle show = steady warm white (above); microphone = INMP441.

## Review record

- Builder check (fresh subagent) and Codex adversarial review, 2026-12-05. Applied: ESP-IDF I2S driver
  (Arduino's has a fixed ~33 ms DMA depth); sample-clock timestamps and a discontinuity/recovery and
  init-failure policy; the downbeat restated as a revised causal algorithm with one normalisation rule
  and a quality bar; burst strength 1 (what the owner watched); madmom's first-beat rule restated
  (it reports the first candidate after 0.279 s; the earlier "skips the first" wording was wrong);
  AGC that also attenuates, with attack/release; regeneration test optional with a pinned madmom commit
  and model hash; draw-interval and event-age pass marks under WiFi/Sinric/Alexa disturbances; 450
  calibrated bulbs; flash pass mark 85 % (the 70 % mark left ~115 KB, below the estimate).
- Amendment 2026-12-05 (owner request after the live portal): beat confidence, stop gate and calm show
  (section above), tests 6, 9, 10 amended and 11, 12 added. Codex review of the amendment below.
- Codex review of the amendment, 2026-12-05. Applied:
  - a reset policy for every new field on short gaps and full resets, with tests;
  - the release bound set to 25 hops (the 100 ms window has to refill); 2 hops was wrong;
  - the reference pinned to the portal at 5a3e098 (1 s hold);
  - the per-hop schedule stated, and the data-flow diagram corrected;
  - a safe status before the first hop and on capture failure, and a breath that decays rather than
    being assumed 0;
  - capture-time gate edges in the mailbox;
  - a portal trace pinning the twin, and test 12 inputs defined.

  Rejected in part: a portal trace for the calm colours. Their formulas are explicit and are tested
  with hand-computed values.
