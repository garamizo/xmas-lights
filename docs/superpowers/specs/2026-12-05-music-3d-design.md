# Music-reactive tree firmware (`music_3d`)

Project: full design. Spike: `spikes/music_beat/` on this branch (`feat/music-beat`), with the live
player, the lab and the gallery it was judged in.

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
  The firmware is music-only. It reacts to loud speech too (the spike's speech-only clip: ~60
  beats/min); accepted for v1.
- Off-beats, left/right flashes, other styles (tick-tock, fireworks, pulse, sweep): spike only.
- The hand-made BTrack-like tracker as a firmware fallback.
- Predictive firing to cancel latency (see Latency).
- Changing `patterns_3d`, `patterns_1d`, `alexa.h` or their partition tables.
- Calibrating bulbs 400-449 (`coordinates.h` lists 400 positions for `NUM_LEDS` 450; the other 50
  are zero-filled, so they sit at the base and light with the bottom of the band).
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
  -> online DBN forward step (5617 states) -> beat? (min-interval rule) -> silence gate        |
  -> downbeat vote (bass onset + chroma change)                                               |
  -> BeatEvent{t_us, downbeat, strength, period_s} into a single-producer queue -------------+
                                                                                              v
draw loop (core 1, Arduino loop): pop events -> keep last few beats, bar count, last downbeat
  -> wave colours for 450 bulbs at now -> leds[] -> FastLED.show()  (~50-60 frames/s)
alexa.h: Sinric Pro task on core 0 (priority 1), sets FastLED brightness only (as today)
```

### Audio front end (must match madmom exactly where marked =madmom)

- I2S: Arduino-ESP32 3.x `ESP_I2S` (`I2SClass`), standard Philips mode, 44100 Hz, 32-bit slots, mono
  left. INMP441 data is 24-bit left-justified: sample = `(int32 >> 8) / 2^23` as float in [-1, 1).
  DMA buffering of at least 60 ms so core-0 WiFi bursts cannot overrun it.
- DC removal: one-pole high-pass at ~10 Hz (the INMP441 has a DC offset; the filterbank starts at
  30 Hz so this does not change features in the passband). Not in the conformance path (see Tests).
- Level meter: RMS over the last 250 ms of the high-passed, pre-gain signal, in dBFS.
- AGC: gain g so the slow RMS (time constant ~3 s) approaches -20 dBFS (the spike's songs sit near
  there; madmom's `log10(1 + x)` features depend on absolute level). Gain limited to 0..+40 dB, frozen
  while the silence gate is closed. A `-DMIC_GAIN_DB=<n>` flag replaces the AGC with a fixed gain
  (bring-up, and for comparing). The AGC is applied before the ring buffer; conformance tests run with
  gain fixed at 0 dB.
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
- Beat decision (=madmom `process_online`): state = argmax(fwd); a beat when that state's observation
  pointer is 1, reported at `(frame index) / 100` s only if at least `60 / 215` s after the last
  reported beat (madmom's rule, which also skips the very first candidate). Tempo = 60 / (this beat -
  last beat).
- Silence gate (not madmom): a reported beat is dropped while the level meter is below
  `SILENCE_DBFS` (default -60, `-DSILENCE_DBFS=`). The DBN keeps running so it stays locked.
- Beat strength = the network activation at the beat frame (0..1), used for the burst size.

### Downbeat

The spike's `downbeat_vote` (`spikes/music_beat/beatlab.py`), ported, with features recomputed from
this front end so it needs no second STFT:

- At each beat j: bass onset strength = sum over the frames `[j-3, j+2]` of the positive log-magnitude
  difference in bins 30-200 Hz; chroma = per frame, the energy `|X|²` of bins 60 Hz-5 kHz summed into
  12 pitch classes by nearest semitone (A4 = 440 Hz), normalised to sum 1.
- When beat j arrives, beat j-1's vote is complete: `v = 0.5 * bass(j-1) / bass_p90 + 4.0 * (1 - cos(chroma
  mean over [j-2, j-1], chroma mean over [j-1, j]))`, where `bass_p90` is a running 90th percentile
  (or a slow running max) of bass strength. Votes accumulate per bar position for meters 3 and 4 with
  decay 0.85 per bar; meter "auto" picks 3 when its contrast exceeds 1.25 x that of 4 (after 8
  beats); a beat is a downbeat when its position (beat index mod meter) has the most votes (from the
  5th beat on).
- Known weak (spike: downbeat F 0.33 with madmom lite's beats; fails on the electronic track and the
  waltz). The Python twin (`xmas_lights.music`, below) uses the same definitions so the C++ can be
  compared exactly.

### Light show: wave

Exactly the spike's `colors(..., "wave")` (`beatlab.py`), on bulb positions from `coordinates.h`
(int8 x, y, z with z up; only the first 400 rows are calibrated):

- `z_n = z / max(z)`. Bar colour = HSV(hue `XMAS_HUES[bars % 4]`, saturation 0.9), hues
  `[0.0, 0.33, 0.12, 0.58]` (red, green, gold, ice blue); `bars` = downbeats so far. Base glow 0.02
  plus 0.05 x bar colour on every bulb.
- Downbeat band: with `a` = time since the last downbeat and `P` = beat period (last tempo, else the
  median of the last 8 intervals, else 0.5 s): while `a < 1.6 P`, front height
  `h = 0.7 * min(1, a / (1.1 P))`, fade `(1 - a / 1.6P)^1.5`, add
  `fade * (exp(-((z_n - h) / 0.09)^2) + 0.35 * [z_n < h]) * bar colour`.
- Burst on every beat (downbeats too), for the last 3 beats younger than 0.9 s: centre bulb
  `((round(t_ms) * 2654435761) mod 2^32) * N >> 32` (t = the beat's time in ms since boot, N = 400
  calibrated bulbs), radius `32 * (1 - exp(-a / 0.18)) * (0.6 + 0.4 * strength)`, add
  `1.5 * (exp(-((d - r) / 6)^2) * (1 - a / 0.9)^2 + exp(-(d / 8)^2) * exp(-a / 0.08)) * (0.6 * bar colour + 0.4)`
  (d = distance to the centre bulb in coordinate units).
- Clip to [0, 1], scale to 0..255 per channel. `FastLED.setCorrection(TypicalLEDStrip)` as
  `patterns_3d`; brightness from `alexa.h` (`LED_BRIGHTNESS` = Alexa's 100 %, default 255). No gamma in
  v1; tune on the tree.
- Event times on the board are `esp_timer` microseconds of the frame's end; the draw loop renders at
  `now`, so latency = frame-end-to-detection (below) + draw.

### Tasks, timing, memory

- Audio task pinned to core 0, priority 3 (above Sinric Pro's 1, below WiFi's), stack ~8 KB. Draw loop
  is the Arduino loop on core 1 (as `patterns_3d`). Events cross cores through a small FreeRTOS queue
  (depth ~16, non-blocking send; a full queue drops the oldest).
- Budget (estimate, to be measured): per 10 ms hop ~80k float operations (FFT ~25k, filterbank ~1k,
  LSTM ~30k MAC, DBN ~9k, rest small) -> 2-4 ms on core 0. Pass mark: mean < 5 ms, max < 9 ms per hop,
  no I2S overruns over 10 minutes of music.
- RAM: int8 weights ~30 KB, DBN forward vectors 2 x 22 KB, transition tables (float32 + uint16)
  <= 65 KB (less if compacted), FFT and frame buffers ~24 KB: target <= 160 KB. Pass mark: free heap
  after boot (WiFi and Sinric connected) >= 40 KB, printed at boot.
- Flash: pass mark < 70 % of the 1.875 MB slot.

### Latency

Past-only frames make madmom lite report beats ~20 ms after the reference (spike), plus up to 10 ms of
hop alignment and processing, plus one draw frame and `show()` (~15-30 ms): the lights trail the
sound by roughly 40-60 ms. Accepted for v1; lights trailing sound are less noticeable than leading.
A later version may fire early from the DBN's tempo (non-goal now).

### Bring-up and debugging

- Serial (115200) at boot: free heap, partition, mic pins, gain mode.
- `-DMUSIC_DEBUG=1`: once per second, the audio task's mean/max hop time, I2S overruns, level dBFS,
  AGC gain, tempo, beats and downbeats in that second.

### Files

- `Arduino/music_3d/`: `platformio.ini` (`src_dir = .`, `min_spiffs.csv`, the pinned libraries),
  `music_3d.ino` (setup, draw loop, wave), `beat_tracker.h/.cpp` (front end, network, DBN, downbeat;
  no Arduino or FreeRTOS includes, so the host can compile it), `audio_task.h/.cpp` (I2S, AGC, gate,
  queue; board only), `model_data.h` (generated: weights, scales, filterbank, DBN tables, licence and
  attribution comment, source model and exporter version). Includes `../patterns_3d/coordinates.h`
  and `../common/alexa.h`.
- `src/xmas_lights/music.py`: the Python twin and exporter. `export_header(path)` writes
  `model_data.h` from madmom; `golden(path)` writes the test fixture; `downbeat_vote` and
  `wave_colors` twins matching the C++ definitions above. Imports madmom lazily (only the exporter
  and `golden` need it). CLI: `xmas-music-export [--header PATH] [--golden PATH]`.
- `tests/data/music_golden.npz` (committed, small): a deterministic synthetic 12 s clip (generated
  from a seed by `music.py`: kick/snare/hat pattern at 128 bpm in 4/4 with a bass line and chord
  changes every bar, then 2 s of near-silence), and for it madmom's per-frame features (162), the int8
  network's activations, the DBN's beat frames, the downbeat flags, and wave colours at a few hundred
  instants.
- `tests/test_music_3d.py`: host compile of `beat_tracker.cpp` with `c++` (skipped without a compiler,
  like `test_blinkcode.py`) plus a small C++ driver; Python-only tests of `music.py`.
- `justfile`: `lights-music *args` (like `lights-3d`), and `just pio` lists `music_3d` and its flags.
- `pyproject.toml`: an optional extra `music = ["librosa"]`; madmom documented as a manual git install
  (it does not build with the normal isolation). `xmas-music-export` script entry.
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
6. Wave: C++ colours vs `music.wave_colors` at the fixture's instants: max abs error < 1e-3 (0..1).
7. Exporter round trip (Python only): `model_data.h` parses back to the same tensors; regenerating
   from madmom reproduces the committed header byte for byte.
8. Accuracy (not CI, documented command): the spike's evaluation on the five songs and two mixes,
   run through the C++ via the host driver, beat F within 0.02 of the spike's 0.88.
9. On the board (manual, recorded in the plan's checklist): build and flash, boot report within the
   RAM/flash pass marks, `MUSIC_DEBUG` within the CPU pass marks for 10 minutes of music, beats
   visibly in time from 2-3 m away, Alexa on/off and dimming still work.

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
- Wave style: downbeat band rising from the base, a burst at a random bulb on every beat including
  downbeats, no off-beats, no left/right.

## Calls made by the designer (correct these if wrong)

- INMP441 on GPIO 26/25/33; silence gate at -60 dBFS; AGC target -20 dBFS.
- No gamma; burst colour = the bar colour lightened (not random per burst).
- Bulbs 400-449 are drawn from their zero coordinates (base), not blanked.
