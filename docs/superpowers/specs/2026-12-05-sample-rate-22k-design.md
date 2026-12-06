# 22 kHz tracker input: design

Status: proposed (2026-12-05). Branch `feat/sample-rate`.

## Why

On the board, the tracker plus WiFi plus the LEDs barely fit. Splitting the tracker over the two cores
(merged, 6097d60) fixed the overrun, but both budgets stay tight:
- **Heap.** WiFi's receive buffers ran out mid-stream when the free heap after server start fell by ~12 KB
  (to ~55 KB, largest block 11.7 KB). The split build sits at ~65 KB / 21.5 KB, with the hop queue cut from
  16 to 8 hops to get there.
- **Core 0.** The front half (~3.0 ms per 10 ms hop) shares the core with WiFi, lwIP and the http server,
  which receive ~88 KB/s of audio.

The owner asked for a lower sample rate with a whole number of samples per hop ("do whatever gives a fixed
sampling window").

Halving the rate:
- halves the audio traffic and every audio buffer (hop queue, receive buffer, the front end's ring, the FFT);
- roughly halves the front half's time.

The LSTM and the DBN (the back half, ~6 ms on core 1) do not change: they run per 10 ms frame, whatever the
rate.

## Goals

- The tracker's input stage runs at 22,000 Hz:
  - 220-sample hops, exactly 10 ms (the network and the DBN keep their 100 frames/s);
  - 1024-sample frames (46.5 ms; trained on 2048 at 44.1 kHz = 46.4 ms).
- Beats stay as at 44.1 kHz on the spike tracks. Measured in step 1 (below): agreement F >= 0.97 on each
  track, mean 0.991.
- Both firmwares use the one rate: `music_portal` (phone stream) and `music_3d` (I2S mic). Their core
  (`beat_tracker.*`, `fft.h`, `model_data.h`) is shared, and a second rate would mean two filterbanks, two
  golden fixtures and rate-parameterised tests. `music_3d` runs the whole tracker on one core next to WiFi,
  so it gains the most. It has never run on a board (no mic yet), so nothing measured is lost.
- The PC live portal (`spikes/music_beat/live_server.py`, `just live-portal`) moves too. It builds its
  pipeline from `music.SR/HOP/FRAME` and the shared header, so it cannot stay at 44.1 kHz by being left
  alone, and the fixture's portal traces (`music.portal_traces`) come from it. Its page captures at
  22,000 Hz, and any 44100 literal in it follows `music.SR`.
- The freed heap restores the portal's hop queue to 16 hops (160 ms of network jitter, as designed). The
  queue's bytes are about the same as 8 hops at 44.1 kHz.

## Non-goals

- No retraining. The network, its int8 weights and the DBN tables are unchanged.
- No runtime rate choice: the rate is a compile-time constant.

## Anti-goals

- Beat accuracy lost without being measured. The conformance chain must stay madmom-referenced: madmom's own
  processors, configured for 22 kHz, are the reference. Hand-rolled numpy is not.
- A silent level mismatch. The network was trained on spectra of 2048-sample frames, so the gain below is
  required, not cosmetic.

## Step 1: the measurement (done, scratch only)

Script: `scratchpad/sr/real22k.py` (not committed).
- Its generalised numpy front end reproduces `music.frontend` exactly at 44.1 kHz (max diff 0).
- At 22 kHz it uses:
  - frames ending at sample i*220, Hann window x 2;
  - madmom's `LogarithmicFilterbank` built for 22 kHz bins (12/octave, fmin 30, fmax 17000, norm, unique),
    which gives 74 bands;
  - each band fed to the network input with the nearest centre: inputs 0..73, the top 7 (11.2..15.8 kHz)
    zero.
- Then the shipped int8 network and online DBN (C++ host, `net` and `dbn` modes) run on both rates.
- Audio: the 8 spike tracks, decoded by ffmpeg at each rate.

| track | beats 44.1k | beats 22k | F (+-70 ms) | BPM 44.1k / 22k |
|---|---|---|---|---|
| choice | 55 | 55 | 1.000 | 136.4 / 136.4 |
| fishin | 359 | 357 | 0.994 | 176.5 / 176.5 |
| nutcracker | 201 | 203 | 0.985 | 109.1 / 109.1 |
| nutcracker + talking | 205 | 200 | 0.978 | 108.1 / 107.1 |
| sweetwaltz | 121 | 121 | 1.000 | 150.0 / 150.0 |
| talk | 57 | 56 | 0.973 | 81.6 / 82.2 |
| vibeace | 116 | 116 | 1.000 | 130.4 / 130.4 |
| vibeace + talking | 109 | 108 | 0.995 | 130.4 / 130.4 |

Variants rejected:
- **Window gain 1:** F falls to 0.65..1.00 (talk 0.654, nutcracker + talking 0.744). Spectra of a frame half
  as long are half as large, for tones and for noise alike, since the bin spacing is the same.
- **The shipped 44.1 kHz filterbank cut at bin 512** (no new filterbank): mean F 0.984 against 0.991.

madmom's own 22 kHz filterbank moves three band centres (666 Hz by 52 cents, 1117 Hz by 29, 2642 Hz by 10).
That is the price of bins 0.23 % narrower. It measured better anyway.

## Design

### Constants (one place each)

- `beat_tracker.h`: `kRate` 22000, `kHop` 220, `kFrame` 1024, `kBins` 512. `kBands` stays 81, the network's
  input count, and `kFeatures` stays 162. New: `kLiveBands` 74, the bands the filterbank fills; bands 74..80
  are always 0, in the spectrum and in the difference.
- `model_data.h` (generated) carries `kRate`, `kHop`, `kFrame`, `kNumBins` and the live band count.
  `beat_tracker.cpp`'s static_assert checks them.
- Per-sample constants derive from `kRate`:
  - the DC filter's `kDcAlpha = exp(-2 pi 10 / kRate)`;
  - `kShortGapMax = kRate` (1 s);
  - the level reference decay `3.0 * kHop / kRate`.
  Today all three are written for 44100. Per-hop and per-frame constants stay as they are.

### Window gain

The front end weighs each frame by Hann x `kWindowGain` = 2048 / 1024 = 2. This keeps spectral magnitudes
at the training level: for a tone, sum(w) doubles back to 1024; for noise, sum(w^2) x rate stays the same
within 0.2 %. The exporter folds the gain into the filterbank weights `fb_w`, so the C++ costs nothing.

Every consumer was checked:
- The bass onset sums the positive differences of the features, so it already sees the gain through
  `fb_w`. No further gain: a gain before `log10(1 + s)` is not a scale of the differences, and this is the
  quantity the 44.1 kHz design saw.
- Chroma reads raw magnitudes and normalises them (`e[c] / total`), so it is gain-free.
- Level, AGC, the silence gate and the stop gate work on the time-domain hop before the front end: unscaled.
- The page's spectrum is the browser's own analyser, unrelated to the firmware's gain.

### Exporter and Python twin (`music.py`)

- `SR` 22000, `HOP` 220, `FRAME` 1024, `NBINS` 512, `NBANDS` 81, `NBANDS_LIVE` 74.
- The filterbank comes from madmom for `fft_frequencies(512, 22000)`, with the processor's settings (as
  today), times the window gain. The exporter asserts that it has 74 bands and that each band's centre is
  within 60 cents of its 44.1 kHz counterpart. Bands map to inputs in order: the measured nearest-centre map
  is the identity 0..73.
- The chroma table covers the 512 bins. `bass_bands` is recomputed from the new centres.
- `frontend()` (the twin) follows the constants.

### Golden fixture and conformance

- `synth_clip` renders at `SR`.
- Reference features: madmom's processors built explicitly:
  - `FramedSignalProcessor(frame_size=1024, hop_size=220, origin='online')`;
  - STFT;
  - `FilteredSpectrogramProcessor` with the logarithmic filterbank;
  - log (mul 1, add 1);
  - positive difference.
  They run on 2 x clip (the gain; linear before the STFT), then the 74 bands are padded to 81 (spectrum
  and difference, in madmom's [spec, diff] layout).
- madmom's `RNNBeatProcessor` hard-codes 44.1 kHz and 2048-sample online frames, so the reference skips
  its preprocessing and feeds the explicit chain's features to the network (`_madmom_lite`'s network,
  which is unchanged). Checked against the pinned madmom: the chain gives 74 bands, 148 columns, before
  padding.
- Reference activations, beats and the rest of the chain: as today (the quantised network, the online DBN).
- Regenerate `tests/data/music_golden.npz` and `model_data.h`. The portal traces are regenerated with it.
- The conformance framing note in CLAUDE.md becomes `zeros(219) ++ x`.

### Front end and FFT (`fft.h`)

- `kN` = `kFrame`: a 1024-point real FFT, i.e. 512 complex points, on both paths (portable, and ESP-DSP on
  the board). The static tables halve (ESP-DSP path: ~20 KB to ~10 KB of RAM).
- The portable path's bit reversal is written for 10 bits (literals `10` and `9`, `fft.h`). It must use
  log2(kM) bits; with 512 points the literals would write out of bounds. A static_assert ties `fft::kN` to
  `music::kFrame` and checks that kM is a power of two. The existing NumPy FFT comparison
  (`test_music_3d.py`) stays and runs at the new size.
- The `TRACKER_PROFILE` bench reports the ESP-DSP vs portable difference, as now. Its synthetic kicks are
  written in 44.1 kHz samples (`% 22050` for a 0.5 s period, a 2205-sample envelope, `music_portal.ino`):
  they derive from `kRate` (period `kRate / 2`, envelope `kRate / 20`), so the workload stays 120 BPM with
  50 ms kicks.

### `music_3d` (I2S)

- I2S clock 22000 Hz. DMA buffers of 220 frames, 8 of them: the same 80 ms of slack.
- `sample_clock.h`: `kClockRate` and `kHopSamples` follow `kRate` and `kHop`. They come from the tracker's
  constants, not new literals.
- The INMP441 supports 22 kHz: its datasheet range is 7.8..50 kHz.

### `music_portal` (stream)

- Protocol: unchanged layout, int16 mono at 22,000 Hz. The page creates `AudioContext({sampleRate: 22000})`
  and refuses any other rate, with the message updated. Chrome resamples the mic to the context rate.
- `stream_hops.h`: `kHop` 220, `kRate` 22000, `kMaxFrameSamples` 1024 (the page sends ~20 ms = 440 samples).
  The receive buffer halves to ~2 KB.
- The page's shed threshold stays 250 ms (5500 samples). Its constants follow `RATE`.
- `kHopQueueDepth` goes back to 16. Hop size 220 x 2 + metadata gives ~7.6 KB, about today's 8 x 912.
- The stats JSON and the page show ms where they do today. Sample counts (`processed`, positions) are at
  22 kHz.
- The page's spectrum (the browser's analyser, "30 Hz - 16 kHz") stops at the context's Nyquist, 11 kHz:
  its top frequency becomes `min(16000, sampleRate / 2)`, and its label says so.
- `tests/portal_smoke.py` (the board protocol check) sends `RATE = 44100` in 882-sample (20 ms) frames.
  Those frames would still pass the new 1024-sample limit, so the mistake would be silent. It moves to
  22,000 Hz and 440-sample frames.

### Tests with their own clocks

Regenerating the fixture does not reach the literals in the tests. Every 44100, 441, 882, 2048 or 1024-bin
literal in `tests/test_music_3d.py`, `tests/test_music_portal.py`, `tests/test_portal_page.py`,
`tests/music_host.cpp` and `tests/portal_host.cpp` is converted by intent, not by search and replace:
- durations stay durations (1 s = `kRate` samples);
- a partial hop stays partial;
- loss counts stay whole hops or the same fraction of one;
- frame-size boundaries move to the new `kMaxFrameSamples`.
Where a test can import the constant (`music.SR`, `music.HOP`), it does.

### Docs

CLAUDE.md, README and the portal spec: the rate, the hop, and "44.1 kHz" wherever it describes the
firmware.

## Acceptance

1. Host: the full suite passes on the regenerated fixture. The C++ front end matches madmom's 22 kHz chain
   within today's tolerances.
2. Accuracy: `real22k.py`'s table, rerun through the real C++ tracker (`music_host track` at 22 kHz)
   against the 44.1 kHz C++ tracker at master: mean F >= 0.98, each track >= 0.95, the same tempo within
   2 BPM. The result goes in the commit message.
3. Board, portal firmware. The `TRACKER_PROFILE` build is the isolated timing (no WiFi, no LEDs, then it
   halts); the streaming checks use the normal build over USB:
   - front half <= 2.0 ms in the bench;
   - free heap after server start at least 10 KB above today's 65 KB;
   - no overruns or discontinuities over a 10 s stream;
   - draw >= 45 fps.
4. Both firmwares build. `music_3d` is not board-tested (no mic).

## Left to the builder

- Whether the bass sum needs the window gain (see "Window gain").
- The order of the work. Suggested: exporter and twin first (they define the tables), then the C++ core and
  host tests, then the firmwares, page and docs.
