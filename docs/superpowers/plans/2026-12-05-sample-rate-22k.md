# 22 kHz Tracker Input Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the beat tracker's input stage at 22,000 Hz (220-sample hops, 1024-sample frames) in both
firmwares, the PC live portal and the Python twin, keeping the network and DBN at 100 frames/s.

**Architecture:** One header holds the rate and hop. Everything else derives from it, and the generated
`model_data.h` is checked against it. The exporter builds madmom's filterbank for 22 kHz bins (74 bands)
with the window gain 2 folded in. The network's top 7 inputs stay zero. The golden fixture is regenerated
from madmom's processors configured explicitly for 22 kHz.

**Tech Stack:**
- C++17: ESP32 Arduino 3.3 / pioarduino, and the host g++ test drivers.
- Python 3.12: numpy, madmom at the pinned commit, pytest.
- Plain JS page, node tests.

**Spec:** `docs/superpowers/specs/2026-12-05-sample-rate-22k-design.md`

## Global Constraints

- **Rates and sizes:** `kRate` 22000, `kHop` 220, `kFrame` 1024, `kBins` 512. `kBands` stays 81 and
  `kFeatures` 162. `kLiveBands` is 74: bands 74..80 are always 0, in the spectrum and in the difference.
- **Window gain:** Hann x 2 (= 2048 / 1024), folded into the exported `fb_w`. No other consumer is scaled:
  the bass sum reads the features, chroma is normalised, and level/AGC/gates work in the time domain.
- **Filterbank:** madmom `LogarithmicFilterbank` on `fft_frequencies(512, 22000)` with the processor's
  settings (12/octave, fmin 30, fmax 17000, fref 440, norm, unique). There must be exactly 74 bands, each
  centre within 60 cents of its 44.1 kHz counterpart, mapped to inputs 0..73 in order.
- **Per-sample constants derive from `kRate`:**
  - DC high-pass at 10 Hz: `exp(-2 pi 10 / kRate)`;
  - `kShortGapMax = kRate` (1 s);
  - the level-reference decay `3.0 * kHop / kRate`;
  - the bench's kick period `kRate / 2` and envelope `kRate / 20`.
- **Unchanged:** the network weights and the DBN tables. `model_data.h` is regenerated, never hand-edited.
- **Portal:**
  - `kMaxFrameSamples` 1024, page frames 440 samples (20 ms), shed threshold 5500 samples (250 ms);
  - `kHopQueueDepth` 16;
  - the page's spectrum tops out at `min(16000, sampleRate / 2)`.
- **Tests:** literals are converted by intent (durations stay durations, partial hops stay partial, loss
  counts keep their hop fraction, frame-size boundaries follow `kMaxFrameSamples`). Use `music.SR` and
  `music.HOP` where a test can import them.
- **Process:**
  - Commit messages end with the session's attribution lines.
  - `Arduino/common/credentials.h` is never committed.
  - The full suite (`.env/bin/pytest -q`) runs once on the final head.

## Review Focus

1. **A page left open from before the reflash** streams 44.1 kHz into a 22 kHz board. Its frames still fit
   the size limit, so the beats would silently be wrong. Expected: the board refuses the session and the
   page says to reload. → Task 3, `test_ws_rate_query`: the page connects to `/ws?rate=22000`, and the board
   refuses an upgrade without it.
2. **The portable FFT at 512 points writing out of bounds** (the bit reversal is hard-coded for 10 bits).
   Expected: correct spectra, and no out-of-bounds write even when values happen to match. → Task 1,
   `test_fft_portable_sanitized`.
3. **A spectrum of the wrong scale** (the gain lost or doubled somewhere). Expected: a tone gives the same
   band level at 22 kHz as at 44.1 kHz. → Task 1, `test_window_gain_matches_44k`.
4. **A browser that will not run a 22,000 Hz AudioContext** (it gives 44.1 or 48 kHz). Expected: the page
   refuses, naming 22000 Hz. → Task 3, `test_page_rate` cases.
5. **A firmware built against a stale `model_data.h`** (44.1 kHz tables). Expected: a compile error, not
   wrong beats. → Task 1: static_asserts on `model::kRate`, `kHop`, `kFrame`, `kNumBins`,
   `kNumLiveBands`.

---

### Task 1: The core at 22 kHz (rate header, exporter, twin, fixture, C++ tracker, FFT, PC portal)

This is one task because the generated header and the fixture tie the Python and C++ sides: no part can
switch alone with the suite green.

**Files:**
- Create: `Arduino/music_3d/audio_rate.h`
- Modify:
  - `src/xmas_lights/music.py` (constants, `export_tables`, `write_header`/`_header_tables`, `frontend`,
    `synth_clip`, `golden`, `portal_traces` docstring)
  - `Arduino/music_3d/model_data.h` (regenerated)
  - `tests/data/music_golden.npz` (regenerated)
  - `Arduino/music_3d/beat_tracker.h`, `Arduino/music_3d/beat_tracker.cpp`, `Arduino/music_3d/fft.h`
  - `spikes/music_beat/live_server.py`, `spikes/music_beat/live.html`
  - `tests/music_host.cpp`, `tests/test_music_3d.py`

**Interfaces:**
- Produces:
  - `audio_rate.h`: `namespace music { constexpr int kRate = 22000; constexpr int kHop = 220; }`. It has no
    includes and is host-compilable. `beat_tracker.h` includes it and drops its own `kHop`. Tasks 2 and 3
    include it.
  - `model_data.h` gains `model::kRate`, `model::kNumLiveBands` (74); `fb_start`, `fb_len` have 74
    entries.
  - `music.py`:
    - constants `SR = 22000`, `HOP = 220`, `FRAME = 1024`, `NBINS = 512`, `NBANDS = 81`,
      `NBANDS_LIVE = 74`, `WINDOW_GAIN = 2.0`;
    - `EXPORTER_VERSION = 3`;
    - `reference_features(x) -> np.ndarray (T, 162) float32`: the explicit madmom chain on `WINDOW_GAIN * x`,
      padded.

- [ ] **Step 1: Write the failing tests** (in `tests/test_music_3d.py`)

```python
def test_rate_constants():
    t = music.parse_header(MODEL_H)
    assert (music.SR, music.HOP, music.FRAME, music.NBINS) == (22000, 220, 1024, 512)
    assert int(t["kRate"]) == 22000 and int(t["kNumLiveBands"]) == 74 and len(t["fb_start"]) == 74

@needs_madmom
def test_filterbank_bands_match_44k():
    # 74 bands, each centre within 60 cents of the 44.1 kHz bank's band with the same index
    c22 = music.export_tables()["band_centre_hz"]
    c44 = <madmom LogarithmicFilterbank on fft_frequencies(1024, 44100), same settings>.center_frequencies
    assert len(c22) == 74
    assert np.abs(1200 * np.log2(c22 / c44[:74])).max() < 60

@needs_madmom
def test_window_gain_matches_44k():
    # a 1 kHz tone at -20 dBFS, 1 s: the twin's 22 kHz log-spectrum vs madmom's 44.1 kHz chain, bands 0..73
    # of the steady frames (after the first 1024 samples)
    assert np.abs(spec22[steady, :74] - spec44[steady, :74]).max() < 0.05
    assert (feats22[:, 74:81] == 0).all() and (feats22[:, 81 + 74:] == 0).all()

def test_fft_portable_sanitized(tmp_path):
    # music_host built with -fsanitize=address,undefined; "fft" mode on 20 random 1024-sample frames
    # matches numpy (same tolerance as test_fft_matches_numpy) and exits 0
```

`MODEL_H`/`needs_madmom` are the module's existing names, if it has them. Otherwise add them next to the
existing fixtures. `music.build_host` gains a keyword `extra_flags=()` for the sanitizer build.

- [ ] **Step 2: Run them and see them fail**

Run: `.env/bin/pytest -q tests/test_music_3d.py -k "rate_constants or filterbank_bands or window_gain or sanitized"`
Expected: FAIL. The constants are still 44100, and the sanitizer flags the 10-bit reversal once the size
changes.

- [ ] **Step 3: The Python side**

- `export_tables()`:
  - builds the filterbank from `fft_frequencies(NBINS, SR)`, multiplies `fb_w` by `WINDOW_GAIN`, and
    asserts 74 bands and the 60-cent bound. Note: the bound is checked against the 44.1 kHz bank computed
    on the spot.
  - It stops asserting that the framing processor of `_madmom_lite()` matches `(FRAME, HOP)`. That
    processor stays at 44.1 kHz. It still reads `num_bands`/`fmin`/`fmax`/`fref`/`norm_filters`/
    `unique_filters` from it.
  - `chroma_pc` covers `NBINS` bins at `SR / FRAME` Hz per bin.
  - `bass_bands` comes from the new centres.
- `write_header()` emits `kRate`, `kNumLiveBands` and the sizes from the new constants. `_LAYOUT` says
  "74 bands, inputs 74..80 zero, weights include the window gain 2".
- `frontend()` fills bands `0..NBANDS_LIVE-1` and leaves the rest zero (`np.hanning(FRAME)` unchanged: the
  gain is in `fb_w`).
- `reference_features(x)` is the madmom chain from the spec's "Golden fixture" section. `golden()` uses it
  in place of `proc.processors[0]`, then `proc.processors[1]` (the network) as today. `synth_clip` renders
  at `SR`.
- `live_server.py` and `live.html` follow `music.SR`/`HOP`/`FRAME`:
  - the docstring;
  - `AudioContext({sampleRate: 22000})`;
  - the `441 / 44100` hop time becomes the hop and rate the server sends. Add `"rate"` and `"hop"` to its
    hello message if it has none; otherwise use the existing fields.
- Regenerate: `.env/bin/xmas-music-export --header Arduino/music_3d/model_data.h`, then the fixture by the
  module's documented route (`golden(path, spike=..., bulbs=<existing fixture's bulbs>, portal=portal_traces)`,
  as `main()` does).

- [ ] **Step 4: The C++ side**

- `audio_rate.h` as in Interfaces.
- `beat_tracker.h`: `kFrame` 1024, `kBins` 512, `kLiveBands` 74.
- `beat_tracker.cpp`:
  - static_asserts add `kRate == model::kRate` and `kLiveBands == model::kNumLiveBands`;
  - the band loop (`FrontEnd`, line ~70) runs to `kLiveBands`, and bands `kLiveBands..kBands-1` are 0 in
    the spectrum and the difference;
  - `kDcAlpha`, `kShortGapMax` and the `3.0 * kHop / 44100.0` decay derive from `kRate`, with
    `static_assert(kDcAlpha > 0.99714f && kDcAlpha < 0.99716f)`;
  - comments that say 441/2048/44100 are updated.
- `fft.h`:
  - `kN = music::kFrame`, or its own constant plus a static_assert in `beat_tracker.cpp`;
  - static_assert that `kM` is a power of two;
  - the bit reversal over `log2(kM)` bits (a constexpr helper);
  - comments.
- `tests/music_host.cpp`: literals per Global Constraints.

- [ ] **Step 5: Convert `tests/test_music_3d.py`'s literals** (Global Constraints: by intent). The gap-span
  and clock tests (lines ~985-1000, `sample_clock`) stay at 44.1 kHz until Task 2.

- [ ] **Step 6: Run**

Run: `.env/bin/pytest -q tests/test_music_3d.py tests/test_music_portal.py`
Expected: `test_music_3d.py` all pass. `test_music_portal.py`: failures only where it assumes 441-sample
hops in the portal. Task 3 owns those, so note the count and move on.
Also: `(cd Arduino/music_3d && pio run -s)` exits 0.

- [ ] **Step 7: Commit**

```bash
git add Arduino/music_3d src/xmas_lights/music.py tests/data/music_golden.npz tests/music_host.cpp \
  tests/test_music_3d.py spikes/music_beat/live_server.py spikes/music_beat/live.html
git commit -m "feat(music): tracker input at 22 kHz: 220-sample hops, 1024-sample frames, madmom 22 kHz filterbank"
```

### Task 2: `music_3d` I2S and the sample clock at 22 kHz

**Files:**
- Modify: `Arduino/music_3d/sample_clock.h`, `Arduino/music_3d/audio_task.cpp`,
  `Arduino/music_3d/audio_task.h` (comments), `tests/test_music_3d.py` (clock and gap-span tests),
  `tests/music_host.cpp` (`clock`, `gapspan` modes).

**Interfaces:**
- Consumes: `audio_rate.h` (`music::kRate`, `music::kHop`).

- [ ] **Step 1: Convert the clock and gap-span tests by intent.** For example, `test_gap_span`'s
  expectation becomes:

```python
assert got == [0, 660, 660, 110, 440, 220, 3_600 * 22_000 - 220, 2**31 - 1]
# 3 buffers lost = 3 hops = 660; 15 ms -> 330 samples - 220 = 110; the counted floor 882 -> 440
# (two hops); the restarted clock's counted samples 441 -> 220 (one hop)
```

  The inputs change with them: lost counts of 3 hops are 660, and so on. Durations stay in microseconds.

- [ ] **Step 2: Run them: they fail** (`.env/bin/pytest -q tests/test_music_3d.py -k "clock or gap_span"`).

- [ ] **Step 3: Implement.**
  - `sample_clock.h`: `kClockRate = music::kRate`, `kHopSamples = music::kHop` (include `audio_rate.h`).
    Fix the comments, and check that the 32 x 32 multiply in the period arithmetic (comment at line ~39)
    still cannot overflow at the new rate.
  - `audio_task.cpp`: `I2S_STD_CLK_DEFAULT_CONFIG(music::kRate)`, `kDmaFrames = music::kHop`, still 8 DMA
    buffers (80 ms); comments.

- [ ] **Step 4: Run them: they pass.** Then `(cd Arduino/music_3d && pio run -s)` exits 0.

- [ ] **Step 5: Commit** (`feat(music_3d): I2S and sample clock at 22 kHz`).

### Task 3: `music_portal` at 22 kHz (stream, page, queue, bench, smoke client)

**Files:**
- Modify:
  - `Arduino/music_portal/stream_hops.h`, `net_audio.h` (`kHopQueueDepth` 16), `portal_core.h/.cpp`,
    `portal_server.cpp`, `portal.html`, `music_portal.ino` (bench kicks, comments);
  - `tests/portal_host.cpp`, `tests/test_music_portal.py`, `tests/test_portal_page.py`,
    `tests/portal_smoke.py`.

**Interfaces:**
- Consumes: `audio_rate.h`.
- Produces: `bool portal::ws_rate_ok(const char* query)` in `portal_core.h`. It is true only when the query
  string has `rate=<music::kRate>` as one of its `&`-separated parameters.

- [ ] **Step 1: Write the failing tests**
  - `test_music_portal.py::test_ws_rate_query`:
    - through a new `portal_host` mode `rateq`, which prints 1/0 per input line;
    - true: `"rate=22000"`, `"x=1&rate=22000"`;
    - false: `""`, `"rate=44100"`, `"rate=220000"`, `"rate=22000x"`.
  - `test_music_portal.py`: frames of 1024 samples are accepted and 1025 refused (converted from the 2048
    boundary). Hop boundaries are multiples of 220.
  - `test_portal_page.py`:
    - `rateOk(22000)` is true, `rateOk(44100)` and `rateOk(48000)` false;
    - the refusal text names 22000 Hz;
    - the spectrum's top frequency is 11000 at 22000 Hz;
    - the WebSocket URL ends in `/ws?rate=22000`;
    - the frame size is 440, the shed threshold 5500.
  - The other literals are converted by intent (Global Constraints).

- [ ] **Step 2: Run them: they fail** (`.env/bin/pytest -q tests/test_music_portal.py tests/test_portal_page.py`).

- [ ] **Step 3: Implement.**
  - `stream_hops.h`: `kHop`/`kRate` from `audio_rate.h`, `kMaxFrameSamples` 1024; comments.
  - `portal_server.cpp`: the `/ws` upgrade calls `ws_rate_ok` on the request's query
    (`httpd_req_get_url_query_str`). On refusal it answers HTTP 400 "reload the page: the board now runs
    at 22000 Hz" and starts no session.
  - The page:
    - when the socket fails before open, it shows "reload the page" if the board answered 400;
    - otherwise its existing reconnect message;
    - `RATE`, `rateOk`, the frame and shed sizes and the WebSocket URL as tested;
    - the spectrum's top frequency is `min(16000, ac.sampleRate / 2)`, and the label "30 Hz - 11 kHz" is
      computed from it.
  - `music_portal.ino`'s bench kicks: period `music::kRate / 2`, envelope `music::kRate / 20`.
  - `net_audio.h`: `kHopQueueDepth` 16; its comment gives the bytes (16 x sizeof(Hop)).
  - `portal_smoke.py`: `RATE = 22000`, `FRAME = 440`, URL `/ws?rate=22000`. Add a check that a socket
    without the query is refused.

- [ ] **Step 4: Run them: they pass.** Also: `node` page tests via pytest, and
  `(cd Arduino/music_portal && pio run -s)` exits 0. The `-DTRACKER_PROFILE` build exits 0 too.

- [ ] **Step 5: Commit** (`feat(portal): stream at 22 kHz; the board refuses pages of another rate`).

### Task 4: Accuracy acceptance and docs

**Files:**
- Create: `spikes/music_beat/compare_rates.py`.
- Modify: `CLAUDE.md`, `README.md`, `docs/superpowers/specs/2026-12-05-music-portal-design.md` (rate,
  hop, memory table, hop queue).

- [ ] **Step 1: `compare_rates.py [--music DIR]`** (default `spikes/music_beat/music`):
  - builds the 44.1 kHz `music_host` from master (`git archive master Arduino/music_3d tests/music_host.cpp`
    into a temp dir) and the 22 kHz one from the worktree;
  - runs `track` mode on each track, decoded by ffmpeg at each host's rate;
  - prints the spec's table (beats, F +-70 ms, BPM) and the mean F.

- [ ] **Step 2: Run it.** Expected (spec Acceptance 2): mean F >= 0.98, every track >= 0.95, tempo within
  2 BPM. If it misses, stop and report to the user with the table. Do not tune.

- [ ] **Step 3: Docs.**
  - CLAUDE.md:
    - `music_3d` 22 kHz I2S, 220-frame DMA buffers;
    - `music_portal` "int16 mono 22 kHz", `/ws?rate=22000`;
    - the madmom framing gotcha becomes `zeros(219) ++ x`, frame i ends at sample i*220.
  - README: the page's numbers and "44.1 kHz" mentions.
  - The portal spec: the memory table (measured on the board in Task 5) and the hop queue back to 16.

- [ ] **Step 4: Full suite once:** `.env/bin/pytest -q`. Expected: all pass.

- [ ] **Step 5: Commit** (`docs(music): 22 kHz; rate comparison script`), with the table in the message.

### Task 5: Board acceptance (with the user; controller only)

- [ ] Flash the `-DTRACKER_PROFILE` build over USB; read the bench. Expected: front half <= 2.0 ms, FFT
  difference vs portable at most 1e-5 of the peak.
- [ ] Flash the normal build with `-DLED_BRIGHTNESS=64`. Read the boot report: free heap after server start
  at least 75 KB (today's 65 KB + 10 KB).
- [ ] `tests/portal_smoke.py http://<ip>/` over USB, then a 10 s stream:
  - 0 overruns, 0 discontinuities, draw >= 45 fps;
  - the takeover check is the known pre-existing failure.
- [ ] Record the numbers in the portal spec's memory table. Commit.
- [ ] The user streams from the phone on the tree's supply.
