# 22 kHz Tracker Input Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the beat tracker's input stage at 22,000 Hz (220-sample hops, 1024-sample frames) in both
firmwares, the PC live portal and the Python twin, keeping the network and DBN at 100 frames/s.

**Architecture:** One header holds the rate and hop. Everything that consumes audio derives from it, and
the generated `model_data.h` is checked against it. The exporter builds madmom's filterbank for 22 kHz bins
(74 bands) with the window gain 2 folded in. The network's top 7 inputs stay zero. The golden fixture is
regenerated from madmom's processors configured explicitly for 22 kHz.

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
  - the page's spectrum tops out at `min(16000, sampleRate / 2)`;
  - the ms it shows convert samples at `RATE / 1000`.
- **Tests:** literals are converted by intent (durations stay durations, partial hops stay partial, loss
  counts keep their hop fraction, frame-size boundaries follow `kMaxFrameSamples`). Use `music.SR` and
  `music.HOP` where a test can import them.
- **Tracks:** the 8 tracks (`beatlab.SONGS`) live in the main checkout,
  `/home/garamizo/xmas-lights/spikes/music_beat/music/` (gitignored; absent from the worktree).
- **Process:**
  - Commit messages end with the session's attribution lines.
  - `Arduino/common/credentials.h` is never committed.
  - The full suite (`.env/bin/pytest -q`) runs once on the final head.

## Review Focus

1. **A page left open from before the reflash** streams 44.1 kHz into a 22 kHz board. Its frames still fit
   the size limit, so the beats would silently be wrong. Expected: the board never runs a session for it,
   and the live session (if any) is not taken over. → Task 2.
   - The new page connects to `/ws?rate=22000`.
   - esp_http_server completes the WebSocket handshake before the handler runs, and a browser cannot read
     a failed handshake's HTTP status. So the board checks the query on the handshake call and, on a
     mismatch, closes with code 4002 ("wrong sample rate: reload the page") before `start_session`.
   - The new page shows that text on 4002. An old page shows its own generic close message: that is
     accepted.
   - Tested by the `ws_rate_ok` parser (host) and a `portal_smoke.py` check: a socket without the query is
     closed with 4002, and a live session keeps streaming.
2. **The portable FFT at 512 points writing out of bounds** (the bit reversal is hard-coded for 10 bits).
   Expected: correct spectra, and no out-of-bounds write even when values happen to match. → Task 1,
   `test_fft_portable_sanitized`.
3. **A spectrum of the wrong scale** (the gain lost or doubled somewhere). Expected: a tone gives the same
   level in its band at 22 kHz as at 44.1 kHz. → Task 1, `test_window_gain_folded` and
   `test_window_gain_matches_44k`.
4. **A browser that will not run a 22,000 Hz AudioContext** (it gives 44.1 or 48 kHz). Expected: the page
   refuses, naming 22000 Hz. → Task 2, `test_portal_page.py`.
5. **A firmware built against a stale `model_data.h`** (44.1 kHz tables). Expected: a compile error, not
   wrong beats. → Task 1: static_asserts on `model::kRate`, `kHop`, `kFrame`, `kNumBins`,
   `kNumLiveBands`.

---

### Task 1: Every audio consumer at 22 kHz

The generated header and the fixture tie the Python and C++ sides, and every hop assembler must hand the
tracker 220 samples. So this task switches all of them at once:
- the rate header, exporter, twin and fixture;
- the C++ tracker and FFT;
- the sample clock and the I2S config;
- the portal's hop assembler;
- the PC portal;
- every test literal that depends on the rate.

It ends with the whole suite green. Tasks 2-4 then own page behaviour, transport checks, acceptance and
docs.

**Files:**
- Create: `Arduino/music_3d/audio_rate.h`
- Modify:
  - `src/xmas_lights/music.py` (constants, `export_tables`, `write_header`/`_header_tables`, `frontend`,
    `synth_clip`, `golden`, `build_host`, `portal_traces` docstring)
  - `Arduino/music_3d/model_data.h`, `tests/data/music_golden.npz` (both regenerated)
  - `Arduino/music_3d/beat_tracker.h`, `beat_tracker.cpp`, `fft.h`, `sample_clock.h`, `audio_task.cpp`,
    `audio_task.h` (comments)
  - `Arduino/music_portal/stream_hops.h`
  - `spikes/music_beat/live_server.py`, `spikes/music_beat/live.html`
  - `tests/music_host.cpp`, `tests/portal_host.cpp`, `tests/test_music_3d.py`, `tests/test_music_portal.py`

**Interfaces:**
- Produces:
  - `audio_rate.h`: `namespace music { constexpr int kRate = 22000; constexpr int kHop = 220; }`. It has no
    includes and is host-compilable. `beat_tracker.h`, `sample_clock.h` and `stream_hops.h` include it;
    none keeps its own rate or hop literal.
  - `model_data.h` gains `model::kRate`, `model::kNumLiveBands` (74); `fb_start`, `fb_len` have 74
    entries.
  - `music.py`:
    - constants `SR = 22000`, `HOP = 220`, `FRAME = 1024`, `NBINS = 512`, `NBANDS = 81`,
      `NBANDS_LIVE = 74`, `WINDOW_GAIN = 2.0`;
    - `EXPORTER_VERSION = 3`;
    - `reference_features(x) -> np.ndarray (T, 162) float32`: the explicit madmom chain on `WINDOW_GAIN * x`,
      padded;
    - `build_host(out_dir, extra_flags=())`.

- [ ] **Step 1: Write the failing tests** (in `tests/test_music_3d.py`)

  - `test_table_shapes` (existing) becomes the rate-constants test:
    - `(SR, HOP, FRAME, NBINS, NBANDS, NFEAT) == (22000, 220, 1024, 512, 81, 162)`;
    - `fb_start`/`fb_len`/`band_centre_hz` of shape (74,), `fb_start + fb_len <= 512`;
    - `int(p["kRate"]) == 22000`, `int(p["kNumLiveBands"]) == 74`;
    - `chroma_pc` of shape (512,) with bins at `22000 / 1024` Hz, and A4 at `round(440 * 1024 / 22000)`.

```python
@needs_madmom
def test_filterbank_bands_match_44k():
    c22 = music.export_tables()["band_centre_hz"]
    c44 = <madmom LogarithmicFilterbank on fft_frequencies(1024, 44100), same settings>.center_frequencies
    assert len(c22) == 74
    assert np.abs(1200 * np.log2(c22 / c44[:74])).max() < 60

@needs_madmom
def test_window_gain_folded(parsed):
    # the exported weights are exactly 2 x madmom's unscaled 22 kHz bank, band by band
    unscaled = <madmom LogarithmicFilterbank on fft_frequencies(512, 22000), same settings>
    <rebuild the (512, 74) bank from parsed fb_start/fb_len/fb_w>; assert np.array_equal(bank, 2 * unscaled)

@needs_madmom
def test_window_gain_matches_44k():
    # measured (2026-12-05): in the tone's own band, gain 2 errs <= 0.027, gain 1 >= 0.24
    for f0 in (100, 440, 1000, 3000):
        for amp in (0.1, 0.5):
            # 1 s tone; madmom chain at 44.1 kHz (2048/441) vs music.reference_features at 22 kHz,
            # log spectrum, frames 20.., the band where the 44.1 kHz spectrum peaks
            assert err_peak_band < 0.05, (f0, amp)

def test_fft_portable_sanitized(tmp_path):
    # music_host built with extra_flags=("-fsanitize=address,undefined", "-fno-omit-frame-pointer");
    # "fft" mode on 20 random 1024-sample frames matches numpy (rel < 1e-5) and exits 0
```

  `parsed` and the madmom skip marker are the module's existing ones; add `needs_madmom` beside the
  fixtures if it has none.

- [ ] **Step 2: Run them and see them fail**

Run: `.env/bin/pytest -q tests/test_music_3d.py -k "table_shapes or filterbank_bands or window_gain or sanitized"`
Expected: FAIL. The constants are still 44100, the weights unscaled, and `extra_flags` does not exist yet.

- [ ] **Step 3: The Python side**

- `export_tables()`:
  - builds the filterbank from `fft_frequencies(NBINS, SR)`;
  - multiplies `fb_w` by `WINDOW_GAIN`;
  - asserts 74 bands and the 60-cent bound against the 44.1 kHz bank computed on the spot;
  - stops asserting that `_madmom_lite()`'s framing processor matches `(FRAME, HOP)`: that processor
    stays at 44.1 kHz, and only the filterbank settings are read from it;
  - `chroma_pc` covers `NBINS` bins at `SR / FRAME` Hz per bin;
  - `bass_bands` comes from the new centres.
- `write_header()` emits `kRate`, `kNumLiveBands` and the sizes from the new constants. `_LAYOUT` says
  "74 bands, inputs 74..80 zero, weights include the window gain 2".
- `frontend()` fills bands `0..NBANDS_LIVE-1` and leaves the rest zero (`np.hanning(FRAME)` unchanged: the
  gain is in `fb_w`).
- `reference_features(x)` is the madmom chain from the spec's "Golden fixture" section. `golden()` uses it
  in place of `proc.processors[0]`, then `proc.processors[1]` (the network) as today. `synth_clip` renders
  at `SR`.
- `live_server.py`:
  - `_filterbank()` loops over `music.NBANDS_LIVE` and keeps `music.NBANDS` output columns (bands 74..80
    zero);
  - everything else already follows `music.SR`/`HOP`/`FRAME`; its docstring follows too.
- `live.html`:
  - `AudioContext({sampleRate: 22000})`;
  - its `441 / 44100` hop time becomes the server's hop and rate. Add `"rate"` and `"hop"` to the server's
    hello if it has none; otherwise use the existing fields.
- Regenerate:
  - `.env/bin/xmas-music-export --header Arduino/music_3d/model_data.h`;
  - then the fixture by the module's documented route (`golden(path, spike=..., bulbs=<existing
    fixture's bulbs>, portal=portal_traces)`, as `main()` does).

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
- `sample_clock.h`:
  - `kClockRate = music::kRate`, `kHopSamples = music::kHop`;
  - check that the 32 x 32 multiply in the period arithmetic (comment at line ~39) still cannot overflow;
  - comments.
- `audio_task.cpp`: `I2S_STD_CLK_DEFAULT_CONFIG(music::kRate)`, DMA frames `music::kHop`, still 8 buffers
  (80 ms); comments.
- `stream_hops.h`: `kHop`/`kRate` from `audio_rate.h`; `kMaxFrameSamples` stays 2048 until Task 2;
  comments.

- [ ] **Step 5: Convert the rate-dependent literals** (Global Constraints: by intent) in
  `tests/music_host.cpp`, `tests/portal_host.cpp`, `tests/test_music_3d.py` and
  `tests/test_music_portal.py`.
  - `test_gap_span`'s expectation becomes:

```python
assert got == [0, 660, 660, 110, 440, 220, 3_600 * 22_000 - 220, 86_400 * 22_000 - 220, 2**31 - 1]
```

  - Its inputs convert with it: 3 lost hops are 660; the counted floor 882 becomes 440; the restarted
    clock's counted 441 becomes 220.
  - The one-day case is now 1,900,799,780, below INT32_MAX. A new two-day case `(t0, t0 + 172_800_000_000,
    0)` keeps the clamp covered.

- [ ] **Step 6: Run**

Run: `.env/bin/pytest -q tests/test_music_3d.py tests/test_music_portal.py tests/test_portal_page.py`
Expected: all pass. That includes `test_frames_give_the_same_beats_as_hops`, which compares the two hop
assemblers, both now at 220.
Also: `(cd Arduino/music_3d && pio run -s)` and `(cd Arduino/music_portal && pio run -s)` exit 0.

- [ ] **Step 7: Commit**

```bash
git add Arduino/music_3d Arduino/music_portal/stream_hops.h src/xmas_lights/music.py \
  tests/data/music_golden.npz tests/music_host.cpp tests/portal_host.cpp tests/test_music_3d.py \
  tests/test_music_portal.py spikes/music_beat/live_server.py spikes/music_beat/live.html
git commit -m "feat(music): tracker input at 22 kHz: 220-sample hops, 1024-sample frames, madmom 22 kHz filterbank"
```

### Task 2: The portal's page and transport at 22 kHz

**Files:**
- Modify:
  - `Arduino/music_portal/stream_hops.h` (`kMaxFrameSamples`), `net_audio.h` (`kHopQueueDepth` 16),
    `portal_core.h/.cpp`, `portal_server.cpp`, `portal.html`, `music_portal.ino` (bench kicks, comments);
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
    boundary).
  - `test_portal_page.py`:
    - `rateOk(22000)` is true, `rateOk(44100)` and `rateOk(48000)` false;
    - the refusal text names 22000 Hz;
    - the spectrum's top frequency is 11000 at 22000 Hz;
    - the WebSocket URL ends in `/ws?rate=22000`;
    - close code 4002 shows "reload the page";
    - the frame size is 440, the shed threshold 5500;
    - a backlog of 5500 samples displays as "250 ms".

- [ ] **Step 2: Run them: they fail** (`.env/bin/pytest -q tests/test_music_portal.py tests/test_portal_page.py`).

- [ ] **Step 3: Implement.**
  - `stream_hops.h`: `kMaxFrameSamples` 1024; comments.
  - `portal_server.cpp`, in the `/ws` handler's handshake call (`req->method == HTTP_GET`), before
    `start_session`:
    - read the query (`httpd_req_get_url_query_str`);
    - if `ws_rate_ok` fails, send a close frame with code 4002 and reason "wrong sample rate: reload the
      page", shut the socket down the way the takeover close does, and return without touching the live
      session or the generation.
  - The page:
    - `RATE`, `rateOk`, the frame and shed sizes and the WebSocket URL as tested;
    - on close 4002 it shows the reason and does not reconnect;
    - the spectrum's top frequency is `min(16000, ac.sampleRate / 2)`, and its label is computed from it;
    - the backlog divides by `RATE / 1000`.
  - `music_portal.ino`'s bench kicks: period `music::kRate / 2`, envelope `music::kRate / 20`.
  - `net_audio.h`: `kHopQueueDepth` 16; its comment gives the bytes (16 x sizeof(Hop)).
  - `portal_smoke.py`:
    - `RATE = 22000`, `FRAME = 440`, URL `/ws?rate=22000`;
    - a new check: while a session streams, a second socket without the query is closed with 4002, and
      the first keeps receiving stats.

- [ ] **Step 4: Run them: they pass.** Also: `(cd Arduino/music_portal && pio run -s)` exits 0, and so does
  the `-DTRACKER_PROFILE` build.

- [ ] **Step 5: Commit** (`feat(portal): stream at 22 kHz; the board refuses pages of another rate`).

### Task 3: Accuracy acceptance and docs

**Files:**
- Create: `spikes/music_beat/compare_rates.py`.
- Modify: `CLAUDE.md`, `README.md`, `docs/superpowers/specs/2026-12-05-music-portal-design.md` (rate,
  hop, memory table, hop queue).

- [ ] **Step 1: `compare_rates.py --music DIR`** (required; the tracks are in the main checkout, see
  Global Constraints):
  - **Preflight:** every name in `beatlab.SONGS` has a file in DIR, and ffmpeg decodes each at both
    rates. Otherwise exit 2, naming the missing or failed track.
  - Builds the 44.1 kHz `music_host` from master (`git archive master Arduino/music_3d tests/music_host.cpp`
    into a temp dir) and the 22 kHz one from the worktree.
  - Runs `track` mode on each track, decoded by ffmpeg at each host's rate.
  - Prints the spec's table (beats, F +-70 ms, BPM) and the mean F.
  - A track with fewer than 3 beats at either rate fails explicitly (exit 1) instead of giving an
    undefined BPM.

- [ ] **Step 2: Run it.** Expected (spec Acceptance 2): exit 0, mean F >= 0.98, every track >= 0.95, tempo
  within 2 BPM. If it misses, stop and report to the user with the table. Do not tune.

- [ ] **Step 3: Docs.**
  - CLAUDE.md:
    - `music_3d` 22 kHz I2S, 220-frame DMA buffers;
    - `music_portal` "int16 mono 22 kHz", `/ws?rate=22000` (4002 on another rate);
    - the madmom framing gotcha becomes `zeros(219) ++ x`, frame i ends at sample i*220.
  - README: the page's numbers and "44.1 kHz" mentions.
  - The portal spec: the protocol, and the hop queue back to 16. The memory table is filled in Task 4.

- [ ] **Step 4: Full suite once:** `.env/bin/pytest -q`. Expected: all pass.

- [ ] **Step 5: Commit** (`docs(music): 22 kHz; rate comparison script`), with the table in the message.

### Task 4: Board acceptance (with the user; controller only)

- [ ] Flash the `-DTRACKER_PROFILE` build over USB; read the bench. Expected: front half <= 2.0 ms, FFT
  difference vs portable at most 1e-5 of the peak.
- [ ] Flash the normal build with `-DLED_BRIGHTNESS=64`. Read the boot report: free heap after server start
  at least 75 KB (today's 65 KB + 10 KB).
- [ ] `tests/portal_smoke.py http://<ip>/` over USB, then a 10 s stream:
  - 0 overruns, 0 discontinuities, draw >= 45 fps;
  - the rate-refusal check passes;
  - the takeover check is the known pre-existing failure.
- [ ] Record the numbers in the portal spec's memory table. Commit.
- [ ] The user streams from the phone on the tree's supply.
