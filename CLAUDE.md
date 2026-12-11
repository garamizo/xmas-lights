# CLAUDE.md

Christmas-tree LED controller plus a camera-based calibration that recovers the 3D position
of every bulb, so the firmware can draw space-dependent patterns.

## Layout

- `Arduino/` — ESP32 (FastLED, WS2811) sketches.
  - `calibrate_blinker/` — moving-camera calibration blinker: always lit, green = 1 /
    red = 0, `SLOT_MS` 100, 24-slot Manchester word per bulb, computed on the board by `blinkcode.h`
    (C++ twin of `blinkcode.py`; `tests/test_blinkcode.py` compiles it on the host and compares).
    PlatformIO project (`platformio.ini` with `src_dir = .`); `just pio <port> calibrate_blinker
    [-DLED_PIN=N] [-DLED_COUNT=N] [-DLED_BRIGHTNESS=1..255] [-DLED_GREEN=1..255] [-DLED_RED=1..255]`
    (default 255). The default `LED_COUNT` (450) must equal `NUM_LEDS` in `patterns_3d/coordinates.h`;
    `xmas-calibrate` checks the default. The legacy sketches (`calibrate_xmas_tree_colorCode`, `pulsing`, `test_blink`) build with arduino-cli; the rest are PlatformIO. `just flash <port> <sketch> [flags]` uploads either kind
    (PlatformIO via `just pio`); `just flash` alone lists ports and firmwares.
  - `calibrate_xmas_tree_colorCode/` — legacy static-camera blinker: each bulb shows its index as
    base-3 digits (hue red/green/blue), `ENCODER_DELAY_MS` (500 ms) per digit, preceded by
    one all-off frame. 400 bulbs (8 strips x 50) -> 6 digits; one cycle = 7 x 500 ms.
  - `patterns_3d/` — production firmware (Sinric Pro / Alexa). Reads bulb positions
    from `coordinates.h` (`NUM_LEDS`, `const int8_t cartesian[NUM_LEDS][3]`). PlatformIO (FastLED 3.10.3, SinricPro 3.5.2;
    app at ~96% of the 1.25 MB partition): `just pio <port> patterns_3d [-DLED_PIN=N]`.
    Alexa via `common/alexa.h`. `just lights-3d <port>`.
  - `patterns_layered/` — PlatformIO layered 3D patterns (warm glow + a 12-pattern rotating playlist,
    30 s each with fades), Alexa via `common/alexa.h`. Includes `../patterns_3d/coordinates.h` (unchanged).
    App at ~97.5 % of the 1.25 MB partition; if a future pattern does not fit, set
    `board_build.partitions = min_spiffs.csv` in its `platformio.ini` (1.875 MB app slots; SPIFFS shrinks to 128 KB).
    Files: `geometry.h`, `show.h`, `patterns.h`, `host/` (PC driver, FastLED stub). `just lights-layered <port>`.
    Front (where windmill/splash/rays face): `FRONT_DEG`, degrees CCW seen from above from bulb 0's side
    (the calibration puts bulb 0 on +x), `#define` in the `.ino` (default 0) or `-DFRONT_DEG=N`. `just preview
    [pattern|playlist] [seconds] [--front-deg OFFSET]` renders the firmware on the PC to `build/preview_<name>.mp4`
    (matplotlib + ffmpeg; default: playlist, 40 s, the `.ino`'s FRONT_DEG).
    Host tests (`tests/test_patterns_layered.py`) need the FastLED source: `pio pkg install -d Arduino/patterns_layered` once.
  - `music_3d/` — PlatformIO music-reactive show: INMP441 I2S mic (SCK 14, WS 27, SD 4, L/R to GND; `common/mic_pins.h`) ->
    "madmom lite" beat tracker on core 0 at 22 kHz (madmom's online network 7 of 8, `music.MODEL_NET`, since 2026-12-06: it
    held the beat where network 0 slid onto a 3:2 grid; calm below beat contrast 0.45) (`audio_rate.h`: `kRate` 22000, `kHop` 220, 1024-sample frames; madmom's 22 kHz
    filterbank, 74 bands into the network's 81 inputs; `audio_task.cpp`: the tracker loop over the shared capture, `mic_capture.h/.cpp` (IDF std I2S driver, 8 x 220-frame DMA, hops dated
    by `sample_clock.h` from DMA completion stamps; also compiled by `music_layered`) and its host-compilable state machine `mic_capture_core.h`
    (hop assembly, gaps, 500 ms unavailable / 2 s re-create / 5 s init retry); gaps -> `BeatTracker::discontinuity`)
    -> beat events (queue, depth 16) and a one-slot `ShowStatus` mailbox -> the draw loop on core 1 (`wave.h`:
    wave show mixed with the calm show). Host-compilable core (no Arduino/IDF includes): `beat_tracker.h/.cpp`
    (front end, LSTM, online DBN, downbeat vote, level/AGC/silence gate, beat confidence, stop gate), `fft.h`,
    `wave.h`, `sample_clock.h`; `model_data.h` is generated (`xmas-music-export`, never hand-edit). Python twin
    and exporter `src/xmas_lights/music.py`; tests `tests/test_music_3d.py` compile `tests/music_host.cpp` with
    the core and compare with the golden fixture `tests/data/music_golden.npz`. `min_spiffs.csv` partitions
    (app ~70 % of 1.875 MB; flash 80 MHz DIO; the DBN is stored as compact tempo blocks); the ~80 kB `BeatTracker` is heap-allocated at boot (`audio_reserve()`, before WiFi):
    as a static it overflows the ESP32's .bss segment. Flags `-DMIC_SCK/WS/SD`, `-DMIC_SLOT_RIGHT`, `-DMIC_GAIN_DB` (unset = AGC),
    `-DSILENCE_DBFS` (-60), `-DMUSIC_DEBUG=1`, `-DMUSIC_FAKE_I2S_FAIL=N`. Sinric Pro without TLS (`-DSINRICPRO_NOSSL`
    in its `platformio.ini`, as `music_layered`: a TLS handshake needs heap the tracker leaves no room for). `just lights-music <port>`.
    Model CC BY-NC-SA 4.0 (non-commercial).
  - `music_portal/` — PlatformIO: a phone's Chrome streams its mic to the board over plain http (`/` page,
    `/data` bulb positions, `/log` boot log, `/ws` WebSocket: binary frames in = LE u32 first-sample index + int16 mono 22 kHz (1..1024 samples; the page connects to
    `/ws?rate=22000`, another or no rate is closed with 4004 before a session starts),
    JSON stats out every 100 ms; one session at a time, a newer one takes over with close 4001) instead of
    the I2S mic. Runs `music_3d`'s tracker and show unchanged (`core.cpp` compiles `../music_3d/beat_tracker.cpp`;
    `-I ../music_3d`). Files: `stream_hops.h` (frames -> hops, board clock, stale drop), `portal_core.h/.cpp`
    (session fence, telemetry, stats JSON; host-compilable), `net_audio.*` (hop queue; the tracker in two halves, `TrackerFront` on a core-0 task and `TrackerBack` on a core-1 task, joined by a frame queue),
    `portal_server.*` (esp_http_server), `portal.html` (gzipped into the generated, gitignored `portal_page.h`
    by `gen_page.py`). Tests: `test_music_portal.py` (+ `portal_host.cpp`), `test_portal_page.py` (node),
    `tests/portal_smoke.py URL` (board protocol check). Flags `-DLED_PIN`, `-DLED_BRIGHTNESS` (64 on the tree's supply: 255 browns out), `-DSILENCE_DBFS`, `-DTRACKER_PROFILE` (timing build: per-stage bench at boot, then halts),
    `-DBOOT_BRIGHTNESS` (8: dim until the server is up, then a 3 s ramp), `-DWIFI_TX_POWER` (`wifi_power_t`, default
    `WIFI_POWER_8_5dBm`; both against brownouts on the tree's supply). `boot_log.h/.cpp` (host-tested): reset reason,
    furthest stage and uptime of the last 16 boots, kept in NVS (`Preferences`), printed at boot and at `/log`;
    no Alexa/Sinric; WiFi from `common/credentials.h`. `just lights-portal <port>`.
  - `music_layered/` — PlatformIO: `patterns_layered`'s playlist (headers from `../patterns_layered`, via
    `-I`; `coordinates.h` only through `geometry.h`) with Alexa, reacting to the tree's own INMP441 mic (as `music_3d`; the phone page and WebSocket audio are gone from it).
    Audio: `../music_3d/mic_capture.cpp` (via the one-line wrapper `mic_capture.cpp`; the shared IDF I2S capture over
    `mic_capture_core.h`), `mic_hops.h` (raw 32-bit hops -> `portal::Hop`), `mic_audio.h/.cpp` (front task on core 0:
    capture -> `portal::FrontConsumer`; back task on core 1: `BackConsumer`, events, `ShowStatus`, snapshot; mic stats).
    Compiles music_portal's and music_3d's sources unchanged through one-line wrapper `.cpp` files (`portal_core`,
    `boot_log` from `../music_portal`; `beat_tracker`, `mic_capture` from `../music_3d`); never edit them for this
    firmware. Web: `monitor_server.h/.cpp` (esp_http_server; `/` the monitor page sent in 1 KB chunks, `/data`, `/log`,
    `/ws`: at most 2 viewers (`monitor_json.h` `Viewers`), a third is closed with 1013; every 100 ms one JSON text frame:
    `portal::stats_json` plus a spliced `"layered"` object; viewers send a `k` keepalive every 5 s), `monitor.html`
    (read-only: mic level, tracker meters, activation trace, show and board panels; `stalled` after 2 s without a
    message; the trace restarts when the uint32 stream position wraps; no microphone in the browser)
    gzipped by the pre-script `gen_page.py` into the generated, gitignored `monitor_page.h`. `music_layered.ino` is
    `music_portal.ino`'s setup (boot allocations first, Serial after the reserves, boot log, WiFi with TX power, server retry, stats line) plus Alexa: state-only
    `alexa_begin_sinric` after `WiFi.begin`; brightness each frame `min(ramp, Alexa level)`, Alexa's 100 % =
    `LED_BRIGHTNESS`. Dark boot (`led_gate.h`, host-tested in `tests/test_telemetry.py` and, with `alexa.h`'s
    restore window, `tests/test_alexa.py`): brightness 0 until Sinric Pro's restore delivers a power callback
    (`restored`), or 5 s after the first connect without one (`no_state`, on), or 60 s after boot (`offline`, on),
    or at once without Alexa (`no_alexa`); then a 0 -> level ramp over 3 s. Telemetry (`telemetry.h`, host-tested
    in `tests/test_telemetry.py`): a status line every 10 s (aggregated over the 10 one-second stats ticks) and
    event lines (boot, led, alexa, sinric, wifi, server, audio, mic, music, pattern; queued in a 32-deep drop-oldest
    ring from any task, at most 3 lines sent per second, status included: lwIP holds only 3 packets while it looks up
    the PC's address) over UDP (lwIP socket, non-blocking `sendto`, numeric
    `LOG_HOST` only) to the board relay (`src/xmas_lights/board_relay.py`, `just board-relay`). Sinric Pro without TLS (`-DSINRICPRO_NOSSL` in its `platformio.ini` only: plain WebSocket,
    messages HMAC-signed; a TLS handshake needs heap this firmware lacks). Boot log in NVS namespace `"mlayered"`.
    The music frame (`layered_music.h`, host-compilable): each frame peeks the status, then drains the beat events
    through `handle_beat` (explosion only if `accept_beat`: gate open, not calm, not stopped, strength >=
    `MIN_BURST_STRENGTH`; every event sets `last_beat_us`), `ShowMix::update`, then `music_frame` = `compose`
    plus the wave show's bursts (`add_bursts_crgb`, saturating, gain `(1 - m) * BURST_GAIN`). Song changes
    (`song.h`, `song::SongDetector`, host-compilable): stepped each frame with the beats and their verdicts and
    `audio_live` (`audio_live_step`: live gen unchanged, the snapshot on it, `processed` advanced within 300 ms);
    the per-frame glue `song_frame` (`layered_music.h`, host-tested in the driver's `glue` mode):
    `Show::hold(music())` holds the pattern while music plays, `Show::next` on a change (gap, tempo jump, 4 min
    cap) or when the pattern has been on screen `SONG_MAX_MS` (the per-pattern cap, held or not, reported as
    cap), serial line `song: change <gap|tempo|cap> after <s> s, tempo <old> -> <new> bpm` (`after`: the
    pattern's on-screen time; `-` for an unknown tempo, always the new one of a gap or cap). The stats line adds
    `sinric <0/1> stack_free <B>`, `music <0/1> live <0/1> tempo <bpm>` and `bursts <total> (+<n>, max str <s>)`; its audio part
    starts `mic <0/1> overruns <n> missed <n> init_fail <n> restarts <n>`. Telemetry status adds `mic= lvl= gain= disc= front=
    back= age=` (`over` = overruns + missed delta; `front`/`back`: means over the window's seconds that saw hops); events `ev=mic ok=1`, `ev=mic ok=0 step=<id> err=<n>` (once per distinct
    step/error until the next success), `ev=mic restart=1`. Boot stage `streaming` (the last) is marked only when the server
    is up, brightness is full and the tracker has processed a mic hop (`layered::streaming_due`); the minute saves run for
    the first 10 min whether or not audio runs.
    Flags `-DLED_PIN`, `-DLED_BRIGHTNESS` (64), `-DWIFI_TX_POWER` (`WIFI_POWER_19_5dBm`; 8.5 dBm if brownouts return),
    `-DLOG_HOST` (`"192.168.1.131"`), `-DLOG_PORT` (5140), `-DNO_TELEMETRY`, `-DSILENCE_DBFS` (-60),
    mic flags as `music_3d`: `-DMIC_SCK/WS/SD` (`common/mic_pins.h`), `-DMIC_SLOT_RIGHT`, `-DMIC_GAIN_DB` (unset = AGC), `-DMUSIC_FAKE_I2S_FAIL=N`,
    `-DPATTERN_SPEED` (50: the playlist's animation speed in percent, `Show::set_speed`; slow under the
    explosions; rotation and crossfades stay real time), `-DLED_DITHER=0`, `-DFRONT_DEG` (0), `-DSINRIC_STACK` (8192), `-DPOWER_LIMIT_MA` (FastLED 5 V cap, unset), `-DBURST_GAIN` (1.0),
    `-DMIN_BURST_STRENGTH` (0: off; the quiet-room flicker lever), `-DSONG_GAP_MS` (2000), `-DSONG_END_MS` (8000),
    `-DSONG_TEMPO_MS` (4000), `-DSONG_MIN_MS` (20000), `-DSONG_MAX_MS` (240000), `-DSONG_TEMPO_PCT` (8),
    `-DDRAW_PROFILE` (timing build: patterns, ordered crossfade pairs, bursts, compose and the slowest pair at
    boot before WiFi, then runs), `-DFORCE_PAIR=i,j` (the playlist alternates PATTERNS i and j, crossfades every
    30 s even while music plays), `-DNO_ALEXA` (diagnostic: no Sinric), `-DFAKE_SINRIC_FAIL` (the Sinric start
    reported failed). `platformio.ini` sets `-DLED_STRIP_RMT_DEFAULT_MEM_BLOCK_SYMBOLS=256` (FastLED's RMT
    buffer, 4x the default: the default one flickered on the tree under WiFi load). `host/live_frames.cpp`: the
    sketch's draw loop on the PC for the live portal's "layered" show (`just live-portal`, page selector and
    pattern-speed slider; `firmware_host.build_layered_live`). Host tests `tests/test_music_layered.py` (+ `tests/layered_host.cpp`); board checklist
    `docs/music_layered_board_test.md`. `just lights-music-layered <port>`.
  - `common/` — shared by `patterns_3d`, `patterns_layered`, `patterns_1d`, `music_3d` and `music_layered` (`music_portal` uses only `credentials.h`): `alexa.h` (Alexa on/off + brightness,
    background WiFi, Sinric Pro in its own core-0 task; patterns run without WiFi; `music_layered` owns WiFi and
    calls `alexa_begin_sinric(max, stack, true)` instead: state-only, it reads `alexa_brightness()`,
    `alexa_connected()`, `alexa_task()`; state-only mode also has a restore window, open from boot until the
    firmware closes it, in which brightness requests set the level only, and an observer called from each
    callback with the resulting state) and
    `credentials.h` (`WIFI_SSID`, `WIFI_PASS`, `APP_KEY`, `APP_SECRET`, `LIGHT_ID`; gitignored,
    template `credentials.example.h`); `mic_pins.h` (INMP441 GPIO defaults, shared by `music_3d`, `music_layered` and `mic_test`).
  - `strip_test/` — PlatformIO strip test: one 50-bulb block lit per second, color changes
    each pass; checks data pin, bulb count and fading. `just pio <port> strip_test [-DLED_PIN=N]
    [-DLED_COUNT=N]`. Override macros are `LED_PIN`/`LED_COUNT`, never `DATA_PIN`/`NUM_LEDS`:
    build flags also reach FastLED, which uses those names internally.
  - `patterns_1d/` — PlatformIO calibration-free patterns (index-only: twinkle, rainbow,
    red/green, candy cane; 30 s each). Alexa via `common/alexa.h` (needs
    `common/credentials.h` to build; same Sinric Pro device). `just lights-1d <port> [-DLED_PIN=N] [-DLED_COUNT=N] [-DLED_BRIGHTNESS=1..255]`.
  - `mic_test/` — PlatformIO INMP441 bench test: the onboard LED (`MIC_TEST_LED`, `LED_BUILTIN`) glows with the
    mic level (20 ms RMS dBFS, `-DMIC_TEST_FLOOR_DB` -75 off to `-DMIC_TEST_FULL_DB` -30 full, ~300 ms decay); I2S set
    up as `music_3d` (pins from `common/mic_pins.h`, `-DMIC_SLOT_RIGHT`); 2 Hz blink = init failed (retry 5 s) or no
    block for 1 s; serial level/peak once per second. No WiFi, no credentials. `just mic-test <port>`.
  - `pulsing/`, `test_blink/` — small hardware test sketches.
- `src/xmas_lights/` — Python calibration library (installed editable); also `board_relay.py`
  (`xmas-board-relay`: music_layered's UDP telemetry, dated, into `~/.local/share/xmas-lights/board-log/`
  `events.txt` and `status.txt`; systemd user service via `just board-relay install`). Moving-camera
  pipeline: `cli.py` (`xmas-calibrate`), `track_decode.py` (video pass: blob tracks,
  keyframes), `blinkcode.py` (blink code encode/decode), `sfm_triangulate.py` (bulb-only pycolmap SfM,
  per-bulb triangulation), `export.py` (orientation, gates, header writing). Legacy
  static-camera modules:
  - `core.py` — video decode: `read_video`, `select_frames` (finds the last full cycle via
    global brightness transitions), `filter_frames` (averages the frames of each digit),
    `digits_from_frame` (hue -> digit), `xy_from_image` (per-ID blob centroid),
    `init_camera_pose` (essential matrix of each view vs view 0 -> poses),
    `init_world_positions` (triangulation), `filt_sequence_inliers`.
  - `ba.py` — PyTorch LBFGS bundle adjustment (`torch_least_squares`,
    `ba_residuals_batch`; params = poses of views 1..N-1 as rotvec+t, bulb points, one
    shared focal length; view 0 is the origin).
- `notebooks/bundle_adjust_tree.ipynb` — the end-to-end calibration driver; prints the
  `cartesian` array to paste into `coordinates.h`.
- Older (2020–2023) scripts, MATLAB and notebooks are only in git history (before 84aa39f).

## Calibration pipeline

1. Flash `calibrate_blinker` (`just pio <port> calibrate_blinker`).
2. Record one handheld walk-around video (guide in README).
3. `xmas-calibrate VIDEO [--header PATH] [--force]`: track blobs and decode IDs -> keyframes
   -> pycolmap SfM on the bulbs (no room texture) -> triangulate bulbs -> orient/normalize (z = walk-circle axis, bulb 0 on +x), gap fill, quality gates ->
   `<video-stem>_calib/` (report, results, snippet) and the header. Exit 0 ok, 2 gate
   failed (header untouched), 1 error.

Legacy: static videos + `notebooks/bundle_adjust_tree.ipynb` (`core.py`, `ba.py`).

## Conventions and gotchas

- Image coordinates: frames are RGB (converted from OpenCV BGR in `read_video`).
- Observations are `(num_views, num_bulbs, 2)` arrays with NaN for unseen bulbs.
- Camera intrinsics start from a guess (`f = 0.673 * h`, principal point at image center)
  and only `f` is refined in BA.
- Tests: `.env/bin/pytest -q` (full suite ~6 min; the real-SfM test is `slow`, `-m "not slow"` to skip).
- Never subclass cv2 native types (heap corruption).
- madmom (regenerating `model_data.h` and the music fixture, the live portal, one spike-comparison test) installs
  from git only, pinned to `music.MADMOM_COMMIT` (also in `model_data.h`); `just setup` installs it (`pip install
  cython numpy`, then `pip install --no-build-isolation "madmom @ git+https://github.com/CPJKU/madmom@<commit>"`).
  The library imports it lazily (`music.py`), and the tests that need it skip without it.
- madmom framing: the tracker uses `origin='online'` (frame i ends at sample i*220; madmom's default centres
  frames and reads 23 ms of future audio). The C++ frame ends at the newest sample of each pushed hop, so
  conformance drivers feed `zeros(219) ++ x` (whole hops only) to get madmom's frames of `x` frame for frame.
  `RNNBeatProcessor`'s preprocessing is fixed at 44.1 kHz, so the reference (`music.reference_features`) builds
  madmom's processors for 22 kHz explicitly, on `2 * x` (the window gain 2048/1024, folded into `fb_w`).
  `spikes/music_beat/compare_rates.py --music DIR` compares the tracker with master's 44.1 kHz one on the spike tracks.

## Setup

`just setup` (venv `.env`, the library editable with the notebook/dev/music extras, and madmom at the pinned
commit; see the justfile).
