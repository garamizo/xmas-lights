# CLAUDE.md

Christmas-tree LED controller plus a camera-based calibration that recovers the 3D position
of every bulb, so the firmware can draw space-dependent patterns that react to music.

The default branch is `main`.

## Layout

- `Arduino/` — ESP32 (FastLED, WS2811) sketches, all PlatformIO (`platformio.ini` with `src_dir = .`).
  `just pio <port> <sketch> [-D flags]` builds and uploads one (`just flash` is the same); `just pio` alone lists
  ports, sketches and flags. Override macros are `LED_PIN`/`LED_COUNT`, never `DATA_PIN`/`NUM_LEDS`: build flags
  also reach FastLED, which uses those names internally.
  - `calibrate_blinker/` — moving-camera calibration blinker: always lit, green = 1 /
    red = 0, `SLOT_MS` 100, 24-slot Manchester word per bulb, computed on the board by `blinkcode.h`
    (C++ twin of `blinkcode.py`; `tests/test_blinkcode.py` compiles it on the host and compares).
    `just pio <port> calibrate_blinker [-DLED_PIN=N] [-DLED_COUNT=N] [-DLED_BRIGHTNESS=1..255]
    [-DLED_GREEN=1..255] [-DLED_RED=1..255]` (default 255). The default `LED_COUNT` (450) must equal `NUM_LEDS` in
    `music_layered/coordinates.h`; `xmas-calibrate` checks the default.
  - `music_layered/` — the tree's firmware, self-contained (every source is in this folder, plus `../common`).
    The layered playlist (warm glow + a 12-pattern rotating playlist, 30 s runs, 1.5 s crossfades; `geometry.h`,
    `show.h`, `patterns.h`; bulb positions from `coordinates.h`: `NUM_LEDS`, `const int8_t cartesian[NUM_LEDS][3]`,
    no include guard, included once per translation unit through `geometry.h`, written by `xmas-calibrate`) with
    Alexa, reacting to the tree's INMP441 mic. Front (where windmill/splash/rays face): `FRONT_DEG`, degrees CCW
    seen from above from bulb 0's side (the calibration puts bulb 0 on +x), `#define` in the `.ino` (default 0)
    or `-DFRONT_DEG=N`.
    Beat tracker: "madmom lite" at 22 kHz (madmom's online network 7 of 8, `music.MODEL_NET`, since 2026-12-06: it
    held the beat where network 0 slid onto a 3:2 grid; calm below beat contrast 0.45) (`audio_rate.h`: `kRate`
    22000, `kHop` 220, 1024-sample frames; madmom's 22 kHz filterbank, 74 bands into the network's 81 inputs).
    Host-compilable core (no Arduino/IDF includes): `beat_tracker.h/.cpp` (front end, LSTM, online DBN, downbeat
    vote, level/AGC/silence gate, beat confidence, stop gate; split into `TrackerFront` and `TrackerBack`), `fft.h`,
    `wave.h` (the wave show's bursts), `sample_clock.h`, `hop.h` (`audio::Hop`), `audio_core.h/.cpp`
    (`FrontConsumer`/`BackConsumer`: the generation fence around the two halves, per-hop telemetry `Record`s,
    `Snapshot`, `stats_json`, `boot_brightness`), `boot_log.h/.cpp` (reset reason, furthest stage and uptime of
    the last 16 boots, NVS namespace `"mlayered"`, printed at boot and at `/log`); `model_data.h` is generated
    (`xmas-music-export --header Arduino/music_layered/model_data.h`, never hand-edit; the DBN is stored as compact
    tempo blocks). Model CC BY-NC-SA 4.0 (non-commercial).
    Audio: `mic_capture.h/.cpp` (IDF std I2S driver, 8 x 220-frame DMA, hops dated by `sample_clock.h` from DMA
    completion stamps) over the host-compilable state machine `mic_capture_core.h` (hop assembly, gaps, 500 ms
    unavailable / 2 s re-create / 5 s init retry); `mic_hops.h` (raw 32-bit hops -> `audio::Hop`, generation 1),
    `mic_audio.h/.cpp` (front task on core 0: capture -> `audio::FrontConsumer`; back task on core 1:
    `BackConsumer`, beat events, `ShowStatus`, snapshot; mic stats). The ~80 kB tracker is heap-allocated at boot
    (before WiFi): as a static it overflows the ESP32's .bss segment.
    Web: `monitor_server.h/.cpp` (esp_http_server; `/` the monitor page sent in 1 KB chunks, `/data`, `/log`,
    `/ws`: at most 2 viewers (`monitor_json.h` `Viewers`), a third is closed with 1013; every 100 ms one JSON text
    frame: `audio::stats_json` plus a spliced `"layered"` object; viewers send a `k` keepalive every 5 s),
    `monitor.html` (read-only: mic level, tracker meters, activation trace, show and board panels; `stalled`
    after 2 s without a message; the trace restarts when the uint32 stream position wraps; no microphone in the
    browser) gzipped by the pre-script `gen_page.py` into the generated, gitignored `monitor_page.h`.
    `music_layered.ino`: boot allocations first, Serial after the reserves, boot log, WiFi with TX power, server
    retry, stats line, Alexa: state-only `alexa_begin_sinric` after `WiFi.begin`; brightness each frame
    `min(ramp, Alexa level)`, Alexa's 100 % = `LED_BRIGHTNESS`. Dark boot (`led_gate.h`, host-tested in
    `tests/test_telemetry.py` and, with `alexa.h`'s restore window, `tests/test_alexa.py`): brightness 0 until
    Sinric Pro's restore delivers a power callback (`restored`), or 5 s after the first connect without one
    (`no_state`), or 60 s after boot (`offline`), or at once without Alexa (`no_alexa`). When on, it ramps
    up over 3 s. `power_store.h` keeps the power bit in NVS (`mlayered` key `power`). The draw loop saves the
    first accepted power setting and changes only. A saved OFF survives timeouts and task startup failure.
    Without a saved value timeouts default to on. `NO_ALEXA` diagnostics ignore the saved bit.
    Telemetry (`telemetry.h`, host-tested in `tests/test_telemetry.py`): a status line every 10 s
    (aggregated over the 10 one-second stats ticks) and event lines (boot, led, power, alexa, sinric, wifi, server,
    audio, mic, music, pattern; queued in a 32-deep drop-oldest ring from any task, at most 3 lines sent per
    second, status included: lwIP holds only 3 packets while it looks up the PC's address) over UDP (lwIP socket,
    non-blocking `sendto`, numeric `LOG_HOST` only) to the board relay (`src/xmas_lights/board_relay.py`,
    `just board-relay`). Sinric Pro without TLS (`-DSINRICPRO_NOSSL` in `platformio.ini`: plain WebSocket,
    messages HMAC-signed; a TLS handshake needs heap this firmware lacks).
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
    `sinric <0/1> stack_free <B>`, `music <0/1> live <0/1> tempo <bpm>` and `bursts <total> (+<n>, max str <s>)`;
    its audio part starts `mic <0/1> overruns <n> missed <n> init_fail <n> restarts <n>`. Telemetry status adds
    `mic= lvl= gain= disc= front= back= age=` (`over` = overruns + missed delta; `front`/`back`: means over the
    window's seconds that saw hops); events `ev=mic ok=1`, `ev=mic ok=0 step=<id> err=<n>` (once per distinct
    step/error until the next success), `ev=mic restart=1`. Boot stage `streaming` (the last) is marked only when
    the server is up, brightness is full and the tracker has processed a mic hop (`layered::streaming_due`); the
    minute saves run for the first 10 min whether or not audio runs.
    `platformio.ini`: pioarduino (Arduino-ESP32 3.3.x), `min_spiffs.csv` partitions (app ~77 % of 1.875 MB),
    flash 80 MHz DIO, `-O2`, `-DLED_STRIP_RMT_DEFAULT_MEM_BLOCK_SYMBOLS=256` (FastLED's RMT buffer, 4x the
    default: the default one flickered on the tree under WiFi load), `build_src_filter = +<*> -<host/>` (a
    PC-only file compiled into the firmware cost 15 KB of RAM; every PC program lives in `host/`).
    Flags `-DLED_PIN`, `-DLED_BRIGHTNESS` (64: 255 browns out the tree's supply), `-DWIFI_TX_POWER`
    (`WIFI_POWER_19_5dBm`; 8.5 dBm if brownouts return), `-DLOG_HOST` (`"192.168.1.131"`), `-DLOG_PORT` (5140),
    `-DNO_TELEMETRY`, `-DSILENCE_DBFS` (-60), `-DMIC_SCK/WS/SD` (`common/mic_pins.h`), `-DMIC_SLOT_RIGHT`,
    `-DMIC_GAIN_DB` (unset = AGC), `-DMUSIC_FAKE_I2S_FAIL=N`, `-DPATTERN_SPEED` (50: the playlist's animation speed
    in percent, `Show::set_speed`; slow under the explosions; rotation and crossfades stay real time),
    `-DLED_DITHER=0`, `-DFRONT_DEG` (0), `-DSINRIC_STACK` (8192), `-DPOWER_LIMIT_MA` (FastLED 5 V cap, unset),
    `-DBURST_GAIN` (1.0), `-DMIN_BURST_STRENGTH` (0: off; the quiet-room flicker lever), `-DSONG_GAP_MS` (2000),
    `-DSONG_END_MS` (8000), `-DSONG_TEMPO_MS` (4000), `-DSONG_MIN_MS` (20000), `-DSONG_MAX_MS` (240000),
    `-DSONG_TEMPO_PCT` (8), `-DDRAW_PROFILE` (timing build: patterns, ordered crossfade pairs, bursts, compose and
    the slowest pair at boot before WiFi, then runs), `-DFORCE_PAIR=i,j` (the playlist alternates PATTERNS i and
    j, crossfades every 30 s even while music plays), `-DNO_ALEXA` (diagnostic: no Sinric), `-DFAKE_SINRIC_FAIL`
    (the Sinric start reported failed).
    PC programs in `host/`: `patterns_host.cpp` + `arduino_compat.h` (the patterns with a FastLED stub, for
    `just preview` and `tests/test_patterns_layered.py`), `live_frames.cpp` (the sketch's draw loop for the live
    portal's "layered" show, `firmware_host.build_layered_live`). They need the FastLED source:
    `pio pkg install -d Arduino/music_layered` once. Host tests: `tests/test_beat_tracker.py` (+
    `tests/music_host.cpp`; tracker conformance against madmom and the golden fixture
    `tests/data/music_golden.npz`), `test_audio_core.py` (+ `audio_core_host.cpp`), `test_mic_capture.py`,
    `test_mic_layered.py`, `test_music_layered.py` (+ `layered_host.cpp`), `test_monitor_page.py` (node),
    `test_telemetry.py`, `test_alexa.py`, `test_patterns_layered.py`. Board checklist
    `docs/music_layered_board_test.md`. `just lights-music-layered <port>`.
  - `common/` — `alexa.h` (Alexa on/off + brightness, Sinric Pro in its own core-0 task; `music_layered` owns WiFi
    and calls `alexa_begin_sinric(max, stack, true)`: state-only, it reads `alexa_brightness()`,
    `alexa_connected()`, `alexa_task()`; in state-only mode the restore window starts open and reopens
    for 5 s on every Sinric connection. Brightness and adjust requests set only the level during that window.
    OFF always takes effect. A request to turn an off tree on during restore is logged as `cmd=blocked_on`.
    An observer reports the resulting state after each callback. `alexa_begin` with its own background WiFi is unused now),
    `credentials.h` (`WIFI_SSID`, `WIFI_PASS`, `APP_KEY`, `APP_SECRET`, `LIGHT_ID`; gitignored, template
    `credentials.example.h`), `mic_pins.h` (INMP441 GPIO defaults: SCK 14, WS 27, SD 4, L/R to GND; shared by
    `music_layered` and `mic_test`).
  - `strip_test/` — strip test: one 50-bulb block lit per second, color changes each pass; checks data pin, bulb
    count and fading. `just pio <port> strip_test [-DLED_PIN=N] [-DLED_COUNT=N]`.
  - `mic_test/` — INMP441 bench test: the onboard LED (`MIC_TEST_LED`, `LED_BUILTIN`) glows with the
    mic level (20 ms RMS dBFS, `-DMIC_TEST_FLOOR_DB` -75 off to `-DMIC_TEST_FULL_DB` -30 full, ~300 ms decay); I2S
    set up as `music_layered` (pins from `common/mic_pins.h`, `-DMIC_SLOT_RIGHT`); 2 Hz blink = init failed (retry
    5 s) or no block for 1 s; serial level/peak once per second. No WiFi, no credentials. `just mic-test <port>`.
- `src/xmas_lights/` — Python library (installed editable). Calibration: `cli.py` (`xmas-calibrate`),
  `track_decode.py` (video pass: blob tracks, keyframes), `blinkcode.py` (blink code encode/decode),
  `sfm_triangulate.py` (bulb-only pycolmap SfM, per-bulb triangulation), `export.py` (orientation, gates, header
  writing). Music: `music.py` (madmom lite's Python twin, the exporter `xmas-music-export` and the golden fixture;
  explicit `--header`/`--golden` output, no default). Firmware on the PC: `firmware_host.py` (builds the `host/`
  programs), `firmware_preview.py` (`just preview`). `board_relay.py` (`xmas-board-relay`: music_layered's UDP
  telemetry, dated, into `~/.local/share/xmas-lights/board-log/` `events.txt` and `status.txt`; systemd user
  service via `just board-relay install`).
- `spikes/music_beat/` — the live portal (`live_server.py`, `live.html`; `just live-portal`: a browser mic drives
  a simulated tree, Python tracker plus `host/live_frames.cpp`; record/play, sample songs in the gitignored
  `music/`) and the beat spike's tools (`beatlab.py`, `precompute.py`, `accept_cpp.py`, `make_mixes.py`), kept
  for trying new patterns and audio processing.
- `media/` — `tree.mp4` (the tree with sound) and `calibration.mp4` (the calibration walk-around
  `tree_calib_450.mp4`, 8x, silent): the sources of the README's two videos. GitHub plays a video inline in a
  README only from a `user-attachments` URL (uploaded through github.com), so the README embeds those URLs; a
  replaced clip needs a new upload and URL.
- The phone-mic streaming firmware (`music_portal`), the first music show (`music_3d`), the earlier pattern
  firmwares (`patterns_3d`, `patterns_layered`, `patterns_1d`), the static-camera calibration (`core.py`, `ba.py`,
  the notebook) and older (2020–2023) scripts are only in git history.

## Calibration pipeline

1. Flash `calibrate_blinker` (`just pio <port> calibrate_blinker`).
2. Record one handheld walk-around video (guide in `docs/calibration.md`).
3. `xmas-calibrate VIDEO [--header PATH] [--force]` (`just calibrate VIDEO` passes
   `--header Arduino/music_layered/coordinates.h`): track blobs and decode IDs -> keyframes
   -> pycolmap SfM on the bulbs (no room texture) -> triangulate bulbs -> orient/normalize (z = walk-circle axis,
   bulb 0 on +x), gap fill, quality gates -> `<video-stem>_calib/` (report, results, snippet) and the header.
   Exit 0 ok, 2 gate failed (header untouched), 1 error.

## Conventions and gotchas

- Video frames stay in OpenCV's BGR order (`track_decode.py` converts BGR to HSV/gray itself).
- Tests: `just test` (full suite ~7 min; the real-SfM test is `slow`, `-m "not slow"` to skip).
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
- A PC-only file in a sketch folder must be excluded from the firmware build (`build_src_filter`), since
  `src_dir = .` compiles every `.cpp` in the folder.

## Setup

`just setup` (venv `.env`, the library editable with the dev/music extras, and madmom at the pinned commit; see
the justfile).
