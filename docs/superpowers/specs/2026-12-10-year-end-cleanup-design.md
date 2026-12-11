# Year-end cleanup: one tree firmware, no phone streaming, `main`

Date: 2026-12-10. Branch `feat/year-end-cleanup` (worktree `.worktrees/year-end-cleanup`).

## Intent

The season's prototyping left nine firmwares, two calibration pipelines and a phone-mic streaming path. The
tree runs one firmware: `music_layered` (layered playlist, Alexa, the tree's INMP441 mic, the read-only monitor
page, UDP telemetry). Wrap the code up for the year so that next season starts from one obvious place:

- keep what the tree runs, the calibration that produces its coordinates, the PC live portal (to try new
  patterns and audio processing next year) and two bench tests;
- delete the prototypes, including the hacky phone-mic streaming (`music_portal`);
- keep the monitor page (stats in the browser): it is part of `music_layered` and stays as is;
- clean up the README and docs; the README leads with a video of the tree with sound;
- rename the branch `master` to `main`.

## Goals

1. `Arduino/music_layered/` is self-contained: every source it compiles lives in it or in `Arduino/common/`.
2. Removed: `music_portal`, `music_3d`, `patterns_3d`, `patterns_layered`, `patterns_1d`,
   `calibrate_xmas_tree_colorCode`, `pulsing`, `test_blink`; the legacy static-camera calibration
   (`src/xmas_lights/core.py`, `ba.py`, `notebooks/bundle_adjust_tree.ipynb`); their tests, `just` recipes,
   README sections and CLAUDE.md entries.
3. Kept and working: `calibrate_blinker` + `xmas-calibrate`, `music_layered` (+ monitor page, board relay),
   `strip_test`, `mic_test`, `just preview`, `just live-portal` (fully on the PC), the spike tools in
   `spikes/music_beat/` that the live portal and `music.py` use.
4. README and CLAUDE.md describe only what exists, with `main` as the branch name; the README opens with the
   video.
5. `master` renamed to `main`, locally and on GitHub (the GitHub step after an explicit OK, see below).

## Non-goals

- No behaviour change on the tree. The firmware the tree runs after this branch must do exactly what 1884b28
  does (same tasks, same tracker, same show, same page, same telemetry). Open board issues (quiet-room false
  bursts, heap under the M4 gate) stay open; they are not this work.
- No new features, no tuning, no pattern changes.
- No restructuring of `spikes/music_beat/` beyond what the removals force.
- Stale branches (local `feat/narrow-baseline` and its worktree; remote `calib`, `faster`, `geneva`) are left
  alone.

## Anti-goals

- A tree that builds but behaves differently (a pruned "dead" path that was in fact live, e.g. the session
  generation fence the mic path runs through with generation 1).
- Losing the live portal's `layered` show, its wave show or its record/play.
- A README that still documents a removed firmware or recipe.

## Approaches (decided)

- **A. Self-contained `music_layered` (chosen).** Move everything it compiles into its own folder; delete the
  rest. One folder is "the tree"; the live portal, preview and tests point at it.
- B. A shared library folder (`Arduino/common/` or `lib/`) for the tracker and patterns, thin firmware folders.
  Rejected: no second firmware shares that code any more, so it is indirection without a user.

Owner decisions: approach A; the name `music_layered` stays; the PC live portal stays. Spec approved
2026-12-10.

## Design

### Firmware layout after the change

```
Arduino/
  calibrate_blinker/   unchanged (blinkcode.h, LED_COUNT default must equal NUM_LEDS)
  common/              alexa.h, credentials.example.h, mic_pins.h (unchanged)
  mic_test/            unchanged
  strip_test/          unchanged
  music_layered/       the tree firmware, now self-contained:
    (existing)         music_layered.ino, mic_audio.*, mic_hops.h, monitor_*.{h,cpp}, monitor.html,
                       gen_page.py, layered_music.h, led_gate.h, song.h, telemetry.h, platformio.ini
    from music_3d      beat_tracker.{h,cpp}, model_data.h, fft.h, wave.h, audio_rate.h, sample_clock.h,
                       mic_capture.{h,cpp}, mic_capture_core.h
    from music_portal  audio_core.{h,cpp}   (was portal_core.*, pruned, see below)
                       boot_log.{h,cpp}
                       hop.h                (the Hop struct and kHop/kRate from stream_hops.h, nothing else)
    from patterns_layered  geometry.h, show.h, patterns.h
    from patterns_3d   coordinates.h
    host/              live_frames.cpp (existing), patterns_host.cpp + arduino_compat.h (from patterns_layered/host)
```

Moves use `git mv` so history follows. The one-line wrapper `.cpp` files (`portal_core.cpp`, `boot_log.cpp`,
`beat_tracker.cpp`, `mic_capture.cpp` that `#include "../<other>/x.cpp"`) are replaced by the real files.
`platformio.ini`: drop the `-I ../music_3d -I ../music_portal -I ../patterns_layered` flags and the comments
about compiling other folders' sources; everything else (partitions, `-O2`, `SINRICPRO_NOSSL`, RMT 256,
`build_src_filter = +<*> -<host/>`, the pre-script) stays. The pre-script `gen_page.py` today loads
`../music_portal/gen_page.py` at build time and calls its `render()`; that renderer moves into
`music_layered/gen_page.py` (one self-contained script that writes `monitor_page.h` with `kMonitorPage`, same
output bytes as today), so the build no longer reaches into a deleted folder. `test_monitor_page.py`'s gzip
round-trip check stays. `coordinates.h` has no include guard and must still
be included once per translation unit, through `geometry.h`, as today. `coordinates.h.bak` is deleted.

### Pruning the streaming code

Only code that exists for the phone WebSocket path goes; anything the mic path executes stays verbatim.

- `stream_hops.h`: keep `struct Hop` and the `kHop`/`kRate` constants (as `hop.h`); delete `StreamAssembler`,
  `frame_len_ok`, `kMaxFrameSamples`, `kFrameHeaderBytes`, the stale/drift constants and their logic, unless
  the mic path uses one (builder verifies each by grep before deleting).
- `portal_core.*` -> `audio_core.*`: delete `ws_rate_ok`; keep `Record`, `Snapshot`, `Consumed`, `Frame`,
  `FrontConsumer`, `BackConsumer`, `HopConsumer` (host tests), `BoardStats`, `stats_json`, `boot_brightness`
  if used (delete if not). Keep the generation fence as is: the mic hopper runs it with generation 1, and its
  behaviour is covered by tests. Comments that talk about the phone, takeover or WebSocket sessions are
  reworded to the mic, without changing code.
- Namespace `portal` -> `audio` (in `audio_core.*`, `hop.h`, `boot_log.*` and every user), a mechanical
  rename. *Builder's call / my call:* the name says what the code is next year; it is a rename only.
  `music_layered`'s own names are unchanged (`BootStage::kStreaming` keeps its meaning: the tracker has
  processed a mic hop).
- `stats_json`'s output format is unchanged: `monitor.html` and the board relay read it.

### Firmware deleted

`Arduino/music_portal/`, `music_3d/`, `patterns_3d/`, `patterns_layered/`, `patterns_1d/`,
`calibrate_xmas_tree_colorCode/`, `pulsing/`, `test_blink/` (after the moves above). `.gitignore` drops
`Arduino/music_portal/portal_page.h`.

### Python and tools

- `cli.py` / `export.py`: the coordinates header path becomes `Arduino/music_layered/coordinates.h` (the
  `just calibrate` `header` variable too); the `LED_COUNT == NUM_LEDS` check reads it there.
- `firmware_host.py`, `firmware_preview.py`: one sketch dir, `Arduino/music_layered`; `-I` lists and
  dependency globs updated; the FastLED hint becomes `pio pkg install -d Arduino/music_layered`.
- `music.py`: `build_host` compiles `Arduino/music_layered/beat_tracker.cpp`. `write_header` and
  `xmas-music-export` keep requiring an explicit output (`--header` / `--golden`, no default path: a default
  would turn today's "nothing to do" error into an overwrite of the production header); only their help
  texts, docstrings and the header comment they generate name the new paths (`music_layered/model_data.h`,
  `music_layered/coordinates.h` for `--fresh-bulbs`). `model_data.h` is moved; its tables are untouched. Its
  generated comment lines 2-3 name `Arduino/music_3d`; they are changed to the exporter's new comment text, in
  the same commit as the exporter change, and `test_regenerates_byte_for_byte` (madmom installed) proves the
  header still equals the exporter's output byte for byte. Helpers used only by deleted tests go; helpers the live portal,
  `spikes/music_beat/` or kept tests use stay.
- Delete `core.py`, `ba.py`, `notebooks/` (legacy static-camera calibration). `torch` is only imported by
  `ba.py`: drop it from `pyproject.toml` dependencies; drop the `notebook` extra (`ipykernel`) and its use in
  `just setup`.
- `spikes/music_beat/`: the live portal (`live_server.py`, `live.html`), `beatlab.py`, `precompute.py`,
  `accept_cpp.py`, `make_mixes.py` stay, repointed where they name a removed path (e.g. `HEADER` in
  `live_server.py`). `compare_rates.py` (a one-off 22 kHz acceptance against `master`'s 44.1 kHz tracker) is
  deleted, with its CLAUDE.md line. `spikes/music_beat/music/` and `certs/` are gitignored data, untouched.
- Live portal shows after the change: `layered` (music_layered's draw loop via `host/live_frames.cpp`) and the
  wave show; record/play unchanged.

### Tests

- Repointed, kept: `test_music_layered.py`, `test_mic_layered.py`, `test_telemetry.py`, `test_alexa.py`,
  `test_monitor_page.py`, `test_mic_capture.py`, `test_patterns_layered.py` (patterns, now under
  `music_layered`), `test_live_portal.py`, `test_cli.py`, `test_export.py`, the calibration tests,
  `test_board_relay.py`, `test_spike_rates.py`.
- `test_music_3d.py` -> `test_beat_tracker.py`: the tracker/front-end/DBN/wave conformance tests and the golden
  fixture (`tests/music_host.cpp`, `tests/data/music_golden.npz`, `tests/wave_frozen.h`) stay; tests of
  `music_3d.ino`, `audio_task.*` or `music_3d`'s `platformio.ini` go.
- `test_music_portal.py` -> `test_audio_core.py`: tests of `FrontConsumer`/`BackConsumer`/`HopConsumer`,
  `stats_json`, `boot_log`, `boot_brightness` stay (via `tests/portal_host.cpp`, renamed
  `audio_core_host.cpp`); tests of `StreamAssembler`, `ws_rate_ok`, `net_audio`, `portal_server`, session
  takeover over WebSocket go.
- Deleted: `test_portal_page.py`, `tests/portal_smoke.py`, and any test that only checks a deleted folder.
- Guard tests that scan source folders (e.g. "no Arduino includes in the host-compilable core", the
  `host/` exclusion guard) are repointed, not dropped.
- `pyproject.toml` / pytest config: nothing new to exclude.

### `just` recipes

- Delete: `lights-3d`, `lights-layered`, `lights-music`, `lights-portal`, `lights-1d`, `setup-arduino`, the
  `fqbn`/`esp32_index` variables.
- `flash`: every remaining sketch is PlatformIO, so `flash` becomes a thin alias of `pio` (same usage text).
- `pio` usage text: only the kept sketches and their flags (drop the music_3d/music_portal-only flags such as
  `-DMUSIC_DEBUG`; per-flag sketch lists reduced to the kept firmwares).
- `header` variable -> `Arduino/music_layered/coordinates.h`.
- Kept: `setup`, `_env*`, `synth`, `calibrate`, `pio`, `flash`, `lights-music-layered`, `mic-test`,
  `live-portal`, `board-relay`, `preview`, `test`.

### Docs

- README rewritten around what exists:
  1. title + one paragraph + the video (with sound) of the tree;
  2. hardware (ESP32, WS2811 strings, INMP441 wiring table, supply notes: brightness 64, capacitor);
  3. setup (`just setup`, PlatformIO, `credentials.h`);
  4. calibration (blinker, recording guide, `just calibrate`, how it works: keep the moving-camera
     explanation, drop "Legacy calibration (static videos)");
  5. the tree firmware (`just lights-music-layered`, flags, Alexa, monitor page, song changes);
  6. board telemetry (`just board-relay`);
  7. PC tools: `just preview`, `just live-portal`;
  8. bench tests: `strip_test`, `mic_test`.
  Removed: "Lights without calibration", "Music show" (music_3d), "Live portal on the ESP32", legacy
  calibration, the old blinking-pattern section if it describes the base-3 legacy code.
- **Video.** The owner's clip: `/home/garamizo/Downloads/WhatsApp Video 2026-12-10 at 22.01.38.mp4`
  (12.7 s, 478x850 portrait, H.264 + AAC audio, 3.1 MB; chosen over an earlier 21.58.44 clip). It is committed as `media/tree.mp4` (unchanged bytes;
  small enough for git, and the repo keeps its own copy). GitHub plays a video with sound inline in a README
  only from a `https://github.com/user-attachments/assets/...` URL (made by dropping the file into any comment
  box or the web editor on github.com; no API can create one); a committed `.mp4` only renders as a link. So
  the README carries, right under the intro, the user-attachments URL on its own line (inline player with
  sound) and below it a plain link to `media/tree.mp4`. The owner makes the URL once (drag `media/tree.mp4` into
  a new-issue comment box on github.com, copy the URL, discard the issue); until then the line is
  `<!-- VIDEO: user-attachments URL goes here -->` and only the link shows. The old GIFs (`img/`, removed in
  50b6994) are not restored.
- **Calibration clip** (owner request, 2026-12-10, after approval): an 8x sped-up, silent copy of the
  calibration recording `/home/garamizo/Videos/tree_calib_450.mp4` (the one the recording guide names and the
  current coordinates come from; 101 s portrait 1080p60) is committed as `media/calibration.mp4` (12.7 s,
  406x720, 30 fps, H.264 CRF 26, no audio, ~0.8 MB; `ffmpeg -i tree_calib_450.mp4 -an -vf
  "setpts=PTS/8,fps=30,scale=-2:720" -c:v libx264 -crf 26 -preset slow -pix_fmt yuv420p -movflags +faststart`).
  The README's calibration section shows it the same way as the tree video: a user-attachments slot comment
  plus a plain link to the file.
- CLAUDE.md: the Layout section rewritten for the new tree (one `music_layered` entry carrying the merged facts
  from `music_3d`/`music_portal` that still apply: tracker, model, mic capture, boot log, stats JSON; no
  entries for deleted folders); the owner's uncommitted CLAUDE.md edit in the main checkout is carried into
  this branch (the main checkout's copy must be discarded with `git checkout CLAUDE.md` before merging);
  `master` -> `main` wherever it names this repo's branch.
- `docs/music_layered_board_test.md`: paths and recipes updated.
- `docs/superpowers/specs/` and `plans/`: kept as the dated record of why things are the way they are
  (*my call*); they describe history and are not updated. `docs/superpowers/handoffs/` (session handoffs, all
  stale) deleted.

### `master` -> `main`

Order, after the branch is merged into `master` (merging is the owner's call):

1. Local: `git branch -m master main` in the main checkout.
2. GitHub (outward-facing, public repo; needs the owner's explicit OK at that moment): `master` on GitHub is
   247 commits behind the local one. Steps: push the local branch (`git push origin main`), switch the
   default branch (`gh repo edit garamizo/xmas-lights --default-branch main`), delete the remote `master`
   (`git push origin --delete master`), then `git branch -u origin/main main` and
   `git remote set-head origin -a`. Before pushing, check the 247 commits carry no secrets (the only committed
   `credentials.h` is `tests/alexa_stubs/credentials.h`, a stub; `common/credentials.h` is gitignored and
   never committed).
3. The memory notes and any doc that says `master` for this repo say `main`.

## Constraints

- The firmware build must stay within its partition (`min_spiffs.csv`, ~70 % today).
- `model_data.h`: tables unchanged, only its generated comment's path (see Python and tools), verified by the
  byte-for-byte regeneration test; `coordinates.h` bytes unchanged.
- Host tests need the FastLED source (`pio pkg install -d Arduino/music_layered` once in the worktree).
- A parallel worktree exists (`.worktrees/narrow-baseline`, spec only, no code): it may name
  `patterns_3d/coordinates.h`; not touched here.

## Verification

1. `pio run -d Arduino/music_layered` (and `strip_test`, `mic_test`, `calibrate_blinker`) build; the
   `music_layered` flash and RAM sizes match a build of 1884b28 within a few hundred bytes (pruned code was not
   linked or is tiny). A bigger difference is investigated before going on.
2. `just test` passes (full suite, slow test included).
3. `just preview playlist 5` renders; `just live-portal up` serves and the page's `layered` show draws.
4. `grep -rn 'music_portal\|music_3d\|patterns_3d\|patterns_layered\|patterns_1d\|colorCode'` over
   README, CLAUDE.md, justfile, `src/`, `tests/`, `Arduino/`, `spikes/` (excluding `docs/superpowers/specs|plans`)
   finds nothing but these historical mentions, which stay: `tests/wave_frozen.h` (a frozen copy of
   `music_3d/wave.h` at f0836c5; never edited) and comments that date a fact to a past firmware (each one
   reviewed, not blanket-allowed).
5. On the tree (owner): flash `just lights-music-layered <port>`; monitor page, `/log`, telemetry lines and
   Alexa behave as before.

## Calls made after review (Codex + builder check)

- The monitor page renderer moves into `music_layered/gen_page.py` (Codex P1: the pre-script loaded
  `music_portal/gen_page.py`).
- `model_data.h`'s generated comment and the exporter's template both name `music_layered`; the regeneration
  test proves the header (Codex P2, builder Q1).
- The exporter keeps requiring an explicit output path (Codex P2).
- `just preview` reads `FRONT_DEG` from `music_layered.ino`; `beatlab.py` and `accept_cpp.py` are repointed;
  the host-compilable-core guard test (`test_music_3d.py` ~1175) is repointed; `audio::boot_brightness` stays
  (`music_layered.ino` uses it).

## Left to the builder

- Exact grep-driven decisions of which `music.py` helpers and `stream_hops.h` constants are still used.
- Splitting test files and naming host drivers within the rules above.
- README wording, within the outline above.
