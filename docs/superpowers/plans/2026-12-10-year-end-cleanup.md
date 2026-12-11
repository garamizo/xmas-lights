# Year-end cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `Arduino/music_layered/` becomes the one self-contained tree firmware; the prototypes, the phone-mic
streaming and the legacy calibration go; docs describe only what remains; the README opens with the video.

**Architecture:** a refactor by moves (`git mv`, so history follows), deletions and repointing. No behaviour
change: the existing host suite plus a firmware size comparison against 1884b28 are the safety net. New tests
are only added where a task creates a new seam (the self-contained page generator).

**Tech Stack:** PlatformIO (ESP32, FastLED, Sinric Pro), C++17 host drivers, Python 3 (pytest), just.

**Spec:** `docs/superpowers/specs/2026-12-10-year-end-cleanup-design.md`

## Global Constraints

- No behaviour change on the tree: same tasks, tracker, show, monitor page, telemetry as 1884b28.
- `music_layered` firmware size within a few hundred bytes of the baseline (Flash and RAM, `pio run` summary);
  baseline recorded in `/tmp/claude-1000/s/854365367873/scratchpad/baseline_build.txt`.
- `coordinates.h` bytes unchanged; `model_data.h` tables unchanged, only its comment lines 2-3 (path), proven by
  `test_regenerates_byte_for_byte`.
- `stats_json` output format unchanged (monitor page and board relay read it).
- `xmas-music-export` keeps requiring `--header` and/or `--golden` (no default output path).
- Moves use `git mv`. Never hand-edit `model_data.h` tables.
- `spikes/music_beat/music/`, `certs/` (gitignored data) untouched; `tests/wave_frozen.h` never edited.
- Do not merge, push, or rename `master` (the owner's call; the GitHub step needs their explicit OK).

**How to run things in this worktree** (no `.env` here; `just test`/`just setup` would build a 6.5 GB venv):

- Tests: `PYTHONPATH=$PWD/src XMAS_FASTLED=/home/garamizo/xmas-lights/Arduino/patterns_layered/.pio/libdeps/nodemcu-32s/FastLED /home/garamizo/xmas-lights/.env/bin/pytest -q -p no:cacheprovider [args]`
  (`PYTHONPATH` puts this worktree's `src/` ahead of the main checkout's editable install). Called `PYTEST` below.
- Firmware: `pio run -d Arduino/<sketch>` (`Arduino/common/credentials.h` is already copied in, gitignored).
- Baseline: full suite at 1884b28 in `/tmp/claude-1000/s/854365367873/scratchpad/baseline_tests.txt`.

## Review Focus

1. The firmware still builds through the pre-script after `music_portal/` is gone: `pio run -d Arduino/music_layered` from a clean `.pio` (Task 1 Step 6).
2. A pruned "streaming" symbol that the mic path in fact used: caught by the size comparison and the build (Task 2 Step 5).
3. `just` recipes nobody's test runs: `just`, `just flash`, `just pio` (usage text, no ports), `just --show calibrate` header path (Task 3 Step 5).
4. `just preview` reads `FRONT_DEG` from `music_layered.ino` and renders (Task 1 Step 7).
5. The live portal still starts and builds its `layered` draw loop (Task 1 Step 7).

---

### Task 1: `music_layered` self-contained; the moved-from firmwares deleted

**Files:**
- Move into `Arduino/music_layered/` (`git mv`):
  - from `music_3d/`: `beat_tracker.h`, `beat_tracker.cpp`, `model_data.h`, `fft.h`, `wave.h`, `audio_rate.h`, `sample_clock.h`, `mic_capture.h`, `mic_capture.cpp`, `mic_capture_core.h`
  - from `music_portal/`: `portal_core.h`, `portal_core.cpp`, `stream_hops.h`, `boot_log.h`, `boot_log.cpp`
  - from `patterns_layered/`: `geometry.h`, `show.h`, `patterns.h`, `host/patterns_host.cpp`, `host/arduino_compat.h` (into `music_layered/host/`)
  - from `patterns_3d/`: `coordinates.h`
  - (each move first removes `music_layered`'s one-line wrapper of the same name: `beat_tracker.cpp`, `mic_capture.cpp`, `portal_core.cpp`, `boot_log.cpp`)
- Delete: the rest of `Arduino/music_3d/`, `Arduino/music_portal/`, `Arduino/patterns_layered/`, `Arduino/patterns_3d/` (incl. `coordinates.h.bak`); `tests/test_portal_page.py`, `tests/portal_smoke.py`
- Modify: `Arduino/music_layered/platformio.ini`, `Arduino/music_layered/gen_page.py`, include lines in moved files (`../patterns_3d/coordinates.h` -> `coordinates.h`), `.gitignore`
- Modify Python: `src/xmas_lights/firmware_host.py`, `firmware_preview.py`, `music.py`, `cli.py` (message text), `spikes/music_beat/live_server.py`, `beatlab.py`, `accept_cpp.py`, `precompute.py`, `make_mixes.py` (wherever they name a moved path)
- Modify tests: every `tests/*.py` and `tests/*.cpp` path to a moved file (`test_music_3d.py`, `test_music_portal.py`, `test_mic_capture.py`, `test_mic_layered.py`, `test_music_layered.py`, `test_patterns_layered.py`, `test_monitor_page.py`, `test_cli.py`, `test_export.py`, `test_live_portal.py`, `test_spike_rates.py`, host drivers' `#include "../Arduino/..."` if any)
- Modify: `justfile` (`header` variable; `preview` unchanged)

**Interfaces:**
- Produces: one sketch dir `Arduino/music_layered` holding every firmware source. `firmware_host.SKETCH = ROOT / "Arduino/music_layered"`; `music.COORDINATES_H = ROOT / "Arduino/music_layered/coordinates.h"`; `music.build_host` compiles `Arduino/music_layered/beat_tracker.cpp` with `-I Arduino/music_layered`.
- `gen_page.py` keeps its CLI (`python gen_page.py` writes `monitor_page.h` next to it; optional HTML path argument as today's `music_portal/gen_page.py` had) and its output bytes.

- [ ] **Step 1: Make the page generator self-contained (test first).** Add to `tests/test_monitor_page.py`:

```python
def test_gen_page_is_self_contained():
    src = (LAYERED / "gen_page.py").read_text()
    assert "music_portal" not in src and "importlib" not in src

def test_gen_page_roundtrip(tmp_path):   # moved from test_music_portal.py, pointed at music_layered/gen_page.py
    ...  # same body as today's: gzip-decompress the generated array == monitor.html bytes
```

Run `PYTEST tests/test_monitor_page.py` -> the new test FAILS (importlib present). Then inline `music_portal/gen_page.py`'s `render()` into `music_layered/gen_page.py` emitting `kMonitorPageGz`/`kMonitorPageGzLen` and `monitor.html` directly (no `.replace`). Before deleting `music_portal/gen_page.py`, check the generated `monitor_page.h` is byte-identical to the one the old script wrote (`cmp`). Run -> PASS.

- [ ] **Step 2: `git mv` the files listed above; delete the four old firmware folders and the two portal-page tests.** Replace `#include "../patterns_3d/coordinates.h"` in `geometry.h` by `#include "coordinates.h"`; `host/patterns_host.cpp`'s `../show.h`/`../patterns.h` includes stay valid. `.gitignore`: drop `Arduino/music_portal/portal_page.h`.

- [ ] **Step 3: `platformio.ini`:** `build_flags = -O2 -DSINRICPRO_NOSSL -DLED_STRIP_RMT_DEFAULT_MEM_BLOCK_SYMBOLS=256` (the three `-I` flags go); rewrite the comments that say sources come from other folders. Keep `build_src_filter = +<*> -<host/>` and `extra_scripts = pre:gen_page.py`.

- [ ] **Step 4: Exporter and model header comment.** In `music.py` `write_header`, the two comment lines become `// Tables for Arduino/music_layered (madmom lite): filterbank, chroma map, int8 LSTM beat network,` and `// online DBN beat tracker. Regenerate: xmas-music-export --header Arduino/music_layered/model_data.h`; apply exactly the same two-line change to `Arduino/music_layered/model_data.h`. `main()` keeps `ap.error("nothing to do...")`; update its description/help texts (`music_layered firmware header`, `music_layered/coordinates.h`).

- [ ] **Step 5: Repoint Python, spikes and tests** to the moved paths (list above). `firmware_host`: one `SKETCH`, FastLED hint `pio pkg install -d Arduino/music_layered`, dependency globs over `SKETCH` and `SKETCH/host`. `firmware_preview`: `FRONT_DEG` from `music_layered.ino`. `cli.py`: message `Arduino/music_layered/`. `live_server.py`: `HEADER` and the FastLED hint. In `test_music_3d.py::test_core_has_no_board_includes` the two folder loops become one over `Arduino/music_layered` (same file names). In `test_music_portal.py` remove `test_gen_page_roundtrip` (moved in Step 1). Then:

Two tests assert the old layout itself and are rewritten, not repointed: `test_mic_capture.py::test_capture_code_lives_in_mic_capture` checks that `music_layered/mic_audio.cpp` (instead of the deleted `audio_task.cpp`) holds none of `i2s_new_channel`, `i2s_channel_read`, `IRAM_ATTR`, `gpio_pulldown_en` while `music_layered/mic_capture.cpp` holds all four, and that `music_layered/mic_capture.h` includes `../common/mic_pins.h`; drop its `tele_link_gen`/`i < 8 &&` lines (they were about `audio_task.cpp`). `test_music_layered.py::test_layered_takes_audio_from_the_mic` asserts `mic_capture.cpp` is the real capture (contains `i2s_channel_read`) instead of the wrapper line. Any other test asserting a wrapper line or an old folder is handled the same way (grep `music_3d\|music_portal\|patterns_3d\|patterns_layered` in `tests/`).

Run: `grep -rn 'music_3d/\|music_portal/\|patterns_3d/\|patterns_layered/\|Arduino", "music_3d\|Arduino", "music_portal\|Arduino", "patterns' src tests spikes Arduino justfile --include=*.py --include=*.cpp --include=*.h --include=*.ini --include=justfile | grep -v wave_frozen.h`
Expected: no output.

- [ ] **Step 6: Build and compare sizes.** `rm -rf Arduino/music_layered/.pio/build && pio run -d Arduino/music_layered` -> SUCCESS; the `RAM:` and `Flash:` lines equal the baseline's within a few hundred bytes. Also `pio run -d Arduino/calibrate_blinker`, `Arduino/strip_test`, `Arduino/mic_test` -> SUCCESS. Install FastLED for this sketch once: `pio pkg install -d Arduino/music_layered` (then `XMAS_FASTLED` may be dropped).

- [ ] **Step 7: Full suite and the tools.** `PYTEST` -> all pass; count = baseline minus the deleted portal-page tests. Then `PYTHONPATH=$PWD/src /home/garamizo/xmas-lights/.env/bin/python -m xmas_lights.firmware_preview playlist 3 --out /tmp/claude-1000/s/854365367873/scratchpad/p.mp4` -> mp4 written; `cd spikes/music_beat && PYTHONPATH=$PWD/../../src /home/garamizo/xmas-lights/.env/bin/python live_server.py --host 127.0.0.1 --port 8769` (no cert: plain http is fine locally) -> "serving on"; then `POST /start` (as `live.html` does; read the handler for its body) to get a `sid`, poll `GET /frame?sid=<sid>` for up to 120 s until it is not 503, and assert with `curl -sS -o f.bin -D h.txt -w '%{http_code}'`: status 200, `f.bin` size `NUM_LEDS*3` bytes (`NUM_LEDS` from `coordinates.h`), an `X-Show` header. Stop the session if the server has a stop route, then kill the server by its pid.

- [ ] **Step 8: Commit** `refactor(music_layered): self-contained; music_3d, music_portal, patterns_3d, patterns_layered folded in or removed`.

### Task 2: Prune the streaming code; `portal` -> `audio`

**Files:**
- Create (by trimming `stream_hops.h` via `git mv`): `Arduino/music_layered/hop.h`: `namespace audio { constexpr int kHop = music::kHop, kRate = music::kRate; struct Hop {...as today...}; }` plus whatever constant `mic_hops.h`/`audio_core` still use (grep).
- Rename: `portal_core.h/.cpp` -> `audio_core.h/.cpp`; `tests/portal_host.cpp` -> `tests/audio_core_host.cpp`; `tests/test_music_portal.py` -> `tests/test_audio_core.py`; `tests/test_music_3d.py` -> `tests/test_beat_tracker.py`.
- Modify: every user of `portal::` (`mic_audio.*`, `mic_hops.h`, `monitor_*`, `music_layered.ino`, `boot_log.*`, `host/live_frames.cpp`, `tests/*host.cpp`), `firmware_host.py`, `music.py` if it names them.

**Interfaces:**
- Produces: namespace `audio` with `Hop`, `kHop`, `kRate`, `Record`, `Snapshot`, `Consumed`, `Frame`, `FrontConsumer`, `BackConsumer`, `HopConsumer`, `BoardStats`, `stats_json`, `boot_brightness`, `BootLog`, `BootRecord`, `BootStage`, `boot_log_format`, `reset_reason_name` (same signatures as `portal::` today).
- Deleted: `StreamAssembler`, `frame_len_ok`, `ws_rate_ok`, `kMaxFrameSamples`, `kFrameHeaderBytes`, `kStaleUs`, `kStaleCloseUs`, `kDriftWindowUs`, `kDriftStepUs` (each only if `grep` finds no user outside the deleted code).

- [ ] **Step 1: Trim the tests first.** In `test_music_portal.py` delete the tests of the deleted API: `test_frame_len_ok`, `test_ws_rate_query`, `test_random_frames_give_hops_on_the_grid`, `test_batched_frame_hops_are_10ms_apart`, `test_delivery_stall_is_not_loss`, `test_jump_with_partial_hop_counts_from_positions`, `test_refused_hops_add_to_next_loss`, `test_backwards_frame_is_rejected`, `test_origin_never_dates_after_arrival_and_drift_is_bounded`, `test_stall_burst_drops_stale_and_closes`, `test_frames_give_the_same_beats_as_hops`, and their helpers. Keep the `consume`, `json`, `ramp`, `bootlog`, two-stage tests (the generation-fence tests stay: rename "takeover" to "generation change" in names/docstrings only). In `portal_host.cpp` delete modes `framelen`, `rateq`, `frames`; keep `track` but feed its plain `music::BeatTracker` the quantised audio in whole hops directly instead of through `StreamAssembler` (it stays the independent reference of `test_consume_matches_track`: a sequential tracker vs the two-stage consumers); if a kept mode builds its hops through `StreamAssembler`, build `Hop`s directly (consecutive `end_pos`, `t_end_us` 10 ms apart, as the assembler produced for in-order frames). Run `PYTEST tests/test_music_portal.py` -> PASS (still against the old code).

- [ ] **Step 2: Delete the streaming API** (list above) from `stream_hops.h` / `portal_core.*`; `git mv stream_hops.h hop.h` and fix includes. Reword comments that speak of the phone, page, WebSocket or takeover to the mic, without code change.

- [ ] **Step 3: Rename** files and namespace `portal` -> `audio` (sed over `Arduino/music_layered`, `tests/*.cpp`, `tests/*.py`, `src/`, `spikes/`; check each hit: `portal` in prose about the live portal stays). Rename the test files and the host driver; update `firmware_host.py`/fixtures that compile them.

- [ ] **Step 4: Prune test_beat_tracker.py**: drop docstring mentions of `audio_task.*`/`music_3d.ino`; nothing else is music_3d-only (verify: `grep -n 'audio_task\|music_3d' tests/test_beat_tracker.py` shows only historical prose about the fixture, if any).

- [ ] **Step 5: Verify.** `grep -rn 'portal::\|StreamAssembler\|ws_rate_ok\|frame_len_ok\|stream_hops' Arduino src tests spikes` -> no output. Clean `pio run -d Arduino/music_layered` -> SUCCESS, sizes as Task 1 within a few hundred bytes (smaller is fine). `PYTEST` -> all pass.

- [ ] **Step 6: Commit** `refactor(music_layered): drop the phone streaming code; portal namespace -> audio`.

### Task 3: Remove the legacy and small firmware, the legacy calibration, and their recipes

**Files:**
- Delete: `Arduino/patterns_1d/`, `Arduino/calibrate_xmas_tree_colorCode/`, `Arduino/pulsing/`, `Arduino/test_blink/`, `src/xmas_lights/core.py`, `src/xmas_lights/ba.py`, `notebooks/`, `spikes/music_beat/compare_rates.py`, `docs/superpowers/handoffs/`
- Modify: `pyproject.toml` (drop `torch`; drop the `notebook` extra), `justfile`, `Arduino/common/alexa.h` comments if they list removed sketches

- [ ] **Step 1: Check nothing imports what goes:** `grep -rn 'xmas_lights.core\|xmas_lights.ba\|import torch\|compare_rates\|patterns_1d\|colorCode' src tests spikes Arduino justfile pyproject.toml` -> only the files being deleted (and `tests/test_spike_rates.py` only if it imports `compare_rates`; if it does, keep the part that tests `beatlab`).

- [ ] **Step 2: Delete** the files above. `pyproject.toml`: dependencies without `torch`; `[project.optional-dependencies]` without `notebook`; description "Christmas-tree LED calibration and firmware tools".

- [ ] **Step 3: justfile.** Delete `fqbn`, `esp32_index`, `setup-arduino`, `lights-3d`, `lights-layered`, `lights-music`, `lights-portal`, `lights-1d`. `setup`: `pip install -e '.[dev,music]'`. `flash`: `flash *args:` -> `exec {{just_executable()}} pio "$@"` with a comment saying every firmware is PlatformIO. `pio` usage: sketches line lists from the glob (unchanged code); the credentials note names only `music_layered`; each flag line names only kept sketches (`calibrate_blinker`, `strip_test`, `mic_test`, `music_layered`); drop `-DMUSIC_DEBUG` and any flag no kept sketch reads (verify each with `grep -rn 'FLAG' Arduino/<kept>`). `header := "Arduino/music_layered/coordinates.h"` (if not done in Task 1). `live-portal` comment: drop "or the music_3d wave show" wording only if the page no longer offers it (it does: the wave show stays; reword to "the wave show").

- [ ] **Step 4:** `PYTEST -m "not slow"` -> pass (test count = Task 2's minus none; no test covered the removed files except via imports checked in Step 1).

- [ ] **Step 5: Recipes by hand.** `just --list` -> no removed recipe; `just flash` and `just pio` (no args) -> usage with the four sketches and no error; `just --show calibrate` and `just --evaluate header` -> `Arduino/music_layered/coordinates.h`.

- [ ] **Step 6: Commit** `chore: remove legacy firmware, the static-camera calibration and their recipes`.

### Task 4: Docs and the video

**Files:**
- Create: `media/tree.mp4` (copy of `/home/garamizo/Downloads/WhatsApp Video 2026-12-10 at 22.01.38.mp4`, bytes unchanged)
- Create: `media/calibration.mp4` (8x sped-up silent copy of `/home/garamizo/Videos/tree_calib_450.mp4`, command in the spec; rendered in the scratchpad at `/tmp/claude-1000/s/854365367873/scratchpad/calibration.mp4`)
- Modify: `README.md`, `CLAUDE.md`, `docs/music_layered_board_test.md`

- [ ] **Step 1: Videos.** `cp` the clip to `media/tree.mp4`; `cmp` against the source -> identical. Copy the rendered calibration clip to `media/calibration.mp4`; `ffprobe` -> ~12.7 s, 406x720, no audio stream.

- [ ] **Step 2: README** rewritten in the spec's eight-part outline (Docs section). Under the intro: the line `<!-- VIDEO: user-attachments URL goes here (drag media/tree.mp4 into a comment box on github.com, copy the URL) -->` and below it `[Watch the tree (with sound)](media/tree.mp4)`. Facts come from the current README/CLAUDE.md sections being kept (hardware, INMP441 wiring table, music_layered, telemetry, live portal, preview, recording guide, how the calibration works); delete "Lights without calibration", "Music show" (music_3d), "Live portal on the ESP32", "Legacy calibration (static videos)", and the "Blinking Pattern" section if it describes the base-3 legacy code (keep it if it describes the Manchester code). In the calibration section (after the recording guide or at the head of "How the calibration works"): `<!-- VIDEO: user-attachments URL for media/calibration.mp4 -->` and `[The calibration walk-around, 8x speed](media/calibration.mp4)`. Every `just` recipe it names must exist (`just --list`).

- [ ] **Step 3: CLAUDE.md.** Rewrite Layout: `calibrate_blinker` (header path `music_layered/coordinates.h`), `common/`, `mic_test/`, `strip_test/`, `music_layered/` (one entry: the current music_layered text plus, from the music_3d/music_portal entries, what still holds: tracker and model facts (22 kHz, network 7, CC BY-NC-SA), `mic_capture*`, `sample_clock.h`, `boot_log.*`, `audio_core.*`, the heap-allocated tracker, host tests `test_beat_tracker.py`/`test_audio_core.py`), `src/xmas_lights/` without the legacy modules, no `notebooks/`. Calibration pipeline without the Legacy line. Gotchas: drop the `compare_rates.py` line and the cv2-frames line only if it is about `core.py` (`read_video` is legacy: drop). The current uncommitted owner edit (legacy-sketch sentence) is superseded by the rewrite. The default branch is named `main`.

- [ ] **Step 4: Board checklist** `docs/music_layered_board_test.md`: paths/recipes updated (grep for removed names).

- [ ] **Step 5: Verify.** `grep -rn 'music_portal\|music_3d\|patterns_3d\|patterns_layered\|patterns_1d\|colorCode\|lights-portal\|lights-music \|lights-3d\|lights-1d\|lights-layered\|bundle_adjust\|core\.py\|ba\.py' README.md CLAUDE.md justfile src tests spikes Arduino docs/music_layered_board_test.md | grep -v wave_frozen.h` -> only reviewed historical mentions (none expected in README/CLAUDE.md). `grep -n 'master' README.md CLAUDE.md` -> none naming this repo's branch.

- [ ] **Step 6: Commit** `docs: README with the tree video, CLAUDE.md and checklist for the cleaned-up layout`.

### Task 5: Final verification (no commit unless a fix is needed)

- [ ] `PYTEST` (full, slow included) -> all pass; record the count and the head commit.
- [ ] Clean builds of all four sketches -> SUCCESS; `music_layered` sizes vs baseline recorded.
- [ ] Then the regular review and the Codex review in parallel on `1884b28..HEAD` (per the owner's CLAUDE.md), fix valid findings in one pass, rerun the suite.
- [ ] Completion report lists as **pending, owner**: (a) on the tree, `just lights-music-layered <port>`: monitor page, `/log`, telemetry lines in `just board-relay tail`, Alexa on/off/brightness behave as before; (b) the README video URL (drag `media/tree.mp4` into a comment box on github.com); (c) merge into `master`.

### Deferred: `master` -> `main` (after the owner merges; GitHub steps only with the owner's explicit OK)

- [ ] Local: `git branch -m master main` in the main checkout.
- [ ] Before any push: `git log origin/master..main --name-only` reviewed for secrets (expected: only `tests/alexa_stubs/credentials.h`, a stub; `Arduino/common/credentials.h` never committed).
- [ ] With the OK: `git push -u origin main`; `gh repo edit garamizo/xmas-lights --default-branch main`; `git push origin --delete master`; `git remote set-head origin -a`.
- [ ] Memory notes say `main`.
