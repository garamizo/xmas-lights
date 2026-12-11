"""The tracker stages (`Arduino/music_layered/audio_core.*`: FrontConsumer, BackConsumer, stats JSON, boot
brightness) and the boot log, host-compiled through `tests/audio_core_host.cpp` (modes and file formats are
listed there)."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from xmas_lights import music

ROOT = Path(__file__).resolve().parents[1]

needs_cxx = pytest.mark.skipif(not shutil.which("c++"), reason="needs a host C++ compiler")

H = music.HOP  # samples per hop (220 at 22 kHz)


@pytest.fixture(scope="session")
def host(tmp_path_factory):
    return music.build_host(tmp_path_factory.mktemp("music_host"))


@pytest.fixture(scope="session")
def audio_core_host(tmp_path_factory):
    exe = tmp_path_factory.mktemp("audio_core_host") / "audio_core_host"
    subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Wextra",
                    "-I", str(ROOT / "Arduino" / "music_layered"), "-I", str(ROOT / "Arduino" / "music_layered"),
                    str(ROOT / "tests" / "audio_core_host.cpp"), str(ROOT / "Arduino" / "music_layered" / "audio_core.cpp"),
                    str(ROOT / "Arduino" / "music_layered" / "boot_log.cpp"),
                    str(ROOT / "Arduino" / "music_layered" / "beat_tracker.cpp"),
                    "-o", str(exe)], check=True)
    return exe


@pytest.fixture(scope="module")
def fix():
    with np.load(ROOT / "tests" / "data" / "music_golden.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _consume(exe, audio, script, **kw):
    """script: ("live", gen) | ("hop", gen, lost) | ("seek", hop_index). Rows per hop: processed, new_session,
    emitted, discontinuities, full_resets, frame, downbeat, period_s, meter, snapshot.processed (see audio_core_host.cpp)."""
    recs = []
    for r in script:
        recs.append((1, r[1], 0) if r[0] == "live" else (2, r[1], r[2]) if r[0] == "hop" else (3, r[1], 0))
    data = np.concatenate([[len(audio)], audio, np.array(recs, np.float32).ravel()])
    out = music.run_host(exe, "consume", data, cols=10, **kw)
    return out


def _quantised(fix):
    x = music.synth_clip(int(fix["seed"]))
    x = x[: len(x) // H * H]
    return np.clip(np.round(x * 32768), -32768, 32767).astype(np.float32) / 32768


@needs_cxx
def test_consume_matches_track(host, audio_core_host, fix):
    q = _quantised(fix)
    ref = music.run_host(host, "track", q, cols=3)  # the plain sequential tracker on the same int16 audio
    nh = len(q) // H
    out = _consume(audio_core_host, q, [("live", 1)] + [("hop", 1, 0)] * nh)
    assert out[:, 0].all()
    assert out[0, 1] == 1 and not out[1:, 1].any()
    got = out[out[:, 2] == 1][:, 5:8]
    assert len(ref) > 10 and np.array_equal(got, ref)


@needs_cxx
def test_consume_new_generation_fences_old_hops(audio_core_host, fix):
    q = _quantised(fix)
    nh = len(q) // H
    n1 = 800  # the first 8 s as generation 1
    script = [("live", 1)] + [("hop", 1, 0)] * n1 + [("live", 2)] + [("hop", 1, 0)] * 5
    script += [("seek", 0)] + [("hop", 2, 0)] * nh
    out = _consume(audio_core_host, q, script)
    hops = out  # one row per ("hop") record
    assert len(hops) == n1 + 5 + nh
    stale = hops[n1:n1 + 5]
    assert not stale[:, 0].any() and not stale[:, 1].any() and not stale[:, 2].any()
    g2 = hops[n1 + 5:]
    assert g2[0, 1] == 1 and g2[0, 0] == 1 and not g2[1:, 1].any()
    # a freshly constructed tracker on the same audio
    fresh = _consume(audio_core_host, q, [("live", 7)] + [("hop", 7, 0)] * nh)
    want = fresh[fresh[:, 2] == 1][:, 5:8]
    got = g2[g2[:, 2] == 1][:, 5:8]
    assert len(want) > 10 and np.array_equal(got, want)


@needs_cxx
def test_consume_loss_gives_short_discontinuity(audio_core_host, fix):
    q = _quantised(fix)
    script = [("live", 1)] + [("hop", 1, 0)] * 300 + [("hop", 1, 2 * H)] + [("hop", 1, 0)] * 10
    out = _consume(audio_core_host, q, script)
    assert out[299, 3] == 0 and out[300, 3] == 1
    assert out[:, 4].max() == 0 and out[-1, 3] == 1


def _json(exe, **kw):
    with tempfile.TemporaryDirectory() as d:
        fi, fo = Path(d) / "in.f32", Path(d) / "out.txt"
        fi.write_bytes(b"")
        subprocess.run([str(exe), "json", str(fi), str(fo)] + [f"{k}={v}" for k, v in kw.items()], check=True)
        n, text = fo.read_text().split("\n", 1)
    return int(n), text


@needs_cxx
def test_stats_json_roundtrip(audio_core_host):
    n, text = _json(audio_core_host)
    assert n == len(text) > 0
    j = json.loads(text)
    assert list(j) == ["gen", "processed", "level", "gain", "gate", "calm", "stopped", "ended", "contrast",
                       "periodicity", "strength", "meter", "discontinuities", "full_resets", "th", "acts",
                       "events", "board"]
    assert (j["gen"], j["processed"], j["level"], j["gain"]) == (3, 1234, -23.5, 6.0)
    assert (j["gate"], j["calm"], j["stopped"], j["ended"]) == (True, False, True, False)
    assert (j["contrast"], j["periodicity"], j["strength"], j["meter"]) == (0.4, 0.5, 0.75, 3)
    assert (j["discontinuities"], j["full_resets"]) == (7, 2)
    assert j["th"] == [0.45, 0.35, 8, 2]  # beat_tracker.h kCalm*
    assert j["acts"] == [[H, 0.125], [2 * H, 0.5], [3 * H, 0.999]]
    assert j["events"] == [{"pos": 2 * H, "down": True, "period": 0.4688, "s": 0.8},
                           {"pos": 3 * H, "down": False, "period": 0.4688, "s": 0.5}]
    assert j["board"] == {
        "hop_mean_ms": 1.5, "hop_max_ms": 4.25, "heap_free": 100000, "heap_min": 90000, "heap_largest": 60000,
        "stack_free": 2000, "fps": 59.5, "draw_p99_ms": 3.5, "draw_max_ms": 6.0, "age_p95_ms": 12.5,
        "overruns": 1, "queue_peak": 9, "stale_hops": 2, "sends_skipped": 3, "ring_overflow": 4,
        "rssi": -61, "lateness_max_ms": 7.5, "uptime_s": 99}


@needs_cxx
def test_stats_json_too_small_buffer(audio_core_host):
    n, text = _json(audio_core_host, cap=64)
    assert n == 0 and text == ""


@needs_cxx
def test_meter_accessor(audio_core_host, fix):
    q = _quantised(fix)
    out = _consume(audio_core_host, q, [("live", 1)] + [("hop", 1, 0)] * (len(q) // H))
    assert out[-1, 8] == 4  # snapshot().meter after the 4/4 synth clip


@needs_cxx
def test_consume_processed_is_last_end_pos_and_resets(audio_core_host, fix):
    q = _quantised(fix)
    script = [("live", 1)] + [("hop", 1, 0)] * 10 + [("live", 2), ("hop", 1, 0)] + [("seek", 0)] + [("hop", 2, 0)] * 3
    out = _consume(audio_core_host, q, script)
    assert list(out[:10, 9]) == [H * (k + 1) for k in range(10)]
    assert out[10, 0] == 0 and out[10, 9] == 10 * H  # stale hop: tracker untouched
    assert list(out[11:, 9]) == [H, 2 * H, 3 * H]


@needs_cxx
def test_consume_counters_cumulative_across_sessions(audio_core_host, fix):
    q = _quantised(fix)
    script = ([("live", 1)] + [("hop", 1, 0)] * 100 + [("hop", 1, 2 * H)] + [("hop", 1, 0)] * 5
              + [("live", 2), ("seek", 0)] + [("hop", 2, 0)] * 20)
    out = _consume(audio_core_host, q, script)
    assert out[100, 3] == 1 and out[105, 3] == 1
    assert out[106, 1] == 1 and (out[106:, 3] == 1).all() and (out[:, 4] == 0).all()


@needs_cxx
def test_two_stages_match_sequential(audio_core_host, fix):
    """The board runs the front stage on core 0 and the back stage on core 1 with frames in flight between
    them. Without a generation change in flight, any lag gives the sequential rows exactly: gaps (short, long and a
    storm) are carried to the back half in the next frame."""
    x = _quantised(fix)
    n = len(x) // H
    script = [("live", 1)] + [("hop", 1, 0)] * 200 + [("hop", 1, H * 3)] + [("hop", 1, 0)] * 100
    script += [("hop", 1, 50000)] + [("hop", 1, 0)] * 100
    script += ([("hop", 1, H)] + [("hop", 1, 0)] * 5) * 11  # 11 short gaps within 10 s: a storm
    script += [("hop", 1, 0)] * (n - 200 - 1 - 100 - 1 - 100 - 66 - 400)
    want = _consume(audio_core_host, x, script)
    assert want[:, 2].sum() >= 10 and want[-1, 4] >= 2 and want[-1, 3] >= 13  # beats, 2 full resets, gaps
    for lag in (0, 1, 4):
        assert np.array_equal(_consume(audio_core_host, x, script, lag=lag), want), lag


@needs_cxx
def test_two_stages_generation_change_drops_frames_in_flight(audio_core_host, fix):
    """A generation change while frames are in flight: the back stage drops the old session's frames (none is processed
    after the switch), and the new session is the sequential one's, row for row."""
    x = _quantised(fix)
    script = [("live", 1)] + [("hop", 1, 0)] * 300 + [("live", 2), ("seek", 0)] + [("hop", 2, 0)] * 400
    want = _consume(audio_core_host, x, script)
    got = _consume(audio_core_host, x, script, lag=4)
    assert len(got) == len(want) == 700
    assert want[:300, 0].all() and got[:296, 0].all() and not got[296:300, 0].any()  # 4 in flight: dropped
    assert got[300, 1] == 1 and np.array_equal(got[300:], want[300:])


@needs_cxx
def test_two_stages_generation_change_drops_new_session_frame(audio_core_host, fix):
    """Two generation changes within the frames in flight: the second session's only frame (its new-session
    frame) is dropped at the back stage, and the third session's first frame rebuilds the back half: its session is the
    sequential one's, row for row."""
    x = _quantised(fix)
    script = [("live", 1)] + [("hop", 1, 0)] * 300 + [("live", 2), ("seek", 0), ("hop", 2, 0)]
    script += [("live", 3), ("seek", 0)] + [("hop", 3, 0)] * 400
    want = _consume(audio_core_host, x, script)
    got = _consume(audio_core_host, x, script, lag=4)
    assert len(got) == len(want) == 701
    assert want[300, 0] and want[300, 1] == 1 and not got[300, 0]  # session 2's frame: never processed
    assert got[301, 1] == 1 and np.array_equal(got[301:], want[301:])


def _ramp(exe, rows):
    return [int(v) for v in music.run_host(exe, "ramp", np.array(rows, np.float32))]


@needs_cxx
def test_boot_brightness_holds_low_until_the_server_then_ramps(audio_core_host):
    # (now_us, start_us, lo, hi, ramp_us); start -1: the server is not up yet
    R = 3_000_000
    rows = [(0, -1, 8, 64, R), (9e6, -1, 8, 64, R),            # dim while WiFi and the server come up
            (5e6, 5e6, 8, 64, R), (6.5e6, 5e6, 8, 64, R),       # ramp start, halfway
            (8e6, 5e6, 8, 64, R), (60e6, 5e6, 8, 64, R),        # end of the ramp, long after
            (4e6, 5e6, 8, 64, R),                               # before the start (clock read early)
            (0, -1, 8, 4, R), (7e6, 5e6, 8, 4, R)]              # a target below the boot level: never above it
    assert _ramp(audio_core_host, rows) == [8, 8, 8, 36, 64, 64, 8, 4, 4]


def _bootlog(exe, ops, tmp_path):
    """ops: lines "start <reason>", "stage <n>", "up <seconds>", "scribble <slot>"; returns the formatted log."""
    fi, fo = tmp_path / "ops.txt", tmp_path / "log.txt"
    fi.write_text("".join(o + "\n" for o in ops))
    subprocess.run([str(exe), "bootlog", str(fi), str(fo)], check=True)
    return fo.read_text().splitlines()


@needs_cxx
def test_boot_log_records_reason_stage_and_uptime(audio_core_host, tmp_path):
    # reasons are esp_reset_reason_t values: 1 power on, 9 brownout, 4 panic
    got = _bootlog(audio_core_host, ["start 1", "stage 1", "stage 2", "up 3",
                                 "start 9", "stage 4", "up 37",
                                 "start 4", "stage 5", "up 125",
                                 "start 1"], tmp_path)
    assert got == ["boot 1: reset power on, reached WiFi connected, ran 3 s",
                   "boot 2: reset BROWNOUT, reached full brightness, ran 37 s",
                   "boot 3: reset PANIC (crash), reached streaming, ran 125 s",
                   "boot 4: reset power on, reached booted, ran 0 s (this boot)"]


@needs_cxx
def test_boot_log_keeps_the_last_16_and_skips_damaged_records(audio_core_host, tmp_path):
    ops = []
    for k in range(20):
        ops += ["start 1", f"up {k}"]
    got = _bootlog(audio_core_host, ops, tmp_path)
    assert len(got) == 16 and got[0].startswith("boot 5:") and got[-1].startswith("boot 20:")
    # a record whose sequence number does not match its slot (damaged blob) is skipped, not printed as garbage
    got = _bootlog(audio_core_host, ops + ["scribble 7"], tmp_path)
    assert len(got) == 15 and not any(l.startswith("boot 7:") for l in got)
