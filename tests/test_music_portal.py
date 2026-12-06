"""music_portal: the host-compiled stream assembler (`Arduino/music_portal/stream_hops.h`) through
`tests/portal_host.cpp` (modes and file formats are listed there)."""
import gzip
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from xmas_lights import music

ROOT = Path(__file__).resolve().parents[1]

needs_cxx = pytest.mark.skipif(not shutil.which("c++"), reason="needs a host C++ compiler")

T0 = 5_000_000_000  # board-clock arrival of the first frame [us]; > 2^32 so the hi/lo split matters
HOP_US = 10_000
H = music.HOP  # samples per hop (220 at 22 kHz)


@pytest.fixture(scope="session")
def host(tmp_path_factory):
    return music.build_host(tmp_path_factory.mktemp("music_host"))


@pytest.fixture(scope="session")
def portal_host(tmp_path_factory):
    exe = tmp_path_factory.mktemp("portal_host") / "portal_host"
    subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Wextra",
                    "-I", str(ROOT / "Arduino" / "music_3d"), "-I", str(ROOT / "Arduino" / "music_portal"),
                    str(ROOT / "tests" / "portal_host.cpp"), str(ROOT / "Arduino" / "music_portal" / "portal_core.cpp"),
                    str(ROOT / "Arduino" / "music_portal" / "boot_log.cpp"),
                    str(ROOT / "Arduino" / "music_3d" / "beat_tracker.cpp"),
                    "-o", str(exe)], check=True)
    return exe


@pytest.fixture(scope="module")
def fix():
    with np.load(ROOT / "tests" / "data" / "music_golden.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _framelen(exe, sizes):
    return [int(v) for v in music.run_host(exe, "framelen", np.array(sizes, np.float32))]


def _t(hi, lo):
    return hi.astype(np.int64) * (1 << 24) + lo.astype(np.int64)


def _frames_raw(exe, script):
    """script: (first, n, arrival_us, accept) per frame. Returns the hop rows as arrays plus the
    (frame index, code) of every non-OK push (1 backwards, 2 stale)."""
    recs = []
    for first, n, arrival, accept in script:
        hi, lo = music._split_us(arrival)
        recs.append([first, n, hi, lo, accept])
    out = music.run_host(exe, "frames", np.array(recs, np.float64), cols=9)
    hops = out[out[:, 0] == 1]
    ev = out[out[:, 0] == 2]
    return SimpleNamespace(
        end_pos=hops[:, 1].astype(np.int64), lost=hops[:, 2].astype(np.int64),
        t_end=_t(hops[:, 3], hops[:, 4]), arrival=_t(hops[:, 5], hops[:, 6]),
        x0=hops[:, 7].astype(np.int64), x440=hops[:, 8].astype(np.int64),
        codes=[int(c) for c in ev[:, 1]], code_frames=[int(f) for f in ev[:, 2]])


_frames = _frames_raw


def contiguous_frames(seed, seconds, max_len=1024):
    """Contiguous frames of random length 1..max_len covering `seconds`, each arriving at its end's real time."""
    rng = np.random.default_rng(seed)
    total, at, script = int(seconds * music.SR), 0, []
    while at < total:
        n = int(min(rng.integers(1, max_len + 1), total - at))
        at += n
        script.append((at - n, n, T0 + at * 1_000_000 // music.SR, 1))
    return script


def twenty_ms(k0, k1, arrival_of):
    """Frames k0..k1-1 of 2 hops (20 ms) with arrival_of(k)."""
    return [(2 * H * k, 2 * H, arrival_of(k), 1) for k in range(k0, k1)]


def stalled_frames(stall_ms):
    """1 s of 20 ms frames on time, then `stall_ms` of frames arriving together at the end of the stall."""
    k_stall = stall_ms // 20
    on_time = lambda k: T0 + (k + 1) * 20_000  # noqa: E731
    return (twenty_ms(0, 50, on_time)
            + twenty_ms(50, 50 + k_stall, lambda k: on_time(50 + k_stall - 1)))


@needs_cxx
def test_frame_len_ok(portal_host):
    # header 4 bytes + 1..1024 int16 samples: 1024 samples (2052 bytes) accepted, 1025 (2054) refused
    assert _framelen(portal_host, [0, 4, 5, 6, 7, 8, 2052, 2053, 2054, 4100]) == [0, 0, 0, 1, 0, 1, 1, 0, 0, 0]


def _rateq(exe, queries, tmp_path):
    fi, fo = tmp_path / "q.txt", tmp_path / "o.f32"
    fi.write_text("".join(q + "\n" for q in queries))
    subprocess.run([str(exe), "rateq", str(fi), str(fo)], check=True)
    return [int(v) for v in np.frombuffer(fo.read_bytes(), "<f4")]


@needs_cxx
def test_ws_rate_query(portal_host, tmp_path):
    # the page connects to /ws?rate=22000; a page from before a reflash (another rate, or none) is refused
    ok = ["rate=22000", "x=1&rate=22000", "rate=22000&x=1"]
    bad = ["", "rate=44100", "rate=220000", "rate=22000x", "rate=2200", "xrate=22000", "rate=", "rate"]
    assert _rateq(portal_host, ok + bad, tmp_path) == [1] * len(ok) + [0] * len(bad)


@needs_cxx
def test_random_frames_give_hops_on_the_grid(portal_host):
    rows = _frames(portal_host, contiguous_frames(seed=1, seconds=10))
    assert len(rows.end_pos) == 1000
    assert list(rows.end_pos) == [H * (k + 1) for k in range(len(rows.end_pos))]
    assert not rows.lost.any() and (rows.x0 == (rows.end_pos - H) & 0x7fff).all()
    assert (rows.x440 == (rows.end_pos - 1) & 0x7fff).all()
    assert not rows.codes


@needs_cxx
def test_batched_frame_hops_are_10ms_apart(portal_host):
    rows = _frames(portal_host, [(0, 2 * H, T0, 1)])
    assert rows.t_end[1] - rows.t_end[0] == HOP_US and (rows.arrival == T0).all()
    assert rows.t_end[1] == T0  # the origin is anchored so that the frame end maps to its arrival


@needs_cxx
def test_delivery_stall_is_not_loss(portal_host):
    # script (1.5 s) is shorter than one 2 s drift window, so no drift correction can fire
    rows = _frames(portal_host, stalled_frames(stall_ms=500))
    origin = T0  # first frame: 2 hops (20 ms) arriving at T0 + 20 ms
    assert not rows.lost.any() and not rows.codes
    assert (rows.t_end == origin + rows.end_pos * 1_000_000 // music.SR).all()
    assert (np.diff(rows.t_end) == HOP_US).all()
    assert (rows.arrival - rows.t_end).max() >= 490_000


@needs_cxx
def test_jump_with_partial_hop_counts_from_positions(portal_host):
    # frame 1 ends mid-hop (samples 220..299 never complete a hop); frame 2 starts at 500, so the hop
    # 440..659 is incomplete too; the next whole hop is 660..879
    rows = _frames(portal_host, [(0, 300, T0, 1), (500, 400, T0 + 30_000, 1)])
    assert list(rows.end_pos) == [220, 880] and list(rows.lost) == [0, 660 - 220]


@needs_cxx
def test_refused_hops_add_to_next_loss(portal_host):
    rows = _frames(portal_host, [(0, 220, T0, 1), (220, 440, T0 + 20_000, 0), (660, 220, T0 + 30_000, 1)])
    assert list(rows.end_pos) == [220, 880] and list(rows.lost) == [0, 440]  # the two refused hops


@needs_cxx
def test_backwards_frame_is_rejected(portal_host):
    out = _frames_raw(portal_host, [(0, 440, T0, 1), (220, 220, T0 + 10_000, 1)])
    assert out.codes == [1] and list(out.end_pos) == [220, 440]


def _drift_script(seed, ppm, seconds=60):
    """20 ms frames of a phone whose sample clock runs `ppm` slow (+) or fast (-) against the board, with
    random transport delays of 0..80 ms (FIFO: arrivals never go back)."""
    rng = np.random.default_rng(seed)
    script, prev = [], 0
    for k in range(seconds * 50):
        ideal = (k + 1) * 20_000 * (1 + ppm * 1e-6)
        arr = max(prev, T0 + int(ideal) + int(rng.integers(0, 80_001)))
        prev = arr
        script.append((2 * H * k, 2 * H, arr, 1))
    return script


def _origins(rows):
    return rows.t_end - rows.end_pos * 1_000_000 // music.SR


@needs_cxx
def test_origin_never_dates_after_arrival_and_drift_is_bounded(portal_host):
    # (a) phone clock 200 ppm slow: lateness grows, the upward corrections are <= 2000 us, one per 2 s window
    rows = _frames(portal_host, _drift_script(seed=1, ppm=200))
    assert not rows.lost.any() and not rows.codes
    assert (rows.t_end <= rows.arrival).all()
    origin = _origins(rows)
    step = np.diff(origin)
    up = np.flatnonzero(step > 0)
    assert len(up) > 0 and step[up].max() <= 2000
    assert (np.diff(rows.arrival[up + 1]) >= 2_000_000).all()
    assert (rows.arrival - rows.t_end)[-1] < 100_000
    # (b) phone clock 200 ppm fast: arrivals get earlier against the board, the min-anchor moves the origin
    # down; windows still never correct by more than 2000 us and no hop is dated after its arrival
    rows = _frames(portal_host, _drift_script(seed=2, ppm=-200))
    assert not rows.lost.any() and not rows.codes
    assert (rows.t_end <= rows.arrival).all()
    origin = _origins(rows)
    step = np.diff(origin)
    assert step.max() <= 2000 and origin[-1] < origin[0]
    assert (rows.arrival - rows.t_end)[-1] < 100_000


def _stale_script(catch_up=None, n_frames=300):
    """20 ms frames, arrivals non-decreasing (one TCP stream): the first 10 on time (they anchor the origin),
    then every frame arrives 1.2 s late. With `catch_up` = (k0, k1): frames k0..k1-1 arrive together at the
    instant of frame k0-1's arrival (the backlog flushes; frame k1-1 is then on time, so hops late by
    <= 1 s end the stale run), and later frames arrive 1.2 s late again."""
    def arrival(k):
        on_time = T0 + (k + 1) * 20_000
        if catch_up and catch_up[0] <= k < catch_up[1]:
            return T0 + catch_up[0] * 20_000 + 1_200_000
        return on_time if k < 10 else on_time + 1_200_000
    return twenty_ms(0, n_frames, arrival), arrival


def _first_close(arrival, run_first, n_frames):
    return next(k for k in range(run_first + 1, n_frames)
                if arrival(k) - arrival(run_first) >= 2_000_000)


@needs_cxx
def test_stall_burst_drops_stale_and_closes(portal_host):
    # (a) 1 s on time, nothing for 1.5 s, then the 1.5 s of frames in one burst at one instant
    on_time = lambda k: T0 + (k + 1) * 20_000  # noqa: E731
    burst_at = on_time(124)
    script = (twenty_ms(0, 50, on_time) + twenty_ms(50, 125, lambda k: burst_at)
              + twenty_ms(125, 175, on_time))
    rows = _frames(portal_host, script)
    assert not rows.codes
    assert ((rows.arrival - rows.t_end) <= 1_000_000).all()  # nothing stale is emitted
    first = int(np.flatnonzero(rows.arrival >= burst_at)[0])  # the first hop emitted from the burst
    assert (rows.lost[:first] == 0).all()
    assert rows.lost[first] > 0 and rows.lost[first] % H == 0
    assert (rows.end_pos[first] - H - rows.lost[first]) == rows.end_pos[first - 1]
    dropped_end = rows.end_pos[first] - H  # the last dropped hop: stale, dated on the grid from origin T0
    assert burst_at - (T0 + dropped_end * 1_000_000 // music.SR) > 1_000_000
    assert rows.arrival[first] - rows.t_end[first] <= 1_000_000
    assert (rows.lost[first + 1:] == 0).all()  # later hops, burst and on-time frames alike, are contiguous
    assert rows.end_pos[-1] == 2 * H * 175
    # (b) frames keep arriving every 20 ms but 1.2 s late for 2.1 s
    script, arrival = _stale_script(None)
    want = _first_close(arrival, 10, 200)
    rows = _frames(portal_host, script)
    assert rows.codes[0] == 2 and rows.code_frames[0] == want and want == 110
    # (c) as (b) but the backlog flushes 1.5 s into the run: frames 85..144 arrive together (monotone arrivals),
    # the later ones of them are within 1 s of their mapping, so the run ends; then 1.2 s late again
    script, arrival = _stale_script(catch_up=(85, 145))
    assert all(arrival(k) <= arrival(k + 1) for k in range(299))
    rows = _frames(portal_host, script)
    assert arrival(85) - arrival(10) < 2_000_000  # the first run does not reach 2 s by itself
    want = _first_close(arrival, 145, 300)  # the second run starts at frame 145
    assert rows.codes[0] == 2 and rows.code_frames[0] == want and want == 245
    assert ((rows.arrival - rows.t_end) <= 1_000_000).all()


@needs_cxx
def test_frames_give_the_same_beats_as_hops(host, portal_host, fix):
    x = music.synth_clip(int(fix["seed"]))  # 12 s, 128 bpm 4/4; default config, no zero prefix (unlike _track)
    x = x[: len(x) // H * H]
    q = np.clip(np.round(x * 32768), -32768, 32767).astype(np.float32) / 32768
    ref = music.run_host(host, "track", q, cols=3)
    assert len(ref) > 10
    for seed in (1, 2, 3):
        got = music.run_host(portal_host, "track", x, cols=3, seed=seed, max=1024)
        assert np.array_equal(got, ref)


def _consume(exe, audio, script, **kw):
    """script: ("live", gen) | ("hop", gen, lost) | ("seek", hop_index). Rows per hop: processed, new_session,
    emitted, discontinuities, full_resets, frame, downbeat, period_s, meter, snapshot.processed (see portal_host.cpp)."""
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
def test_consume_matches_track(host, portal_host, fix):
    x = music.synth_clip(int(fix["seed"]))
    x = x[: len(x) // H * H]
    ref = music.run_host(portal_host, "track", x, cols=3, seed=1, max=1024)
    q = _quantised(fix)
    nh = len(q) // H
    out = _consume(portal_host, q, [("live", 1)] + [("hop", 1, 0)] * nh)
    assert out[:, 0].all()
    assert out[0, 1] == 1 and not out[1:, 1].any()
    got = out[out[:, 2] == 1][:, 5:8]
    assert len(ref) > 10 and np.array_equal(got, ref)


@needs_cxx
def test_consume_new_generation_fences_old_hops(portal_host, fix):
    q = _quantised(fix)
    nh = len(q) // H
    n1 = 800  # the first 8 s as generation 1
    script = [("live", 1)] + [("hop", 1, 0)] * n1 + [("live", 2)] + [("hop", 1, 0)] * 5
    script += [("seek", 0)] + [("hop", 2, 0)] * nh
    out = _consume(portal_host, q, script)
    hops = out  # one row per ("hop") record
    assert len(hops) == n1 + 5 + nh
    stale = hops[n1:n1 + 5]
    assert not stale[:, 0].any() and not stale[:, 1].any() and not stale[:, 2].any()
    g2 = hops[n1 + 5:]
    assert g2[0, 1] == 1 and g2[0, 0] == 1 and not g2[1:, 1].any()
    # a freshly constructed tracker on the same audio
    fresh = _consume(portal_host, q, [("live", 7)] + [("hop", 7, 0)] * nh)
    want = fresh[fresh[:, 2] == 1][:, 5:8]
    got = g2[g2[:, 2] == 1][:, 5:8]
    assert len(want) > 10 and np.array_equal(got, want)


@needs_cxx
def test_consume_loss_gives_short_discontinuity(portal_host, fix):
    q = _quantised(fix)
    script = [("live", 1)] + [("hop", 1, 0)] * 300 + [("hop", 1, 2 * H)] + [("hop", 1, 0)] * 10
    out = _consume(portal_host, q, script)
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
def test_stats_json_roundtrip(portal_host):
    n, text = _json(portal_host)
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
def test_stats_json_too_small_buffer(portal_host):
    n, text = _json(portal_host, cap=64)
    assert n == 0 and text == ""


@needs_cxx
def test_meter_accessor(portal_host, fix):
    q = _quantised(fix)
    out = _consume(portal_host, q, [("live", 1)] + [("hop", 1, 0)] * (len(q) // H))
    assert out[-1, 8] == 4  # snapshot().meter after the 4/4 synth clip


@needs_cxx
def test_consume_processed_is_last_end_pos_and_resets(portal_host, fix):
    q = _quantised(fix)
    script = [("live", 1)] + [("hop", 1, 0)] * 10 + [("live", 2), ("hop", 1, 0)] + [("seek", 0)] + [("hop", 2, 0)] * 3
    out = _consume(portal_host, q, script)
    assert list(out[:10, 9]) == [H * (k + 1) for k in range(10)]
    assert out[10, 0] == 0 and out[10, 9] == 10 * H  # stale hop: tracker untouched
    assert list(out[11:, 9]) == [H, 2 * H, 3 * H]


@needs_cxx
def test_consume_counters_cumulative_across_sessions(portal_host, fix):
    q = _quantised(fix)
    script = ([("live", 1)] + [("hop", 1, 0)] * 100 + [("hop", 1, 2 * H)] + [("hop", 1, 0)] * 5
              + [("live", 2), ("seek", 0)] + [("hop", 2, 0)] * 20)
    out = _consume(portal_host, q, script)
    assert out[100, 3] == 1 and out[105, 3] == 1
    assert out[106, 1] == 1 and (out[106:, 3] == 1).all() and (out[:, 4] == 0).all()


def test_gen_page_roundtrip(tmp_path):
    html = ROOT / "Arduino" / "music_portal" / "portal.html"
    out = tmp_path / "portal_page.h"
    gen = [sys.executable, str(ROOT / "Arduino" / "music_portal" / "gen_page.py"), str(html)]
    subprocess.run(gen + [str(out)], check=True)
    data = bytes(int(b, 16) for b in re.findall(r"0x([0-9a-f]{2})", out.read_text()))
    assert gzip.decompress(data) == html.read_bytes()
    assert f"kPortalPageGzLen = {len(data)};" in out.read_text()
    # deterministic: a second run is byte-identical
    again = tmp_path / "again.h"
    subprocess.run(gen + [str(again)], check=True)
    assert again.read_bytes() == out.read_bytes()


@needs_cxx
def test_two_stages_match_sequential(portal_host, fix):
    """The board runs the front stage on core 0 and the back stage on core 1 with frames in flight between
    them. Without a takeover in flight, any lag gives the sequential rows exactly: gaps (short, long and a
    storm) are carried to the back half in the next frame."""
    x = _quantised(fix)
    n = len(x) // H
    script = [("live", 1)] + [("hop", 1, 0)] * 200 + [("hop", 1, H * 3)] + [("hop", 1, 0)] * 100
    script += [("hop", 1, 50000)] + [("hop", 1, 0)] * 100
    script += ([("hop", 1, H)] + [("hop", 1, 0)] * 5) * 11  # 11 short gaps within 10 s: a storm
    script += [("hop", 1, 0)] * (n - 200 - 1 - 100 - 1 - 100 - 66 - 400)
    want = _consume(portal_host, x, script)
    assert want[:, 2].sum() >= 10 and want[-1, 4] >= 2 and want[-1, 3] >= 13  # beats, 2 full resets, gaps
    for lag in (0, 1, 4):
        assert np.array_equal(_consume(portal_host, x, script, lag=lag), want), lag


@needs_cxx
def test_two_stages_takeover_drops_frames_in_flight(portal_host, fix):
    """A takeover while frames are in flight: the back stage drops the old phone's frames (none is processed
    after the switch), and the new session is the sequential one's, row for row."""
    x = _quantised(fix)
    script = [("live", 1)] + [("hop", 1, 0)] * 300 + [("live", 2), ("seek", 0)] + [("hop", 2, 0)] * 400
    want = _consume(portal_host, x, script)
    got = _consume(portal_host, x, script, lag=4)
    assert len(got) == len(want) == 700
    assert want[:300, 0].all() and got[:296, 0].all() and not got[296:300, 0].any()  # 4 in flight: dropped
    assert got[300, 1] == 1 and np.array_equal(got[300:], want[300:])


@needs_cxx
def test_two_stages_takeover_drops_new_session_frame(portal_host, fix):
    """Two takeovers within the frames in flight: the second phone's only frame (its new-session frame) is
    dropped at the back stage, and the third phone's first frame rebuilds the back half: its session is the
    sequential one's, row for row."""
    x = _quantised(fix)
    script = [("live", 1)] + [("hop", 1, 0)] * 300 + [("live", 2), ("seek", 0), ("hop", 2, 0)]
    script += [("live", 3), ("seek", 0)] + [("hop", 3, 0)] * 400
    want = _consume(portal_host, x, script)
    got = _consume(portal_host, x, script, lag=4)
    assert len(got) == len(want) == 701
    assert want[300, 0] and want[300, 1] == 1 and not got[300, 0]  # phone 2's frame: never processed
    assert got[301, 1] == 1 and np.array_equal(got[301:], want[301:])


def _ramp(exe, rows):
    return [int(v) for v in music.run_host(exe, "ramp", np.array(rows, np.float32))]


@needs_cxx
def test_boot_brightness_holds_low_until_the_server_then_ramps(portal_host):
    # (now_us, start_us, lo, hi, ramp_us); start -1: the server is not up yet
    R = 3_000_000
    rows = [(0, -1, 8, 64, R), (9e6, -1, 8, 64, R),            # dim while WiFi and the server come up
            (5e6, 5e6, 8, 64, R), (6.5e6, 5e6, 8, 64, R),       # ramp start, halfway
            (8e6, 5e6, 8, 64, R), (60e6, 5e6, 8, 64, R),        # end of the ramp, long after
            (4e6, 5e6, 8, 64, R),                               # before the start (clock read early)
            (0, -1, 8, 4, R), (7e6, 5e6, 8, 4, R)]              # a target below the boot level: never above it
    assert _ramp(portal_host, rows) == [8, 8, 8, 36, 64, 64, 8, 4, 4]


def _bootlog(exe, ops, tmp_path):
    """ops: lines "start <reason>", "stage <n>", "up <seconds>", "scribble <slot>"; returns the formatted log."""
    fi, fo = tmp_path / "ops.txt", tmp_path / "log.txt"
    fi.write_text("".join(o + "\n" for o in ops))
    subprocess.run([str(exe), "bootlog", str(fi), str(fo)], check=True)
    return fo.read_text().splitlines()


@needs_cxx
def test_boot_log_records_reason_stage_and_uptime(portal_host, tmp_path):
    # reasons are esp_reset_reason_t values: 1 power on, 9 brownout, 4 panic
    got = _bootlog(portal_host, ["start 1", "stage 1", "stage 2", "up 3",
                                 "start 9", "stage 4", "up 37",
                                 "start 4", "stage 5", "up 125",
                                 "start 1"], tmp_path)
    assert got == ["boot 1: reset power on, reached WiFi connected, ran 3 s",
                   "boot 2: reset BROWNOUT, reached full brightness, ran 37 s",
                   "boot 3: reset PANIC (crash), reached streaming, ran 125 s",
                   "boot 4: reset power on, reached booted, ran 0 s (this boot)"]


@needs_cxx
def test_boot_log_keeps_the_last_16_and_skips_damaged_records(portal_host, tmp_path):
    ops = []
    for k in range(20):
        ops += ["start 1", f"up {k}"]
    got = _bootlog(portal_host, ops, tmp_path)
    assert len(got) == 16 and got[0].startswith("boot 5:") and got[-1].startswith("boot 20:")
    # a record whose sequence number does not match its slot (damaged blob) is skipped, not printed as garbage
    got = _bootlog(portal_host, ops + ["scribble 7"], tmp_path)
    assert len(got) == 15 and not any(l.startswith("boot 7:") for l in got)
