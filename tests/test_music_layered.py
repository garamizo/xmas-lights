"""Host tests for Arduino/music_layered: the song-change detector (`song.h`) and the beat accept rule and music
frame (`layered_music.h`) through `tests/layered_host.cpp`."""
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from xmas_lights.firmware_host import _coordinates, build_layered_host, build_layered_live, fastled_dir
from xmas_lights.music import _split_us, run_host

FRAME_US = 20_000
NONE, GAP, TEMPO, CAP = 0, 1, 2, 3
F_GATE, F_CALM, F_STOPPED, F_LIVE = 1, 2, 4, 8


@pytest.fixture(scope="module")
def exe():
    if not shutil.which("c++"):
        pytest.skip("needs a host C++ compiler")
    if not fastled_dir().exists():
        pytest.skip("needs the FastLED source (pio pkg install -d Arduino/patterns_layered)")
    return build_layered_host()


def _us(s):
    return int(round(s * 1e6))


@dataclass
class Result:
    t: np.ndarray       # frame times, s
    reason: np.ndarray  # 0 none, 1 gap, 2 tempo, 3 cap
    music: np.ndarray
    song: np.ndarray    # song tempo, s (0 none)
    stable: np.ndarray  # stable tempo, s (0 not stable)

    @property
    def changes(self):
        i = np.nonzero(self.reason)[0]
        return [(float(self.t[k]), int(self.reason[k])) for k in i]


class Seq:
    """Sequence builder for the driver's `song` mode: segments of status/liveness, beats, frames every 20 ms."""

    def __init__(self):
        self.t = 0            # us
        self.segs = []        # (t0, t1, flags)
        self.beats = []       # (t_us, period_s, accepted)

    def _seg(self, seconds, flags):
        t0 = self.t
        self.t += _us(seconds)
        self.segs.append((t0, self.t, flags))
        return t0 / 1e6

    def song(self, bpm, seconds, *, first_period=None, jitter=0.0, seed=0, reset_at=(), miss_at=(),
             reject_every=0, accepted=True, flags=F_GATE | F_LIVE):
        """Beats every 60/bpm s (period_s = the spacing; `first_period` overrides the first one's period_s).
        `jitter`: uniform +-fraction on each spacing; `reset_at` beat k reports period_s 0.5 (a tracker full
        reset); `miss_at` beat k is dropped (the next reports the doubled spacing); `reject_every` n: every
        n-th beat is not accepted. Returns the segment's start (s)."""
        t0 = self.t
        start = self._seg(seconds, flags)
        rng = np.random.default_rng(seed)
        p = 60.0 / bpm
        t, beats = t0, []
        while True:
            t += _us(p * (1 + rng.uniform(-jitter, jitter))) if jitter else _us(p)
            if t >= self.t:
                break
            beats.append(t)
        prev = t0  # the first beat is one spacing after the segment start: its period_s is that spacing
        for k, bt in enumerate(beats):
            if k in miss_at:
                continue
            period = (bt - prev) / 1e6
            if k == 0 and first_period is not None:
                period = first_period
            if k in reset_at:
                period = 0.5
            acc = accepted and not (reject_every and (k + 1) % reject_every == 0)
            self.beats.append((bt, period, acc))
            prev = bt
        return start

    def gap(self, seconds):
        return self._seg(seconds, F_LIVE)                       # gate closed, live, no beats

    def stopped(self, seconds):
        return self._seg(seconds, F_GATE | F_STOPPED | F_LIVE)  # gate open but stopped, live, no beats

    def hole(self, seconds):
        return self._seg(seconds, F_GATE | F_LIVE)              # gate open, live, no beats

    def loss(self, seconds):
        return self._seg(seconds, F_CALM)                       # safe status (gate closed, calm), not live

    def quiet(self, seconds, calm_beats=False):
        if calm_beats:                                          # gate open, calm, unaccepted beats
            return self.song(120, seconds, accepted=False, flags=F_GATE | F_CALM | F_LIVE)
        return self._seg(seconds, F_CALM | F_LIVE)              # gate closed, calm, live

    def records(self):
        recs, bi, beats = [], 0, sorted(self.beats)
        seg = 0
        for f in range(1, self.t // FRAME_US + 1):
            now = f * FRAME_US
            while bi < len(beats) and beats[bi][0] <= now:
                bt, period, acc = beats[bi]
                recs.append([1, *_split_us(bt), period, float(acc), 0])
                bi += 1
            while self.segs[seg][1] < now:
                seg += 1
            recs.append([2, *_split_us(now), float(self.segs[seg][2]), 0, 0])
        return np.asarray(recs, dtype=np.float64)

    def run(self, exe):
        recs = self.records()
        out = run_host(exe, "song", recs, cols=4)
        t = recs[recs[:, 0] == 2]
        t = (t[:, 1] * 2 ** 24 + t[:, 2]) / 1e6
        return Result(t, out[:, 0].astype(int), out[:, 1] > 0, out[:, 2], out[:, 3])


def near(t, want, frames=1):
    return abs(t - want) <= frames * FRAME_US / 1e6 + 1e-9


def test_gap_2s_changes(exe):
    s = Seq()
    s.song(120, 40)
    g = s.gap(2.0)
    s.song(120, 40)
    r = s.run(exe)
    assert len(r.changes) == 1
    t, why = r.changes[0]
    assert why == GAP and near(t, g + 2.0)
    assert r.music[r.t > 1].all()


def test_gap_stopped_changes(exe):
    # the gap rule's other half: gate open but the stop flag set for 2 s is a gap too
    s = Seq()
    s.song(120, 40)
    g = s.stopped(2.5)
    s.song(120, 40)
    r = s.run(exe)
    assert len(r.changes) == 1
    t, why = r.changes[0]
    assert why == GAP and near(t, g + 2.0)


def test_gap_1_5s_no_change(exe):
    s = Seq()
    s.song(120, 40)
    s.gap(1.5)
    s.song(120, 40)
    assert s.run(exe).changes == []


def test_gap_inside_min_window_dropped(exe):
    s = Seq()
    s.song(120, 10)
    s.gap(2.5)
    s.song(120, 40)
    assert s.run(exe).changes == []


def test_tempo_change(exe):
    s = Seq()
    s.song(120, 40)
    t0 = s.song(100, 40)
    r = s.run(exe)
    assert len(r.changes) == 1
    t, why = r.changes[0]
    assert why == TEMPO
    # a stable new tempo takes 6 beats (3.6 s), then 4 s and 4 agreeing beats
    assert t0 + 4.0 + 4 * 0.6 <= t <= t0 + 10.0
    after = r.song[r.t > t0 + 20]
    assert np.allclose(after, 0.6, rtol=1e-3)


def test_second_song_own_tempo(exe):
    s = Seq()
    s.song(120, 40)
    g = s.gap(2.5)
    s.song(100, 60)
    r = s.run(exe)
    assert [why for _, why in r.changes] == [GAP]
    assert near(r.changes[0][0], g + 2.0)
    assert np.allclose(r.song[r.t > g + 20], 0.6, rtol=1e-3)


def test_metrical_flip(exe):
    s = Seq()
    s.song(120, 30)
    s.song(60, 30)
    s.song(120, 30)
    assert s.run(exe).changes == []


def test_slow_song(exe):
    s = Seq()
    s.song(55, 60)
    r = s.run(exe)
    assert r.changes == []
    assert np.isclose(r.song[-1], 60 / 55, rtol=1e-3)


def test_jitter_and_outliers(exe):
    s = Seq()
    s.song(100, 60, jitter=0.05, seed=3, reset_at=(30,), miss_at=(60,))
    r = s.run(exe)
    assert r.changes == []
    assert r.song[-1] > 0


def test_candidate_cancelled_by_rejected_beat(exe):
    s = Seq()
    s.song(120, 30)
    s.song(100, 40, reject_every=5)   # a rejected beat every 3 s: the 4 s never completes
    assert s.run(exe).changes == []


def test_candidate_cancelled_by_no_beats(exe):
    s = Seq()
    s.song(120, 30)
    for _ in range(8):
        s.song(100, 3.0)              # 4 beats, then 1.5 s without beats (> 2 x 0.6 s): cancelled each time
        s.hole(1.5)
    assert s.run(exe).changes == []


def test_candidate_without_interruptions_fires(exe):
    # control for the two cancellation tests: the same 100 bpm music with every beat accepted changes
    s = Seq()
    s.song(120, 30)
    s.song(100, 40)
    assert [why for _, why in s.run(exe).changes] == [TEMPO]


def test_cap(exe):
    s = Seq()
    s.song(120, 300)
    r = s.run(exe)
    assert len(r.changes) == 1
    t, why = r.changes[0]
    assert why == CAP and near(t, 0.5 + 240.0)   # the anchor is the first accepted beat (0.5 s)


def test_quiet_room(exe):
    s = Seq()
    s.quiet(120)
    s.quiet(120, calm_beats=True)
    r = s.run(exe)
    assert not r.music.any() and r.changes == []


def test_music_ends(exe):
    s = Seq()
    s.song(120, 30)
    q = s.quiet(12, calm_beats=True)   # gate open: no gap; beats not accepted
    r = s.run(exe)
    last = max(t for t, _, acc in s.beats if acc) / 1e6
    assert r.changes == []
    assert r.music[(r.t > 1) & (r.t < last + 8.0 - 0.03)].all()
    assert not r.music[r.t >= last + 8.0 + 0.03].any()
    assert (r.song[r.t >= last + 8.0 + 0.03] == 0).all() and q + 12 > last + 8.5


def test_loss_mid_song(exe):
    s = Seq()
    s.song(120, 20)
    lo = s.loss(3)
    s.song(120, 20, first_period=3.5)
    r = s.run(exe)
    assert r.changes == []
    assert r.music[r.t > 1].all()
    assert np.allclose(r.song[r.t > 5], 0.5)
    assert (r.stable[(r.t > lo) & (r.t <= lo + 3)] == 0).all()   # history cleared during the loss
    after = r.stable[r.t > lo + 3]
    assert after.any() and np.allclose(after[after > 0], 0.5)    # 3.5 s never becomes a tempo


def test_loss_10s_ends_music(exe):
    s = Seq()
    s.song(120, 20)
    lo = s.loss(10)
    b = s.song(120, 30)
    r = s.run(exe)
    assert r.changes == []
    assert r.music[(r.t > 1) & (r.t < lo + 8.0)].all()
    assert not r.music[(r.t > lo + 8.0 + 0.03) & (r.t <= b + 0.5 - 0.02)].any()
    assert r.music[r.t >= b + 0.5].all()   # starts again at the first accepted beat, not a change


def _change_then_song(s, live_after_change):
    """song, then a gap change at t; then song until `live_after_change` s of live audio after t. Returns t."""
    s.song(120, 30)
    g = s.gap(2.5)
    s.song(120, live_after_change - 0.5)
    return g + 2.0


def test_loss_freezes_min(exe):
    # change at t; 7 s loss at t+10 (shorter than SONG_END_MS: the music goes on); gap from t+12 live: it
    # completes at t+14 live (inside the 20 s window: dropped), t+21 in wall time
    s = Seq()
    t = _change_then_song(s, 10)
    s.loss(7)
    s.song(120, 2)
    s.gap(2.5)
    s.song(120, 10)
    r = s.run(exe)
    assert [(why, near(tt, t)) for tt, why in r.changes] == [(GAP, True)]
    assert r.music[r.t > 1].all()


def test_loss_15s_restarts_window(exe):
    # the brief's 15 s loss is longer than SONG_END_MS: the music ends and restarts at the next accepted beat
    # (a new 20 s anchor), so the gap 2 s later is dropped as well
    s = Seq()
    t = _change_then_song(s, 10)
    lo = s.loss(15)
    s.song(120, 2)
    s.gap(2.5)
    s.song(120, 10)
    r = s.run(exe)
    assert [(why, near(tt, t)) for tt, why in r.changes] == [(GAP, True)]
    assert not r.music[(r.t > lo + 8.05) & (r.t <= lo + 15)].any()


def test_loss_freezes_cap(exe):
    # a 7 s loss just before the cap (240 s live after the first beat at 0.5 s): the cap fires 7 s later
    s = Seq()
    s.song(120, 230)
    s.loss(7)
    s.song(120, 30)
    r = s.run(exe)
    assert len(r.changes) == 1
    t, why = r.changes[0]
    assert why == CAP and near(t, 0.5 + 240.0 + 7.0, frames=2)


def test_loss_20s_before_cap_ends_music(exe):
    # the brief's 20 s loss ends the music (> SONG_END_MS): no cap at 260 s; the restart is a new anchor
    s = Seq()
    s.song(120, 230)
    s.loss(20)
    b = s.song(120, 250)
    r = s.run(exe)
    assert len(r.changes) == 1
    t, why = r.changes[0]
    assert why == CAP and near(t, b + 0.5 + 240.0, frames=2)


def test_loss_interrupts_gap(exe):
    s = Seq()
    s.song(120, 30)
    s.gap(1.5)
    s.loss(2)
    g2 = s.gap(3)
    s.song(120, 5)
    r = s.run(exe)
    assert len(r.changes) == 1
    t, why = r.changes[0]
    assert why == GAP and near(t, g2 + 0.5, frames=2)


def test_one_change_per_step_and_reset(exe):
    # gap and cap due on the same frame: one change, and the cap does not fire on the next frame either
    s = Seq()
    s.song(120, 238.5)
    s.gap(2.5)
    s.song(120, 10)
    r = s.run(exe)
    assert len(r.changes) == 1


def test_gap_dropped_in_window_latches(exe):
    # a gap from 16 s after the anchor: its 2 s complete inside the window (dropped) and the latch keeps the
    # rest of it (past the window's end) from firing; the next accepted beat clears the latch
    s = Seq()
    s.song(120, 16.5)
    s.gap(5)
    g = s.song(120, 30)
    s.gap(2.5)
    s.song(120, 5)
    r = s.run(exe)
    assert [why for _, why in r.changes] == [GAP]
    assert near(r.changes[0][0], g + 30 + 2.0)


# ---- layered_music.h: accept rule, bursts overlay, music frame, audio_live_step ----

N = len(_coordinates())
POS = _coordinates()


def test_accept_rule(exe):
    rows, want = [], []
    for gate in (0, 1):
        for calm in (0, 1):
            for stopped in (0, 1):
                for strength in (0.0, 0.2, 0.3, 0.9):
                    for mn in (0.0, 0.3):
                        rows.append([gate, calm, stopped, strength, mn])
                        want.append(bool(gate and not calm and not stopped and strength >= np.float32(mn)))
    out = run_host(exe, "accept", np.asarray(rows), cols=1)[:, 0] > 0
    assert out.tolist() == want
    assert out.any() and not out.all()


def bursts(exe, beats, now_s, fill=(0, 0, 0), gain=1.0):
    """C++ add_bursts_crgb on a uniform fill: (leds (N, 3) uint8, centre of the first live burst or -1).
    beats: (t_s, strength, downbeat)."""
    rec = [*fill, gain, *_split_us(_us(now_s)), len(beats)]
    for t, st, db in beats:
        rec += [*_split_us(_us(t)), st, float(db), 0.5]
    out = run_host(exe, "bursts", np.asarray(rec), cols=N * 3 + 1)[0]
    return np.rint(out[:-1]).astype(np.uint8).reshape(N, 3), int(out[-1])


def frames(exe, seconds, beats=(), flags=lambda t: F_GATE, min_strength=0.0, force_m=-1.0, with_bursts=True,
           seed=1):
    """The sketch's per-frame step through the driver's `frame` mode, every 20 ms: peek status, then each
    event (accept_beat -> on_beat; every event updates last_beat_us), mix.update, music_frame (with_bursts) or
    plain compose. flags(t_s): 1 gate, 2 calm, 4 stopped. beats: (t_s, strength, downbeat).
    Returns uint8 (frames, N, 3), one per 20 ms frame (t = 0.02 .. seconds)."""
    recs, bi, bl = [], 0, sorted(beats)
    n = int(round(seconds * 1e6)) // FRAME_US
    for f in range(1, n + 1):
        now = f * FRAME_US
        while bi < len(bl) and _us(bl[bi][0]) <= now:
            t, st, db = bl[bi]
            recs.append([1, *_split_us(_us(t)), st, 0.5, float(db), 0])
            bi += 1
        recs.append([2, *_split_us(now), flags(now / 1e6), min_strength, force_m, 0])
    out = run_host(exe, "frame", np.asarray(recs), cols=N * 3, bursts=int(with_bursts), seed=seed)
    return np.rint(out).astype(np.uint8).reshape(-1, N, 3)


def test_frame_m1_is_compose(exe):
    beats = [(0.5 * k, 1.0, k % 4 == 0) for k in range(1, 12)]
    a = frames(exe, 6, beats, force_m=1.0)
    b = frames(exe, 6, beats, force_m=1.0, with_bursts=False)
    assert a.shape[0] == 300 and np.array_equal(a, b)
    assert a.any()


def test_frame_bursts_brighten(exe):
    beats = [(1.0, 1.0, True)]
    a = frames(exe, 1.2, beats, force_m=0.0).astype(int)
    b = frames(exe, 1.2, beats, force_m=0.0, with_bursts=False).astype(int)
    _, centre = bursts(exe, beats, 1.1)
    assert centre >= 0
    d = a[-5] - b[-5]            # t = 1.12 s
    assert (d >= 0).all()
    near = np.linalg.norm(POS - POS[centre], axis=1) <= 8
    assert near.sum() > 1 and (d[near].sum(axis=1) > 0).all()
    assert np.array_equal(a[0], b[0])   # before the beat nothing is added


def live_frames(seconds, beats=(), flags=F_GATE, speed=100):
    """The live portal's program (Arduino/music_layered/host/live_frames.cpp), driven as `frames` does the
    driver: every 20 ms the beats due, then a frame. Returns (uint8 (frames, N, 3), info lines)."""
    exe = build_layered_live()
    cmds, bi, bl = [], 0, sorted(beats)
    for f in range(1, int(round(seconds * 1e6)) // FRAME_US + 1):
        now = f * FRAME_US
        while bi < len(bl) and _us(bl[bi][0]) <= now:
            t, st, db = bl[bi]
            cmds.append(f"b {_us(t)} {int(db)} 0.5 {st}")
            bi += 1
        cmds.append(f"f {now} {flags} -20 {speed}")
    r = subprocess.run([str(exe)], input=("\n".join(cmds) + "\n").encode(), capture_output=True, check=True)
    out, rgb, info, pos = r.stdout, [], [], 0
    while pos < len(out):
        rgb.append(np.frombuffer(out[pos:pos + 3 * N], np.uint8).reshape(N, 3))
        end = out.index(b"\n", pos + 3 * N)
        info.append(out[pos + 3 * N:end].decode())
        pos = end + 1
    return np.array(rgb), info


def test_live_frames_is_the_sketch_loop(exe):
    # no audio-live flag: the song detector never hears music, so the playlist runs as in the driver's frame mode
    beats = [(0.5 * k, 1.0, k % 4 == 0) for k in range(1, 12)]
    a, info = live_frames(6, beats)
    assert np.array_equal(a, frames(exe, 6, beats))
    assert len(info) == 300 and all(len(i.split()) == 4 for i in info)


def test_live_frames_speed_and_hold(exe):
    a, _ = live_frames(3)
    b, _ = live_frames(3, speed=50)
    assert np.array_equal(a[0], b[0])        # the first frame: no animation time yet either way
    assert not np.array_equal(a[-1], b[-1])  # slowed
    beats = [(0.5 * k, 1.0, k % 4 == 0) for k in range(1, 30)]
    _, info = live_frames(14, beats, flags=F_GATE | F_LIVE, speed=50)
    assert info[-1].split()[2:] == ["1", "1"]  # sure beats while live: music, the pattern held for the song


def test_bursts_saturate(exe):
    leds, centre = bursts(exe, [(1.0, 1.0, True)], 1.05, fill=(255, 255, 255))
    assert centre >= 0 and (leds == 255).all()
    fill = np.array([200, 100, 50])
    leds, _ = bursts(exe, [(1.0, 1.0, True), (1.0, 1.0, False)], 1.05, fill=tuple(fill))
    assert (leds.astype(int) >= fill).all() and (leds == 255).any() and (leds.astype(int) > fill).any()
    leds, _ = bursts(exe, [(1.0, 1.0, True)], 1.05, fill=tuple(fill), gain=0.0)
    assert (leds == fill).all()


QUIET = {
    "gate_closed": lambda t: 0,
    "calm": lambda t: F_GATE | F_CALM,
    "stopped": lambda t: F_GATE | F_STOPPED,
    "closed_and_stopped": lambda t: F_STOPPED,
}


@pytest.mark.parametrize("name", list(QUIET))
def test_quiet_sequences_identical(exe, name):
    # the flicker regression: beats arrive but the accept rule rejects them all: the frame is plain compose
    beats = [(0.5 * k, 1.0, k % 4 == 0) for k in range(1, 20)]
    a = frames(exe, 10, beats, flags=QUIET[name])
    b = frames(exe, 10, beats, flags=QUIET[name], with_bursts=False)
    assert a.shape[0] == 500 and np.array_equal(a, b)


def test_active_to_calm_fades_without_new_bursts(exe):
    flip = 5.0
    flags = lambda t: F_GATE if t <= flip else F_GATE | F_CALM
    beats = [(0.5 * k, 1.0, k % 4 == 0) for k in range(1, 20)]
    before = [b for b in beats if b[0] <= flip]
    a = frames(exe, 10, beats, flags)
    b = frames(exe, 10, before, flags)
    assert np.array_equal(a, b)                       # beats after the flip draw nothing
    plain = frames(exe, 10, before, flags, with_bursts=False).astype(int)
    d = (a.astype(int) - plain).sum(axis=(1, 2))      # what the bursts add, per frame
    i = lambda t: int(round(t / 0.02)) - 1
    assert d[i(5.0)] > 0 and (d[i(6.0):] == 0).all()
    # bursts already on screen fade with 1 - m: less than with the gate still driving m = 0
    held = frames(exe, 10, before, lambda t: F_GATE).astype(int)
    d0 = (held - plain).sum(axis=(1, 2))
    assert 0 < d[i(5.5)] < d0[i(5.5)]


def test_min_strength_drops_weak(exe):
    plain = frames(exe, 2, [], force_m=0.0, min_strength=0.3)
    weak = frames(exe, 2, [(1.0, 0.2, False)], force_m=0.0, min_strength=0.3)
    strong = frames(exe, 2, [(1.0, 0.5, False)], force_m=0.0, min_strength=0.3)
    assert np.array_equal(weak, plain)
    assert not np.array_equal(strong, plain)
    zero = frames(exe, 2, [(1.0, 0.2, False)], force_m=0.0, min_strength=0.0)
    assert not np.array_equal(zero, plain)


def live_run(exe, steps):
    """steps: (live_gen, snap_gen, processed, t_s) -> live flags."""
    rec = [[g, s, p, *_split_us(_us(t))] for g, s, p, t in steps]
    return (run_host(exe, "live", np.asarray(rec, dtype=np.float64), cols=1)[:, 0] > 0).tolist()


def test_audio_live_steady(exe):
    steps = [(3, 3, 100 + k, 0.02 * k) for k in range(30)]
    assert live_run(exe, steps) == [False] + [True] * 29     # the first call is not live


def test_takeover_before_audio(exe):
    # a new session: live_gen moves on while the snapshot (updated after a processed hop) still carries the old gen
    steps = [(3, 3, 100 + k, 0.02 * k) for k in range(10)]
    steps += [(4, 3, 109, 0.20), (4, 3, 109, 0.22)]            # takeover: snapshot lags
    steps += [(4, 4, 5, 0.24), (4, 4, 6, 0.26)]                # the first hop of the new session
    assert live_run(exe, steps) == [False] + [True] * 9 + [False, False, True, True]


def test_stalled_counter(exe):
    steps = [(3, 3, 100 + k, 0.02 * k) for k in range(5)]      # advances until 0.08
    steps += [(3, 3, 104, 0.08 + 0.02 * k) for k in range(1, 20)]
    got = live_run(exe, steps)
    want_t = [0.02 * k for k in range(5)] + [0.08 + 0.02 * k for k in range(1, 20)]
    for g, t in zip(got[1:], want_t[1:]):
        assert g == (t - 0.08 < 0.3 - 1e-9 or t <= 0.08)
    assert got[4] and not got[-1]


# ---- the sketch's song glue (layered_music.h song_frame): detector + Show hold/next + the per-pattern cap ----

MAX_S = 240.0   # SONG_MAX_MS


@dataclass
class Glue:
    t: np.ndarray        # frame times, s
    reason: np.ndarray
    music: np.ndarray
    held: np.ndarray
    cur: np.ndarray      # current pattern index
    inc: np.ndarray      # incoming pattern index (-1: no crossfade)
    after: np.ndarray    # the outgoing pattern's on-screen time, s
    old: np.ndarray      # song tempo before the change, s
    new: np.ndarray      # new tempo (tempo changes only), s
    lines: list          # (t_s, song line)

    @property
    def changes(self):
        i = np.nonzero(self.reason)[0]
        return [(float(self.t[k]), int(self.reason[k])) for k in i]

    def on_screen_max(self):
        """The longest time a pattern ran before the playlist moved on: from its crossfade in (or the first
        frame) to the frame its successor's crossfade began (or the last frame)."""
        start, longest = self.t[0], 0.0
        for k in range(1, len(self.t)):
            if self.inc[k] >= 0 and self.inc[k - 1] < 0:   # a crossfade begins: the current run ends here
                longest = max(longest, self.t[k] - start)
                start = self.t[k]
        return max(longest, self.t[-1] - start)


def glue(exe, seq, seed=1):
    recs = seq.records()
    with tempfile.TemporaryDirectory() as d:
        fi, fo = Path(d) / "in.f32", Path(d) / "out.f32"
        fi.write_bytes(np.ascontiguousarray(recs, "<f4").tobytes())
        p = subprocess.run([str(exe), "glue", str(fi), str(fo), f"seed={seed}"], check=True, capture_output=True,
                           text=True)
        out = np.frombuffer(fo.read_bytes(), "<f4").reshape(-1, 8)
    t = recs[recs[:, 0] == 2]
    t = (t[:, 1] * 2 ** 24 + t[:, 2]) / 1e6
    lines = [(float(ln.split(" ", 1)[0]), ln.split(" ", 1)[1]) for ln in p.stdout.splitlines() if ln]
    return Glue(t, out[:, 0].astype(int), out[:, 1] > 0, out[:, 2] > 0, out[:, 3].astype(int),
                out[:, 4].astype(int), out[:, 5], out[:, 6], out[:, 7], lines)


def _cycle(s, confident, unsure, total):
    while s.t < _us(total):
        s.song(120, confident)
        s.quiet(unsure, calm_beats=True)


def test_glue_confident_unsure_cycle_capped(exe):
    # the reviewer's repro: 10 s confident, 10 s unsure (gate open, calm, beats not accepted). Music ends 8 s into
    # each unsure phase and restarts with the next confident one, so neither the detector's cap (re-anchored at
    # each start) nor the 30 s rotation (each release gives a fresh 30 s) ever fires: the per-pattern cap does
    s = Seq()
    _cycle(s, 10, 10, 600)
    g = glue(exe, s)
    assert [why for _, why in g.changes] == [CAP, CAP]
    first = g.t[0]                                   # the first frame starts the first pattern
    assert near(g.changes[0][0], first + MAX_S)
    assert near(g.changes[1][0], g.changes[0][0] + MAX_S)
    assert g.on_screen_max() <= MAX_S + 0.02 + 1e-6
    assert len(set(g.cur.tolist())) == 3


def test_glue_fade_out_then_pause(exe):
    # songs ending in a 9 s fade-out the tracker is unsure about, then a 3 s pause: the music has ended (8 s
    # without an accepted beat) before the pause, so the pause is no gap change and each song restarts the
    # music; the pattern still moves on by the cap
    s = Seq()
    while s.t < _us(600):
        s.song(120, 50)
        s.quiet(9, calm_beats=True)
        s.gap(3)
    g = glue(exe, s)
    assert g.changes and all(why == CAP for _, why in g.changes)
    assert g.on_screen_max() <= MAX_S + 0.02 + 1e-6
    assert len(g.changes) == 2


def test_glue_plain_cap(exe):
    # one long song: the pattern on screen since the first frame changes at 240 s of on-screen time (before the
    # detector's own cap, 240 s after the first accepted beat at 0.5 s), once
    s = Seq()
    s.song(120, 300)
    g = glue(exe, s)
    assert len(g.changes) == 1
    t, why = g.changes[0]
    assert why == CAP and near(t, g.t[0] + MAX_S)
    k = int(np.nonzero(g.reason)[0][0])
    assert np.isclose(g.after[k], MAX_S, atol=0.021)
    assert g.inc[k] >= 0 and g.inc[k] != g.cur[k]    # the crossfade starts on that frame
    assert g.held[g.t > 1].all()


def test_glue_gap_change(exe):
    # a normal gap change through the glue: the playlist crossfades at the change, the line has the pattern's
    # on-screen time, the old tempo and "-" for the new one
    s = Seq()
    s.song(120, 40)
    gp = s.gap(2.5)
    s.song(120, 40)
    g = glue(exe, s)
    assert len(g.changes) == 1
    t, why = g.changes[0]
    assert why == GAP and near(t, gp + 2.0)
    k = int(np.nonzero(g.reason)[0][0])
    assert g.inc[k] >= 0 and g.inc[k] != g.cur[k]
    assert np.isclose(g.after[k], t - g.t[0], atol=0.021)
    assert g.new[k] == 0 and np.isclose(g.old[k], 0.5, rtol=1e-3)
    (lt, line), = g.lines
    assert near(lt, t)
    assert line.startswith("song: change gap after ") and line.endswith("tempo 120.0 -> - bpm")
    assert abs(float(line.split()[4]) - (t - g.t[0])) <= 0.06


def test_glue_tempo_line(exe):
    s = Seq()
    s.song(120, 40)
    s.song(100, 40)
    g = glue(exe, s)
    assert [why for _, why in g.changes] == [TEMPO]
    (_, line), = g.lines
    assert line.startswith("song: change tempo after ") and line.endswith("tempo 120.0 -> 100.0 bpm")


def test_glue_cap_line(exe):
    s = Seq()
    s.song(120, 250)
    g = glue(exe, s)
    (lt, line), = g.lines
    assert near(lt, g.t[0] + MAX_S)
    assert line == "song: change cap after 240.0 s, tempo 120.0 -> - bpm"


def test_glue_no_music_rotates(exe):
    # no accepted beats: never held, the 30 s rotation runs, no song lines
    s = Seq()
    s.quiet(100, calm_beats=True)
    g = glue(exe, s)
    assert g.changes == [] and g.lines == [] and not g.held.any()
    assert len(set(g.cur.tolist())) == 4             # 0, 30, 60, 90 s


def test_firmware_build_leaves_out_host_programs():
    """music_layered's src_dir is the sketch folder, so host/ (PC programs such as live_frames.cpp) must be
    filtered out of the firmware build: compiled in, its second copy of the patterns' static state took 15 KB
    of RAM and the board's web server could not start its task."""
    ini = (Path(__file__).resolve().parents[1] / "Arduino" / "music_layered" / "platformio.ini").read_text()
    line = next(l for l in ini.splitlines() if l.startswith("build_src_filter"))
    assert "-<host/>" in line, line


def test_sketch_defaults_for_telemetry_and_dark_boot():
    """The dark-boot and telemetry defaults (spec 2026-12-06-tree-telemetry-design.md): normal WiFi power since
    the 220 uF capacitor, no dim boot brightness (the LED gate keeps the tree dark until Alexa's state is
    known), and the relay on the home PC."""
    ino = (Path(__file__).resolve().parents[1] / "Arduino" / "music_layered" / "music_layered.ino").read_text()
    assert "#define WIFI_TX_POWER WIFI_POWER_19_5dBm" in ino
    assert "BOOT_BRIGHTNESS" not in ino
    assert '#define LOG_HOST "192.168.1.131"' in ino and "#define LOG_PORT 5140" in ino


def test_sketch_caps_sends_per_second():
    src = (Path(__file__).resolve().parents[1] / "Arduino" / "music_layered" / "music_layered.ino").read_text()
    assert "tele::send_plan(" in src           # tele_tick sends what the plan allows
    assert "tele_link_gen" not in src          # no link counter: the cap holds whatever the event timing
    assert "i < 8 &&" not in src               # no burst of 8


def test_layered_takes_audio_from_the_mic():
    d = Path(__file__).resolve().parents[1] / "Arduino/music_layered"
    assert not (d / "net_audio.cpp").exists() and not (d / "portal_server.cpp").exists()
    assert (d / "mic_capture.cpp").read_text().strip() == '#include "../music_3d/mic_capture.cpp"  // music_3d\'s source, compiled unchanged into this firmware'
    ino = (d / "music_layered.ino").read_text()
    assert "mic_audio_begin(" in ino and "net_audio" not in ino and "portal_begin(" not in ino


def test_page_is_sent_in_small_chunks():
    src = (Path(__file__).resolve().parents[1] / "Arduino/music_layered/monitor_server.cpp").read_text()
    assert "httpd_resp_send_chunk" in src and "kPageChunk = 1024" in src
    assert "max_open_sockets = 4" in src


def test_mic_init_runs_on_the_front_task():
    src = (Path(__file__).resolve().parents[1] / "Arduino/music_layered/mic_audio.cpp").read_text()
    assert "mic_driver()" in src and "xSemaphoreTake" in src  # begin waits for the task's first init


def test_boot_log_streaming_waits_for_full_brightness():
    ino = (Path(__file__).resolve().parents[1] / "Arduino/music_layered/music_layered.ino").read_text()
    assert "streaming_due(" in ino and "!streamed && now >= next_log_save_us" not in ino


def test_stats_line_reports_the_mic():
    ino = (Path(__file__).resolve().parents[1] / "Arduino/music_layered/music_layered.ino").read_text()
    assert "init_fail %u restarts %u" in ino and "gen %u pos %u" not in ino


def test_status_line_gets_the_mic():
    """The telemetry status line's mic fields and age are filled, not left zeroed."""
    ino = (Path(__file__).resolve().parents[1] / "Arduino/music_layered/music_layered.ino").read_text()
    assert "MicNow{}" not in ino and "tele::MicNow mn{" in ino and "age_p95_ms, hops, front_ms, back_ms});" in ino
    # front/back: the means over the seconds that saw hops (tele::Window), not over all ten
    assert "tele_window.front_mean()" in ino and "tele_window.back_mean()" in ino and "tele_front_sum" not in ino


def test_serial_starts_before_the_mic_task():
    """mic_capture.cpp's own first-init lines (front task) need Serial up before mic_audio_begin."""
    ino = (Path(__file__).resolve().parents[1] / "Arduino/music_layered/music_layered.ino").read_text()
    setup = ino[ino.index("void setup()"):]
    assert setup.index("Serial.begin(") < setup.index("mic_audio_begin(")
    assert setup.index("mic_audio_reserve()") < setup.index("Serial.begin(")
    assert setup.index("xQueueCreate(1, sizeof(music::ShowStatus))") < setup.index("Serial.begin(")


def test_first_i2s_init_boot_record_is_named_for_the_init():
    """The boot record after mic_audio_begin is the first I2S init's result (FAILED also under MUSIC_FAKE_I2S_FAIL),
    not a heap allocation: its name says so."""
    src = (Path(__file__).resolve().parents[1] / "Arduino/music_layered/mic_audio.cpp").read_text()
    assert 'boot_alloc_record("mic first I2S init (DMA buffers)"' in src and '"mic DMA buffers"' not in src
