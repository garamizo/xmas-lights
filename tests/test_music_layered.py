"""Host tests for Arduino/music_layered: the song-change detector (`song.h`) through `tests/layered_host.cpp`."""
import shutil
from dataclasses import dataclass

import numpy as np
import pytest

from xmas_lights.firmware_host import build_layered_host, fastled_dir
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
