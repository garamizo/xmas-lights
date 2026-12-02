import numpy as np
import pytest

import cv2

from synth import DISTRACTOR, _add_dot, bulb_bgr, make_scene, project, render_video
from xmas_lights import CalibrationError
from xmas_lights.blinkcode import SLOT_MS, WORD_SLOTS, encode
from xmas_lights.track_decode import (
    Clock, Track, assign_ids, decode_track, fit_clock, scan_video, track_levels)

WORD_MS = SLOT_MS * WORD_SLOTS


def make_track(bulb_id, t_ms, period=SLOT_MS, t0=0.0, gain=None, noise=5.0, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    t_ms = np.asarray(t_ms, float)
    on = encode(bulb_id)[np.floor((t_ms - t0) / period).astype(int) % WORD_SLOTS]
    g = 1.0 if gain is None else gain
    inten = (30 + 170 * on) * g + rng.normal(0, noise, len(t_ms))
    n = len(t_ms)
    return Track(np.arange(n), t_ms, np.zeros((n, 2)), on.copy(), inten, np.zeros(n, bool))


def test_track_levels_not_median():
    tr = make_track(5, np.arange(WORD_SLOTS * 3) * SLOT_MS / 3)  # one word, 3 samples per slot
    assert encode(5).sum() == 13
    off, on, contrast = track_levels(tr.intensity)
    assert abs(off - 30) < 10 and abs(on - 200) < 10 and contrast > 4


def clock_tracks(fps, period, t0, rng, seconds=180, jitter=0.0, drop=0.0, noise=5.0, n=200):
    t = np.arange(int(seconds * fps)) * 1000 / fps + rng.uniform(-jitter, jitter, int(seconds * fps))
    t = np.sort(t[rng.random(len(t)) >= drop])
    tracks = []
    for _ in range(n):
        a = rng.integers(0, len(t) - 200)
        b = min(len(t), a + rng.integers(150, 1500))
        tr = make_track(int(rng.integers(0, 400)), t[a:b], period, t0, noise=noise, rng=rng)
        tr.frames = np.arange(a, b)
        tracks.append(tr)
    return tracks


def assert_clock_close(clock, period, t0, seconds=180):
    # slot boundaries of the truth, mapped into the recovered clock, must land on its boundaries
    s = np.arange(int(seconds * 1000 / period))
    pos = (t0 + s * period - clock.t0_ms) / clock.period_ms
    err = np.abs(pos - np.round(pos)) * clock.period_ms
    assert err.max() < 5
    # and the recovered word start is a true word start
    k = np.round((clock.t0_ms - t0) / period)
    assert k % WORD_SLOTS == 0


@pytest.mark.parametrize("sign", [1, -1])
def test_fit_clock_30fps(sign):
    rng = np.random.default_rng(1 + sign)
    period, t0 = SLOT_MS * (1 + 0.01 * sign), rng.uniform(0, WORD_MS)
    clock = fit_clock(clock_tracks(30, period, t0, rng))
    assert_clock_close(clock, period, t0)


def test_fit_clock_perfect_signal_plateau():
    rng = np.random.default_rng(3)
    t0 = rng.uniform(0, WORD_MS)
    clock = fit_clock(clock_tracks(30, SLOT_MS, t0, rng, seconds=60, noise=0.0, n=50))
    assert_frames_classified(clock, np.arange(1800) * 1000 / 30, SLOT_MS, t0)


def test_fit_clock_vfr_60fps():
    rng = np.random.default_rng(4)
    period, t0 = SLOT_MS * 1.007, rng.uniform(0, WORD_MS)
    clock = fit_clock(clock_tracks(60, period, t0, rng, jitter=4.0, drop=0.02))
    assert_clock_close(clock, period, t0)


def test_fit_clock_rejects_no_preamble():
    rng = np.random.default_rng(5)
    t = np.arange(1800) * 1000 / 30
    tracks = []
    for _ in range(50):
        on = rng.random(len(t) // 3).repeat(3) < 0.5  # random 100 ms blinking
        tracks.append(Track(np.arange(len(t)), t, np.zeros((len(t), 2)), on,
                            30 + 170 * on + rng.normal(0, 5, len(t)), np.zeros(len(t), bool)))
    with pytest.raises(CalibrationError, match="clock not found"):
        fit_clock(tracks)


def test_fit_clock_rejects_short_video():
    rng = np.random.default_rng(6)
    with pytest.raises(CalibrationError, match="clock not found"):
        fit_clock(clock_tracks(30, SLOT_MS, 0.0, rng, seconds=8, n=20))


CLOCK = Clock(SLOT_MS, 0.0)
T30 = np.arange(0, 60_000, 1000 / 30) + 7  # frames off the slot grid
T2W = np.arange(145) * 100 / 3  # exactly two words, slot 0 to the end of slot 47


def test_decode_track_exposure_drift():
    gain = np.linspace(1, 0.5, len(T30))
    res = decode_track(make_track(137, T30, gain=gain), CLOCK)
    assert len(res) == 24 and all(i == 137 for _, i in res)


def test_decode_track_skips_partial_words():
    t = T30[(T30 > 13 * SLOT_MS) & (T30 < 13 * SLOT_MS + 1.3 * WORD_MS)]
    res = decode_track(make_track(42, t), CLOCK)
    assert res == [(14, 42)]  # cyclic window starting at slot 14, rotated to the preamble
    assert decode_track(make_track(42, t[t < 13 * SLOT_MS + 20 * SLOT_MS]), CLOCK) == []


def test_decode_track_parity_and_erasure():
    t = T2W
    tr = make_track(42, t)
    flip = CLOCK.slot_of(t) == 30  # slot 6 of word 1: a data slot
    tr.intensity[flip] = 230 - tr.intensity[flip]
    assert decode_track(tr, CLOCK) == [(0, 42), (24, None)]
    tr = make_track(42, t)
    tr.intensity[np.isin(CLOCK.slot_of(t), [10, 11])] = np.nan  # both slots of one bit: unrecoverable
    assert decode_track(tr, CLOCK) == [(0, None), (24, 42)]


@pytest.mark.parametrize("missing, want", [
    ([10], 42),  # a data slot: its Manchester partner (11) gives the bit
    ([11, 14, 21], 42),  # one slot of three different bits
    ([1], 42),  # a preamble slot: its value is known
    ([0, 2], 42),
    ([10, 11], None),  # both slots of one bit
    ([3], None),  # the preamble's red slot: no reference for the threshold
    ([0, 1, 2], None),  # no green reference
])
def test_decode_track_fills_missing_slots(missing, want):
    """A slot without a mid-slot sample (the bulb not detected for ~50 ms) no longer voids the word: the
    code fixes the preamble, and each data bit is sent twice (Manchester)."""
    tr = make_track(42, T2W)
    tr.intensity[np.isin(CLOCK.slot_of(T2W), missing)] = np.nan
    assert decode_track(tr, CLOCK) == [(0, want), (24, 42)]


def test_decode_track_fills_only_from_a_clear_partner():
    """Two overlapping bulbs whose codes differ in one bit blend there: the slots read near the threshold. A
    missing slot filled from such a partner made up a word (the dense scene read bulb 54 as 53); a partner
    less than FILL_MARGIN of the way from the threshold to its colour's level fills nothing. Read directly,
    the same faint partner still decodes."""
    tr = make_track(42, T2W, noise=0.0)
    slot = CLOCK.slot_of(T2W)
    thr, half = (200 + 30) / 2, (200 - 30) / 2
    side = np.sign(tr.intensity[slot == 11][0] - thr)
    tr.intensity[slot == 11] = thr + side * 0.3 * half  # right colour, but 30% of the way
    assert decode_track(tr, CLOCK)[0] == (0, 42)
    tr.intensity[slot == 10] = np.nan
    assert decode_track(tr, CLOCK)[0] == (0, None)
    tr.intensity[slot == 11] = thr + side * 0.7 * half
    assert decode_track(tr, CLOCK)[0] == (0, 42)


def test_decode_track_filled_slot_does_not_hide_a_misread():
    """A filled bit copies its partner, so a misread partner flips it; parity still catches one such error."""
    tr = make_track(42, T2W)
    slot = CLOCK.slot_of(T2W)
    tr.intensity[slot == 10] = np.nan
    tr.intensity[slot == 11] = 230 - tr.intensity[slot == 11]
    assert decode_track(tr, CLOCK)[0] == (0, None)


def test_assign_ids_rules():
    t = T2W
    const = make_track(7, t)
    const.intensity = 200 + np.random.default_rng(0).normal(0, 5, len(t))
    faint = make_track(7, t, gain=0.05)
    mixed = make_track(7, t)
    mixed.intensity[t >= WORD_MS] = make_track(9, t).intensity[t >= WORD_MS]
    a, b = make_track(7, t), make_track(7, t, rng=np.random.default_rng(1))
    out = assign_ids([const, faint, mixed, a, b], CLOCK, num_bulbs=400)
    assert [d.track for d in out] == [a, b] and all(d.bulb_id == 7 and d.n_words == 2 for d in out)
    assert out[0].t0_ms == -3 * SLOT_MS and out[0].t1_ms == 2 * WORD_MS + 3 * SLOT_MS
    assert assign_ids([a], CLOCK, num_bulbs=7) == []


def track_bulb(scene, d, tie_px=None):
    """Majority truth bulb (nearest visible projection) of the detections in a decoded span.

    With tie_px, return None (ambiguous) when the two bulbs nearest the track on average lie within
    tie_px (1080p-equivalent) of each other in distance: two bulbs merged into one blob."""
    tr = d.track
    det = tr.detected & (tr.t_ms >= d.t0_ms) & (tr.t_ms <= d.t1_ms)  # the ID covers only this span
    dist = []
    for k, xy in zip(tr.frames[det], tr.xy[det]):
        p, vis = project(scene, k)
        dist.append(np.where(vis, np.linalg.norm(p - xy, axis=1), np.inf))
    dist = np.array(dist)
    if tie_px is not None:
        two = np.sort(dist.mean(0))[:2]
        if two[1] - two[0] < tie_px * scene.size[1] / 1080:
            return None
    vals, counts = np.unique(dist.argmin(1), return_counts=True)
    return int(vals[np.argmax(counts)])


def assert_frames_classified(clock, t_ms, period, t0):
    """Frames in the middle 50 % of the clock's slots (the ones decoding uses) fall in the true slot,
    up to a whole number of words. At 30 fps against 100 ms slots a boundary is only known to a frame gap."""
    mid = (clock.slot_frac(t_ms) >= 0.25) & (clock.slot_frac(t_ms) < 0.75)
    d = clock.slot_of(t_ms[mid]) - np.floor((t_ms[mid] - t0) / period).astype(int)
    assert (d == d[0]).all() and d[0] % WORD_SLOTS == 0


@pytest.fixture(scope="module")
def short_scan(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("short")
    scene = make_scene(n_bulbs=40, seconds=10, orbit_deg=40)
    render_video(scene, tmp / "v.mp4", distractor=True)
    return scene, scan_video(tmp / "v.mp4", tmp / "kf", n_keyframes=20)


def test_end_to_end_synthetic_video(short_scan):
    scene, scan = short_scan
    assert 0 <= scan.merged_fraction < 0.1, scan.merged_fraction
    clock = fit_clock(scan.tracks)
    assert_frames_classified(clock, scene.t_ms, SLOT_MS, scene.word_offset_ms)
    out = assign_ids(scan.tracks, clock, num_bulbs=len(scene.points))
    for d in out:
        assert track_bulb(scene, d) == d.bulb_id
    # nothing accepted sits on the distractor
    for d in out:
        xy, _ = project(scene, d.track.frames[0], DISTRACTOR[None])
        assert np.linalg.norm(xy[0] - d.track.xy[0]) > 5
    # bulbs visible through >= 2 full words are decoded with >= 2 words
    n = len(scene.t_ms)
    vis = np.array([project(scene, k)[1] for k in range(n)])
    frames_2w = int(np.ceil(3 * WORD_MS * 30 / 1000))  # 2 aligned windows need < 3 words of continuous view
    seen = [b for b in range(len(scene.points))
            if (np.convolve(vis[:, b], np.ones(frames_2w), "valid") == frames_2w).any()]
    got = {d.bulb_id for d in out if d.n_words >= 2}
    assert len(seen) >= 10 and len(got & set(seen)) >= 0.95 * len(seen)


@pytest.fixture(scope="module")
def dense_scan(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("dense")
    scene = make_scene(n_bulbs=100, seconds=60, orbit_deg=360)
    render_video(scene, tmp / "v.mp4")
    return scene, scan_video(tmp / "v.mp4", tmp / "kf", n_keyframes=20)


def test_decode_dense_scene_floor(dense_scan):
    scene, scan = dense_scan
    clock = fit_clock(scan.tracks)
    assert_frames_classified(clock, scene.t_ms, SLOT_MS, scene.word_offset_ms)
    out = assign_ids(scan.tracks, clock, num_bulbs=len(scene.points))
    labels = [track_bulb(scene, d, tie_px=1) for d in out]
    wrong = [d.bulb_id for d, b in zip(out, labels) if b is not None and b != d.bulb_id]
    assert wrong == []
    assert len({d.bulb_id for d in out}) >= 0.75 * len(scene.points)


def test_parked_overlap_never_decodes_wrong_id(tmp_path):
    """Bulb A parks 2 px from bulb B for three words while dimming: one blob mixes their colours
    (and could form a parity-valid third ID); no accepted ID may be wrong. At 1.33 sigma apart the pair
    looks like one brighter bulb, so its samples are not erased: decoding alone must reject the mix."""
    A, B = 21, 42
    assert bin(A ^ B).count("1") >= 3 and max(A, B) < 64  # several differing data bits
    fps, w, h, sigma = 30, 960, 540, 1.5
    offset = float(np.random.default_rng(3).uniform(0, WORD_MS))  # one shared phase, like the firmware
    statics = {i + 1: (150 + 200 * (i % 4), 100 if i < 4 else 440) for i in range(8)}
    park0, park1 = 3 * WORD_MS, 6 * WORD_MS
    approach = (478 - 380) / 2 / fps * 1000  # 2 px/frame from x 380 to 2 px left of B
    t_ms = np.arange(int(9 * WORD_MS * fps / 1000)) * 1000 / fps

    def a_state(t):
        if t < park0 - approach:
            return 380.0, 230.0
        if t < park0:
            return 478 - (park0 - t) * fps / 1000 * 2, 230.0
        if t < park1:
            return 478.0, 230 - 110 * (t - park0) / (park1 - park0)  # dims 230 -> 120 while parked
        return 478 + (t - park1) * fps / 1000 * 2, 120.0

    def truth(t):
        xa, _ = a_state(t)
        return {**{i: np.array(p, float) for i, p in statics.items()}, A: np.array([xa, 270.0]), B: np.array([480.0, 270])}

    def on(i, t):
        return bool(encode(i)[int(np.floor((t - offset) / SLOT_MS)) % WORD_SLOTS])

    out = cv2.VideoWriter(str(tmp_path / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for t in t_ms:
        light, red = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
        pos, (_, amp_a) = truth(t), a_state(t)
        for i, p in pos.items():  # always lit: green for 1, red for 0
            if p[0] < w - 4:
                _add_dot(light if on(i, t) else red, p[0], p[1], amp_a if i == A else 180 if i == B else 230, sigma)
        out.write(bulb_bgr(light, red=red))
    out.release()
    scan = scan_video(tmp_path / "v.mp4", tmp_path / "kf", n_keyframes=2)
    clock = fit_clock(scan.tracks)
    word = WORD_SLOTS * clock.period_ms
    starts = clock.t0_ms + word * np.arange(-20, 20)
    assert ((starts >= park0) & (starts + word <= park1)).sum() >= 2  # the park holds two whole words
    decoded = assign_ids(scan.tracks, clock, num_bulbs=64)

    def parked_pair(t, xy):
        return park0 <= t < park1 and np.linalg.norm(xy - [480, 270]) <= 4

    for d in decoded:
        assert d.bulb_id in set(statics) | {A, B}, d.bulb_id
        tr = d.track
        sel = tr.detected & (tr.t_ms >= d.t0_ms) & (tr.t_ms <= d.t1_ms)
        hits = []
        for t, xy in zip(tr.t_ms[sel], tr.xy[sel]):
            pos = truth(t)
            nearest = min(pos, key=lambda i: np.linalg.norm(pos[i] - xy))
            hits.append(d.bulb_id in ({A, B} if parked_pair(t, xy) else {nearest}))
        assert np.mean(hits) > 0.5, (d.bulb_id, np.mean(hits))
    assert set(statics) <= {d.bulb_id for d in decoded}


def test_contrast_survives_colour_ramp():
    """A correctly signed, noiseless colour whose magnitude ramps 0.2 -> 0.8 along the track (a bulb
    approaching the camera): whole-track contrast scored it 5.77 < 6 and rejected a decodable word."""
    t = np.arange(0, 3 * WORD_MS, 1000 / 30) + 7
    on = encode(137)[CLOCK.slot_of(t) % WORD_SLOTS]
    tr = Track(np.arange(len(t)), t, np.zeros((len(t), 2)), np.ones(len(t), bool),
               np.where(on, 1.0, -1.0) * np.linspace(0.2, 0.8, len(t)), np.zeros(len(t), bool))
    out = assign_ids([tr], CLOCK, num_bulbs=400)
    assert [d.bulb_id for d in out] == [137]


@pytest.mark.parametrize("drift", ["brightness", "white_balance"])
def test_decode_through_drift_from_frames(tmp_path, drift):
    """Rendered frames in, IDs out: a 4x brightness ramp over a neutral background of 30, or a +-15 % drift
    of the camera's red gain, must not stop fit_clock or assign_ids."""
    ids = [3, 77, 140, 255, 301, 399]
    fps, w, h, sigma = 30, 960, 540, 1.5
    offset = float(np.random.default_rng(7).uniform(0, WORD_MS))
    t_ms = np.arange(10 * fps) * 1000 / fps
    out = cv2.VideoWriter(str(tmp_path / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for k, t in enumerate(t_ms):
        u = k / (len(t_ms) - 1)
        amp = 60 + 180 * u if drift == "brightness" else 230
        light, red = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
        for n, i in enumerate(ids):
            bit = encode(i)[int(np.floor((t - offset) / SLOT_MS)) % WORD_SLOTS]
            _add_dot(light if bit else red, 150 + 130 * n, 270, amp, sigma)
        frame = bulb_bgr(light, np.full((h, w), 30.0), red=red).astype(np.float32)
        if drift == "white_balance":
            frame[..., 2] *= 0.85 + 0.3 * u
        out.write(np.clip(frame, 0, 255).astype(np.uint8))
    out.release()
    scan = scan_video(tmp_path / "v.mp4", tmp_path / "kf", n_keyframes=2)
    clock = fit_clock(scan.tracks)
    assert {d.bulb_id for d in assign_ids(scan.tracks, clock, num_bulbs=400)} == set(ids)
