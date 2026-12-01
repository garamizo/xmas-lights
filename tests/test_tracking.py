import cv2
import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from synth import make_scene, project, render_video
from xmas_lights import CalibrationError
from xmas_lights.blinkcode import SLOT_MS, WORD_SLOTS
from xmas_lights.track_decode import (MIN_NEIGHBORS, _associate, _detect_blobs, _local_motion, _sample, detect_blobs,
                                     read_frames, scan_video)


@pytest.fixture(scope="module")
def big_video(tmp_path_factory):
    path = tmp_path_factory.mktemp("big") / "big.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1920, 1440))
    for i in range(60):
        out.write(np.full((1440, 1920, 3), i * 4, np.uint8))
    out.release()
    return path


def test_read_frames_downscales_and_timestamps(big_video):
    frames = list(read_frames(big_video))
    assert len(frames) == 60
    for i, (idx, t, bgr) in enumerate(frames):
        assert idx == i
        assert bgr.shape == (1080, 1440, 3)
        assert abs(t - i * 1000 / 30) < 1


def test_read_frames_keeps_portrait_1080(tmp_path):
    path = tmp_path / "portrait.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1080, 1920))
    for i in range(3):
        out.write(np.full((1920, 1080, 3), 40 * i, np.uint8))
    out.release()
    assert [bgr.shape for _, _, bgr in read_frames(path)] == [(1920, 1080, 3)] * 3


def test_read_frames_rejects_bad_timestamps(big_video, monkeypatch):
    real = cv2.VideoCapture

    class StuckClock:  # never subclass cv2 native types: their dealloc corrupts the heap
        def __init__(self, *args):
            self._cap = real(*args)

        def __getattr__(self, name):
            return getattr(self._cap, name)

        def get(self, prop):
            return 40.0 if prop == cv2.CAP_PROP_POS_MSEC else self._cap.get(prop)

    monkeypatch.setattr(cv2, "VideoCapture", StuckClock)
    with pytest.raises(CalibrationError, match="constant frame rate"):
        list(read_frames(big_video))


def test_read_frames_missing_file(tmp_path):
    with pytest.raises(CalibrationError):
        list(read_frames(tmp_path / "nope.mp4"))


def test_detect_blobs_finds_dots():
    rng = np.random.default_rng(0)
    img = rng.normal(50, 5, (1080, 1920))
    truth = np.stack([rng.uniform(50, 1870, 20), rng.uniform(50, 1030, 20)], 1)
    truth = truth[np.argsort(truth[:, 0])]
    ys, xs = np.mgrid[:1080, :1920]
    for x, y in truth:
        img += 150 * np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * 2.0 ** 2))
    gray = np.clip(img, 0, 255).astype(np.uint8)
    found = detect_blobs(gray)
    assert found.shape == (20, 2)
    d = np.linalg.norm(found[:, None] - truth[None], axis=2)
    assert d.min(1).max() < 1 and d.min(0).max() < 1
    assert detect_blobs(np.full((1080, 1920), 80, np.uint8)).shape == (0, 2)


def test_detect_blobs_same_in_portrait():
    rng = np.random.default_rng(1)
    img = np.zeros((1080, 1920))
    ys, xs = np.mgrid[:1080, :1920]
    for x, y in np.stack([rng.uniform(50, 1870, 30), rng.uniform(50, 1030, 30)], 1):
        img += 150 * np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * 1.2 ** 2))
    land = np.clip(img, 0, 255).astype(np.uint8)
    a, b = detect_blobs(land), detect_blobs(np.ascontiguousarray(land.T))
    assert len(a) == len(b) > 0
    assert np.abs(np.sort(a, 0) - np.sort(b[:, ::-1], 0)).max() < 1e-6


def test_detect_blobs_brightness_spread_not_merged():
    rng = np.random.default_rng(0)
    gx, gy = np.meshgrid(np.arange(20), np.arange(10))
    truth = np.stack([100 + 85 * gx.ravel(), 100 + 90 * gy.ravel()], 1) + rng.uniform(-20, 20, (200, 2))
    amp = 100 * 16 ** rng.uniform(0, 1, 200)  # 16x brightness spread; bright bulbs saturate and bloom
    sigma = 1.5 + 2 * truth[:, 0] / 1920  # 1.5-3.5: focus and distance vary across the frame
    img = np.zeros((1080, 1920))
    ys, xs = np.mgrid[:1080, :1920]
    for (x, y), a, s in zip(truth, amp, sigma):
        win = slice(int(y) - 20, int(y) + 21), slice(int(x) - 20, int(x) + 21)
        img[win] += a * np.exp(-((xs[win] - x) ** 2 + (ys[win] - y) ** 2) / (2 * s * s))
    xy, merged = _detect_blobs(np.clip(img, 0, 255).astype(np.uint8))
    assert len(xy) == 200 and merged.mean() < 0.02, merged.mean()


def test_detect_blobs_flags_merged():
    ys, xs = np.mgrid[:1080, :1920]
    dot = lambda x, y: 230 * np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * 2.0 ** 2))
    gray = np.clip(dot(500, 300) + dot(900, 500) + dot(905, 500) + dot(1300, 700), 0, 255).astype(np.uint8)
    xy, merged = _detect_blobs(gray)
    assert len(xy) == 3 and merged.tolist() == [False, True, False]  # sorted by label: row-major order
    # small thresholded blobs (a 4x1 line, a 5 px 3+2 shape) have no measurable shape and are not merged
    small = np.zeros((1080, 1920), np.uint8)
    small[100, 100:104] = 200
    small[300, 300:303] = small[301, 300:302] = 200
    xy, merged = _detect_blobs(small)
    assert len(xy) == 2 and not merged.any()


def test_associate_ends_ambiguous_tracks():
    pred = np.array([[0.0, 0], [10, 0], [50, 0]])
    gates = np.array([6.0, 6, 6])
    # detection 0 sits in the gates of tracks 0 and 1; track 2 holds two near-equal detections
    dets = np.array([[5.0, 0], [50, 3], [50, -3.2], [100, 0]])
    pairs, ended = _associate(pred, gates, dets)
    assert pairs == [] and ended == {0, 1, 2}
    # a clearly better detection in one gate is not ambiguous
    pairs, ended = _associate(pred[2:], gates[2:], np.array([[50, 1.0], [50, -5]]))
    assert pairs == [(0, 0)] and ended == set()


def test_kdtree_paths_match_dense_reference():
    """_local_motion, _associate and _sample against the dense formulas they replaced, on clustered points."""
    rng = np.random.default_rng(1)
    for _ in range(30):
        pos = rng.uniform(0, 60, (rng.integers(0, 80), 2)).round(1)  # rounding makes exact-radius ties
        anchors = rng.uniform(0, 60, (rng.integers(0, 80), 2)).round(1)
        disp = rng.normal(0, 2, (len(anchors), 2)).astype(rng.choice([np.float32, np.float64]))  # LK flow is float32
        want = np.full((len(pos), 2), np.nan)
        if len(pos) and len(anchors):
            near = np.linalg.norm(pos[:, None] - anchors[None], axis=2) < 5
            for i in np.flatnonzero(near.sum(1) >= MIN_NEIGHBORS):
                want[i] = np.median(disp[near[i]], axis=0)
        assert np.array_equal(_local_motion(pos, anchors, disp, 5.0), want, equal_nan=True)

        gates = rng.choice([1.0, 2.0, 3.5], len(pos))
        pairs, ended = _associate(pos, gates, anchors)
        if not len(pos) or not len(anchors):
            assert (pairs, ended) == ([], set())
            continue
        cost = np.linalg.norm(pos[:, None] - anchors[None], axis=2) / gates[:, None]
        inside = cost <= 1
        want_ended = set(np.flatnonzero(inside[:, inside.sum(0) >= 2].any(1)).tolist())
        for i in np.flatnonzero(inside.sum(1) >= 2):
            c = np.sort(cost[i][inside[i]])
            if c[1] <= 1.2 * c[0]:
                want_ended.add(int(i))
        ok = inside.copy()
        ok[list(want_ended)] = False
        rows, cols = linear_sum_assignment(np.where(ok, cost, 1e6))
        assert ended == want_ended
        assert pairs == [(int(r), int(c)) for r, c in zip(rows, cols) if ok[r, c]]

    gray = rng.integers(0, 256, (40, 50), dtype=np.uint8)
    xy = np.array([[0, 0], [49.4, 39.6], [10.5, 20.5], [11.5, 3.2], [25, 0.4]])
    want = [float(gray[max(round(y) - 2, 0):round(y) + 3, max(round(x) - 2, 0):round(x) + 3].max()) for x, y in xy]
    assert _sample(gray, xy, 2).tolist() == want


def test_reappearing_bulb_outside_coast_gate_stays_one_track(tmp_path):
    # 540p: gate = 3 px + 1 px per coasted frame. OFF in frames 10-11, back ON 6.5 px away:
    # outside the gate in frames 12-13 (5, 6 px), inside from frame 14 (7 px).
    out = cv2.VideoWriter(str(tmp_path / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (960, 540))
    ys, xs = np.mgrid[:540, :960]
    for k in range(30):
        x = 100 if k < 10 else 106.5
        img = 230 * np.exp(-((xs - x) ** 2 + (ys - 100) ** 2) / (2 * 1.5 ** 2)) * (k not in (10, 11))
        out.write(cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR))
    out.release()
    scan = scan_video(tmp_path / "v.mp4", tmp_path / "kf", n_keyframes=2)
    assert len(scan.tracks) == 1
    tr = scan.tracks[0]
    assert tr.frames[0] == 0 and tr.frames[-1] == 29
    assert not tr.detected[10:14].any() and tr.detected[14:].all()


@pytest.mark.parametrize("lamp_on", [
    lambda k: True,  # steady
    lambda k: k != 12,  # steady, one missed detection: a dropout is not a blink
    lambda k: 20 <= k <= 26,  # seen only while the bulbs are OFF (the frame-relative floor admits it then)
], ids=["steady", "dropout", "only-in-all-off"])
def test_coast_through_all_off_ignores_lamp_at_other_depth(tmp_path, lamp_on):
    # Two bulbs 20 px apart move left 1 px/frame, OFF together in frames 20-26 (an all-OFF slot); a lamp
    # 15 px below them (another depth) moves right. Following the lamp while coasting put bulb A's
    # prediction next to bulb B when both came back ON, and A's track took over B.
    out = cv2.VideoWriter(str(tmp_path / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (960, 540))
    ys, xs = np.mgrid[:540, :960]

    def where(k):  # (A, B, lamp) xy in frame k
        return np.array([[300 - k, 200], [320 - k, 200], [280 + 0.85 * k, 215]])

    for k in range(40):
        img = np.zeros((540, 960, 3), np.uint8)
        for n, (x, y) in enumerate(where(k)):
            if lamp_on(k) if n == 2 else not 20 <= k <= 26:
                g = 230 * np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * 2.5 ** 2))
                img[..., 1] = np.maximum(img[..., 1], g.astype(np.uint8))
        out.write(img)
    out.release()
    scan = scan_video(tmp_path / "v.mp4", tmp_path / "kf", n_keyframes=2)
    for tr in scan.tracks:
        det = zip(tr.frames[tr.detected], tr.xy[tr.detected])
        who = {int(np.linalg.norm(where(k) - xy, axis=1).argmin()) for k, xy in det}
        assert len(who) == 1, (tr.frames[tr.detected], who)
    assert sum(tr.detected.sum() for tr in scan.tracks) == 2 * 33 + sum(map(lamp_on, range(40)))


def match_tracks(scene, tracks):
    """Label each track with the bulb nearest its first detection (within 2 px), or -1."""
    labels = []
    for tr in tracks:
        k = tr.frames[tr.detected][0]
        xy, vis = project(scene, k)
        d = np.linalg.norm(xy - tr.xy[tr.detected][0], axis=1)
        d[~vis] = np.inf
        labels.append(int(np.argmin(d)) if d.min() < 2 else -1)
    return labels


@pytest.fixture(scope="module")
def short_scan(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("short")
    scene = make_scene(n_bulbs=40, seconds=10, orbit_deg=40)
    render_video(scene, tmp / "v.mp4", distractor=True)
    return scene, scan_video(tmp / "v.mp4", tmp / "kf", n_keyframes=20)


def test_synth_scene_has_three_complete_words():
    scene = make_scene(n_bulbs=40, seconds=10, orbit_deg=40)
    first = scene.word_offset_ms % (SLOT_MS * WORD_SLOTS)
    assert first + 3 * SLOT_MS * WORD_SLOTS <= scene.t_ms[-1]


def test_scan_tracks_bulbs_through_off_slots(short_scan):
    scene, scan = short_scan
    n = len(scene.t_ms)
    assert len(scan.frame_t_ms) == n and scan.image_size == scene.size
    always = np.all([project(scene, k)[1] for k in range(n)], axis=0)
    assert always.sum() >= 10
    labels = np.array(match_tracks(scene, scan.tracks))
    good = 0
    for b in np.flatnonzero(always):
        for tr, lab in zip(scan.tracks, labels):
            if lab != b or len(tr.frames) < 0.8 * n:
                continue
            truth = np.array([project(scene, k)[0][b] for k in tr.frames[tr.detected]])
            assert np.linalg.norm(tr.xy[tr.detected] - truth, axis=1).max() < 2
            good += 1
            break
    assert good >= 0.9 * always.sum()


def test_track_samples_are_consistent(short_scan):
    _, scan = short_scan
    for tr in scan.tracks:
        assert len(tr.frames) == len(tr.t_ms) == len(tr.xy) == len(tr.detected) == len(tr.intensity)
        assert np.all(np.diff(tr.frames) == 1)
        assert tr.detected[0] and tr.detected[-1]
    # coasting through OFF slots: some samples are not detections, and their intensity is low
    det = np.concatenate([tr.detected for tr in scan.tracks])
    inten = np.concatenate([tr.intensity for tr in scan.tracks])
    assert (~det).sum() > 0.2 * det.size
    assert np.nanmedian(inten[~det]) < np.nanmedian(inten[det]) - 100


def test_scan_keyframes_not_phase_locked(tmp_path):
    scene = make_scene(seconds=60)
    render_video(scene, tmp_path / "v.mp4")
    scan = scan_video(tmp_path / "v.mp4", tmp_path / "kf", n_keyframes=250)
    assert 240 <= len(scan.keyframes) <= 250
    idx = [k for k, _, _ in scan.keyframes]
    assert idx == sorted(idx)
    phases = {int((t - scene.word_offset_ms) // SLOT_MS) % WORD_SLOTS for _, t, _ in scan.keyframes}
    assert phases == set(range(WORD_SLOTS))
    for k, t, name in scan.keyframes:
        assert name == f"f{k:06d}.jpg" and (tmp_path / "kf" / name).is_file()
        assert t == scan.frame_t_ms[k]
