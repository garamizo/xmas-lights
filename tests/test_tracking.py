import warnings

import cv2
import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from synth import _add_dot, bulb_bgr, bulb_green, make_scene, project, render_video
from xmas_lights import CalibrationError
from xmas_lights.blinkcode import SLOT_MS, WORD_SLOTS
from xmas_lights.track_decode import (COAST_PENALTY, MIN_NEIGHBORS, WIN_RATIO, _associate, _colour_sample, _detect_blobs, _local_motion, _refine,
                                     detect_blobs, read_frames, scan_video)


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


@pytest.mark.parametrize("fps, step", [(30, 1), (60, 1), (120, 2), (150, 3)])
def test_read_frames_max_fps(tmp_path, fps, step):
    """Above max_fps only every step-th frame is read (step = ceil(fps / max_fps)); indices stay consecutive and
    timestamps real."""
    path = tmp_path / "v.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(36):
        out.write(np.full((48, 64, 3), i * 7, np.uint8))
    out.release()
    frames = list(read_frames(path, max_fps=60))
    assert len(frames) == -(-36 // step)
    for n, (idx, t, bgr) in enumerate(frames):
        assert idx == n
        assert abs(t - n * step * 1000 / fps) < 1
        assert abs(bgr.mean() - n * step * 7) < 3.5  # mp4v decodes flat frames a few levels off


def test_scan_video_reads_at_most_60_fps(tmp_path):
    path = tmp_path / "v.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 120, (960, 540))
    light = np.zeros((540, 960))
    _add_dot(light, 300, 200, 230, 1.5)
    for _ in range(48):
        out.write(bulb_bgr(light))
    out.release()
    scan = scan_video(path, tmp_path / "kf", n_keyframes=2)
    assert len(scan.frame_t_ms) == 24 and abs(np.diff(scan.frame_t_ms).mean() - 1000 / 60) < 1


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


@pytest.mark.parametrize("colour", ["green", "red"])
@pytest.mark.parametrize("shape, amp, sigma", [
    ((540, 960), 230, 1.5), ((1080, 1920), 150, 1.2), ((1080, 1920), 150, 2), ((1080, 1920), 100, 1.5),
    ((1080, 1920), 1600, 3.5), ((1080, 1920), 2000, 4)])
def test_bulb_bgr_ring_colour(shape, amp, sigma, colour):
    """Every bulb shape the detector tests use has a glow ring in its code colour (green 1, red 0), as on camera."""
    h, w = shape
    light = np.zeros(shape)
    _add_dot(light, w / 2, h / 2, amp, sigma)
    bg = np.full(shape, 40.0)
    bgr = bulb_bgr(light, background=bg) if colour == "green" else bulb_bgr(np.zeros(shape), background=bg, red=light)
    assert bgr.shape == (h, w, 3) and bgr.dtype == np.uint8
    a = min(h, w) / 1080
    ys, xs = np.mgrid[:h, :w]
    r = np.hypot(xs - w / 2, ys - h / 2)
    ring = (r >= 3 * a) & (r <= 7 * a)
    b, g, red = (bgr[..., i][ring].astype(float).mean() for i in range(3))
    if colour == "green":
        assert g - red >= 25, g - red  # above the detector's COLOUR_MIN 20
    else:
        # a neutral background adds to R and G alike, so the ratio is lower than G - R suggests
        assert (red - max(g, b)) / red >= 0.4, (red, g, b)  # above the detector's RED_MIN 0.35
    assert bgr[h // 2, w // 2 + 40].tolist() == [40, 40, 40]
    if shape == (540, 960):
        assert bgr[h // 2, w // 2, 1 if colour == "green" else 2] >= 200


def _frame(dots, shape=(1080, 1920), background=None, neutral=(), red=(), warm=()):
    """BGR frame of green bulbs [(x, y, amp, sigma)], red bulbs (same form), neutral (all-channel) dots and
    coloured non-bulb lights [(x, y, amp, sigma, (b, g, r) gains)], over a gray background."""
    light, rlight = np.zeros(shape), np.zeros(shape)
    for x, y, amp, sigma in dots:
        _add_dot(light, x, y, amp, sigma)
    for x, y, amp, sigma in red:
        _add_dot(rlight, x, y, amp, sigma)
    bg = np.zeros(shape) if background is None else background.astype(float)
    for x, y, amp, sigma in neutral:
        _add_dot(bg, x, y, amp, sigma)
    bgr = bulb_bgr(light, bg, red=rlight if len(red) else None)
    if warm:
        extra = np.zeros(shape + (3,))
        for x, y, amp, sigma, gains in warm:
            for c, k in enumerate(gains):
                _add_dot(extra[..., c], x, y, k * amp, sigma)
        bgr = np.clip(bgr + extra, 0, 255).astype(np.uint8)
    return bgr


def _nearest(found, truth):
    d = np.linalg.norm(np.asarray(found)[:, None] - np.asarray(truth, float)[None], axis=2)
    return d.min(1), d.min(0)


def test_detect_blobs_finds_dots():
    rng = np.random.default_rng(0)
    truth = np.stack([rng.uniform(50, 1870, 20), rng.uniform(50, 1030, 20)], 1)
    bgr = _frame([(x, y, 150, 2.0) for x, y in truth], background=rng.normal(50, 5, (1080, 1920)))
    found = detect_blobs(bgr)
    assert found.shape == (20, 2)
    d_found, d_truth = _nearest(found, truth)
    assert d_found.max() < 1 and d_truth.max() < 1
    assert detect_blobs(np.full((1080, 1920, 3), 80, np.uint8)).shape == (0, 2)


def test_detect_blobs_same_in_portrait():
    rng = np.random.default_rng(1)
    xy = np.stack([rng.uniform(50, 1870, 60), rng.uniform(50, 1030, 60)], 1)
    xy = xy[np.linalg.norm(xy - [505, 505], axis=1) > 60][:30]  # random dots away from the equal pair
    pair = [(500, 510), (510, 500)]  # equal brightness, 14 px apart: inside NMS_PX, but two bulbs
    land = _frame([(x, y, 150, 1.2) for x, y in xy] + [(x, y, 150, 1.2) for x, y in pair])
    a, b = detect_blobs(land), detect_blobs(np.ascontiguousarray(land.transpose(1, 0, 2)))
    assert len(a) == len(b) == 32
    assert np.abs(np.sort(a, 0) - np.sort(b[:, ::-1], 0)).max() < 1e-6


def test_detect_blobs_brightness_spread_not_merged():
    rng = np.random.default_rng(0)
    gx, gy = np.meshgrid(np.arange(20), np.arange(10))
    truth = np.stack([100 + 85 * gx.ravel(), 100 + 90 * gy.ravel()], 1) + rng.uniform(-20, 20, (200, 2))
    # 9x brightness spread; bright bulbs saturate and bloom. The dimmest stay above the frame-relative
    # floor (FLOOR_FRAC of the brightest green peaks): dimmer bulbs are indistinguishable from bulb-lit needles
    amp = 180 * 9 ** rng.uniform(0, 1, 200)
    sigma = 1.5 + 2 * truth[:, 0] / 1920  # 1.5-3.5: focus and distance vary across the frame
    xy, merged, _ = _detect_blobs(_frame([(x, y, a, s) for (x, y), a, s in zip(truth, amp, sigma)]))
    assert len(xy) == 200 and merged.mean() < 0.02, (len(xy), merged.mean())


def test_detect_blobs_rejects_dim_green_specks_beside_bright_bulbs():
    """Needles lit by the bulbs are green too; on a real video only brightness separates them (bulbs >= 184
    blurred G, needle peaks mostly 97-120): dim specks are rejected when bright bulbs are in the frame."""
    rng = np.random.default_rng(4)
    bulbs = [(x, y, 230, 2) for x, y in zip(rng.uniform(100, 1800, 30), rng.uniform(100, 980, 30))]
    # amp 120: blurred G ~115, top-hat ~115, ring green ~31 -- like the real needle peaks, and green
    specks = [(x, y, 120, 1.2) for x, y in zip(rng.uniform(100, 1800, 200), rng.uniform(100, 980, 200))]
    specks = [p for p in specks if min(np.hypot(p[0] - b[0], p[1] - b[1]) for b in bulbs) > 30]
    found = detect_blobs(_frame(bulbs + specks))
    d_found, d_truth = _nearest(found, [(x, y) for x, y, _, _ in bulbs])
    assert len(found) == 30 and d_truth.max() < 1, (len(found), len(specks))


def test_detect_blobs_bright_lamp_does_not_raise_floor():
    """The floor follows the brightest GREEN peaks: a bright neutral lamp must not hide dimmer bulbs."""
    rng = np.random.default_rng(5)
    bulbs = [(x, y, 160, 2) for x, y in zip(rng.uniform(100, 1800, 20), rng.uniform(100, 980, 20))]
    lamps = [(960, 540, 3000, 12)]  # a large saturated neutral light
    bulbs = [b for b in bulbs if np.hypot(b[0] - 960, b[1] - 540) > 80]
    found = detect_blobs(_frame(bulbs, neutral=lamps))
    d_found, d_truth = _nearest(found, [(x, y) for x, y, _, _ in bulbs])
    assert len(found) == len(bulbs) and d_truth.max() < 1, (len(found), len(bulbs))


def test_detect_blobs_colour():
    green = [(800, 400, 230, 2), (1212, 600, 180, 2), (1506, 600, 180, 2)]  # above the frame-relative floor
    neutral = [(400, 400, 230, 2), (1200, 600, 230, 2), (1500, 600, 230, 2)]
    found = detect_blobs(_frame(green, neutral=neutral))
    d_found, d_truth = _nearest(found, [(x, y) for x, y, _, _ in green])
    # the light 6 px away is joined to the bulb's core and pulls its centroid (see _refine); 12 px away it is not
    assert len(found) == 3 and d_truth[:2].max() < 1 and d_truth[2] < 4.5, found


def test_detect_blobs_cap_tip_single():
    xy, merged, _ = _detect_blobs(_frame([(800, 400, 230, 2), (809, 400, 90, 2)]))
    assert len(xy) == 1 and np.linalg.norm(xy[0] - [800, 400]) < 1 and not merged[0], (xy, merged)


def test_detect_blobs_warm_white_balance():
    rng = np.random.default_rng(0)
    truth = np.stack([rng.uniform(50, 1870, 20), rng.uniform(50, 1030, 20)], 1)
    bgr = _frame([(x, y, 150, 2.0) for x, y in truth], background=rng.normal(50, 5, (1080, 1920)))
    bgr[..., 2] = np.clip(bgr[..., 2] * 1.3, 0, 255).astype(np.uint8)
    assert len(detect_blobs(bgr)) == 20


def test_detect_blobs_saturated_plateau():
    rng = np.random.default_rng(2)
    normal = [(x, y, 230, 2) for x, y in zip(rng.uniform(100, 1800, 10), rng.uniform(100, 980, 10))]
    dots = [(960, 540, 2000, 4)] + [d for d in normal if np.hypot(d[0] - 960, d[1] - 540) > 80]
    xy, merged, _ = _detect_blobs(_frame(dots))
    assert len(xy) == len(dots) and not merged.any(), (len(xy), len(dots), merged)


def _streak(top, x0, x1, y, v0, v1, half_h=3):
    """A motion-blurred core: a band from x0 to x1, brightness falling linearly from v0 to v1."""
    for x in range(x0, x1 + 1):
        top[y - half_h:y + half_h + 1, x] = v0 + (v1 - v0) * (x - x0) / (x1 - x0)


def test_refine_centroid_of_whole_core():
    """A streaked core brightest at one end: the position is its whole core's centroid, not the peak's
    neighbourhood (a small window around the peak jitters as the brightest pixel moves along the streak)."""
    top = np.zeros((200, 200), np.uint8)
    _streak(top, 92, 108, 100, 120, 80)  # within the NMS_PX window of its peak
    thr = 120 / 2
    ys, xs = np.nonzero(top >= thr)
    wt = top[ys, xs].astype(float) - thr + 1
    want = [(wt @ xs) / wt.sum(), (wt @ ys) / wt.sum()]
    assert np.abs(_refine(top, np.array([[92.0, 100.0]]), 1.0)[0] - want).max() < 0.05


def test_refine_two_peaks_in_one_core_stay_apart():
    """Two kept peaks joined by one core: each takes the pixels nearer to it, so they never collapse onto
    one position (one bulb would then have two tracks sharing every detection)."""
    top = np.zeros((200, 200), np.uint8)
    _streak(top, 80, 100, 100, 120, 120)
    _streak(top, 101, 121, 100, 118, 118)
    out = _refine(top, np.array([[86.0, 100.0], [115.0, 100.0]]), 1.0)
    assert np.linalg.norm(out[0] - out[1]) > 15, out
    assert abs(out[0, 0] - 90.5) < 1 and abs(out[1, 0] - 110.5) < 1, out


def _close_up(core_px, colour):
    """A close, bright bulb at (960, 540): a saturated white core wider than the colour ring, glow of
    its colour outside it; three normal bulbs of the same colour elsewhere."""
    others = [(500, 300, 600, 2), (1400, 300, 600, 2), (500, 800, 600, 2)]
    bgr = _frame(others) if colour == "green" else _frame([], red=others)
    ys, xs = np.mgrid[:1080, :1920]
    r = np.hypot(xs - 960, ys - 540)
    glow = 255 * np.exp(-np.maximum(r - core_px, 0) ** 2 / (2 * 5.0 ** 2))
    c = 1 if colour == "green" else 2
    bgr[..., c] = np.maximum(bgr[..., c], glow.astype(np.uint8))
    bgr[r <= core_px] = 255
    return bgr


@pytest.mark.parametrize("colour", ["green", "red"])
@pytest.mark.parametrize("core_px", [4, 10, 14])
def test_detect_blobs_close_up_white_core(core_px, colour):
    bgr = _close_up(core_px, colour)
    d_found, d_truth = _nearest(detect_blobs(bgr), [(960, 540), (500, 300), (1400, 300), (500, 800)])
    assert d_truth.max() < 1, d_truth


def _scatter(n, seed, amp, sigma=2, away=()):
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        x, y = rng.uniform(100, 1820), rng.uniform(100, 980)
        if all(np.hypot(x - p[0], y - p[1]) > 40 for p in pts + list(away)):
            pts.append((x, y, amp, sigma))
    return pts


def test_detect_blobs_red():
    red = _scatter(10, 0, 230)
    found = detect_blobs(_frame([], red=red))
    d_found, d_truth = _nearest(found, [(x, y) for x, y, _, _ in red])
    assert len(found) == 10 and d_truth.max() < 1, found


def test_detect_blobs_rejects_warm_and_yellow():
    warm = (0.5, 0.8, 1.0)  # B, G, R gains of a warm-white lamp
    bgr = _frame([(800, 400, 230, 2), (1600, 400, 115, 2)], red=[(1200, 400, 230, 2), (1600, 400, 115, 2)],
                 warm=[(400, 400, 230, 2, warm), (400, 800, 2000, 4, warm)])
    found = detect_blobs(bgr)  # (1600, 400): green + red light at once, a colour switch mid-exposure
    d_found, d_truth = _nearest(found, [(800, 400), (1200, 400)])
    assert len(found) == 2 and d_truth.max() < 1, found


def test_detect_blobs_steady_red_lights_do_not_hide_red_bulbs():
    lights = [(700, 540, 3000, 6), (1300, 540, 3000, 6)]  # standby LEDs: pass the red test, far brighter
    bulbs = _scatter(20, 1, 160, away=lights)
    found = detect_blobs(_frame([], red=bulbs + lights))
    d_found, d_truth = _nearest(found, [(x, y) for x, y, _, _ in bulbs])
    assert d_truth.max() < 1, d_truth


@pytest.mark.parametrize("colour", ["green", "red"])
def test_detect_blobs_single_colour_frames(colour):
    """Preamble slots light every bulb one colour: the other class is empty."""
    bulbs = _scatter(20, 2, 230)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = detect_blobs(_frame(bulbs) if colour == "green" else _frame([], red=bulbs))
    assert len(found) == 20


def test_detect_blobs_dim_red_beside_bright_green():
    green = _scatter(20, 3, 230)
    red = _scatter(20, 4, 120, away=green)
    found = detect_blobs(_frame(green, red=red))
    d_found, d_truth = _nearest(found, [(x, y) for x, y, _, _ in green + red])
    assert len(found) == 40 and d_truth.max() < 1, len(found)


def test_detect_blobs_border():
    xy = detect_blobs(_frame([(3, 500, 230, 2), (1916, 1077, 230, 2)]))
    d_found, d_truth = _nearest(xy, [(3, 500), (1916, 1077)])
    assert len(xy) == 2 and d_truth.max() < 2, xy


def test_associate_ends_ambiguous_tracks():
    pred = np.array([[0.0, 0], [10, 0], [50, 0]])
    gates = np.array([6.0, 6, 6])
    # detection 0 sits in the gates of tracks 0 and 1; track 2 holds two near-equal detections
    dets = np.array([[5.0, 0], [50, 3], [50, -3.2], [100, 0]])
    pairs, ended = _associate(pred, gates, dets, np.zeros(3, bool))
    assert pairs == [] and ended == {0, 1, 2}
    # a clearly better detection in one gate is not ambiguous
    pairs, ended = _associate(pred[2:], gates[2:], np.array([[50, 1.0], [50, -5]]), np.zeros(1, bool))
    assert pairs == [(0, 0)] and ended == set()


def test_associate_shared_detection_goes_to_clear_winner():
    """A detection in two gates goes to the track it is clearly closer to (cost at most half the other's, a
    coasting track paying COAST_PENALTY); the loser keeps coasting. Only a near-tie ends both tracks."""
    pred, gates = np.array([[0.0, 0], [10, 0]]), np.array([10.0, 10])
    detected = np.zeros(2, bool)
    assert _associate(pred, gates, np.array([[2.0, 0]]), detected) == ([(0, 0)], set())
    assert _associate(pred, gates, np.array([[5.0, 0]]), detected) == ([], {0, 1})  # a tie
    # the loser still takes its own detection
    assert _associate(pred, gates, np.array([[2.0, 0], [11, 0]]), detected) == ([(0, 0), (1, 1)], set())
    # detected beats coasting: 1.5/6 = 0.25 against 6.5/14 = 0.46 is a tie, unless the coaster pays
    pred, gates = np.array([[0.0, 0], [8, 0]]), np.array([6.0, 14])
    det = np.array([[1.5, 0]])
    assert _associate(pred, gates, det, np.array([False, False])) == ([], {0, 1})
    assert _associate(pred, gates, det, np.array([False, True])) == ([(0, 0)], set())


def test_kdtree_paths_match_dense_reference():
    """_local_motion and _associate against the dense formulas they replaced, on clustered points."""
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
        coasting = rng.random(len(pos)) < 0.3
        pairs, ended = _associate(pos, gates, anchors, coasting)
        if not len(pos) or not len(anchors):
            assert (pairs, ended) == ([], set())
            continue
        cost = np.linalg.norm(pos[:, None] - anchors[None], axis=2) / gates[:, None]
        inside = cost <= 1
        for j in np.flatnonzero(inside.sum(0) >= 2):  # a clear winner keeps a shared detection
            rows = np.flatnonzero(inside[:, j])
            c = cost[rows, j] + COAST_PENALTY * coasting[rows]
            o = np.argsort(c, kind="stable")
            if c[o[0]] <= WIN_RATIO * c[o[1]]:
                inside[rows[o[1:]], j] = False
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



def test_sudden_camera_jerk_keeps_every_track(tmp_path):
    """Handheld shake: the scene's motion jumps from 2 to 7 px per frame. Last frame's motion predicts 5 px
    short of every bulb, outside the 3 px gate (540p); this frame's unambiguous matches re-predict them."""
    out = cv2.VideoWriter(str(tmp_path / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (960, 540))
    for k in range(30):
        shift = 2 * k if k < 15 else 28 + 7 * (k - 14)
        light = np.zeros((540, 960))
        for gx in range(4):
            for gy in range(3):
                _add_dot(light, 200 + 80 * gx + shift, 150 + 80 * gy, 230, 1.5)
        out.write(bulb_bgr(light))
    out.release()
    scan = scan_video(tmp_path / "v.mp4", tmp_path / "kf", n_keyframes=2)
    assert len(scan.tracks) == 12
    assert all(tr.frames[0] == 0 and tr.frames[-1] == 29 and tr.detected.all() for tr in scan.tracks)


def test_reappearing_bulb_outside_coast_gate_stays_one_track(tmp_path):
    # 540p: gate = 3 px + 1 px per coasted frame. OFF in frames 10-11, back ON 6.5 px away:
    # outside the gate in frames 12-13 (5, 6 px), inside from frame 14 (7 px).
    out = cv2.VideoWriter(str(tmp_path / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (960, 540))
    ys, xs = np.mgrid[:540, :960]
    for k in range(30):
        x = 100 if k < 10 else 106.5
        img = 230 * np.exp(-((xs - x) ** 2 + (ys - 100) ** 2) / (2 * 1.5 ** 2)) * (k not in (10, 11))
        out.write(bulb_bgr(img))
    out.release()
    scan = scan_video(tmp_path / "v.mp4", tmp_path / "kf", n_keyframes=2)
    assert len(scan.tracks) == 1
    tr = scan.tracks[0]
    assert tr.frames[0] == 0 and tr.frames[-1] == 29
    assert not tr.detected[10:14].any() and tr.detected[14:].all()


@pytest.mark.parametrize("lamp_on", [
    lambda k: True,  # steady
    lambda k: k != 12,  # steady, one missed detection
], ids=["steady", "dropout"])
def test_synchronized_switch_ignores_lamp_at_other_depth(tmp_path, lamp_on):
    # Two always-lit bulbs 20 px apart move left 1 px/frame, green until frame 19, red from frame 21, and
    # yellow in frame 20 (the preamble's green->red edge: every bulb switches at once, so none is detected);
    # a steady green lamp 15 px below them (another depth) moves right. Following the lamp through the
    # yellow frame must not put bulb A's prediction next to bulb B.
    out = cv2.VideoWriter(str(tmp_path / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (960, 540))

    def where(k):  # (A, B, lamp) xy in frame k
        return np.array([[300 - k, 200], [320 - k, 200], [280 + 0.85 * k, 215]])

    for k in range(40):
        green, red = np.zeros((540, 960)), np.zeros((540, 960))
        g = 1.0 if k < 20 else 0.5 if k == 20 else 0.0
        for n, (x, y) in enumerate(where(k)):
            if n == 2:
                if lamp_on(k):
                    _add_dot(green, x, y, 230, 2.5)
            else:
                _add_dot(green, x, y, 230 * g, 2.5)
                _add_dot(red, x, y, 230 * (1 - g), 2.5)
        out.write(bulb_bgr(green, red=red))
    out.release()
    scan = scan_video(tmp_path / "v.mp4", tmp_path / "kf", n_keyframes=2)
    for tr in scan.tracks:
        det = zip(tr.frames[tr.detected], tr.xy[tr.detected])
        who = {int(np.linalg.norm(where(k) - xy, axis=1).argmin()) for k, xy in det}
        assert len(who) == 1, (tr.frames[tr.detected], who)
    assert sum(tr.detected.sum() for tr in scan.tracks) == 2 * 39 + sum(map(lamp_on, range(40)))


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


def test_scan_tracks_bulbs(short_scan):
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
    scene, scan = short_scan
    for tr in scan.tracks:
        n = len(tr.frames)
        assert n == len(tr.t_ms) == len(tr.xy) == len(tr.detected) == len(tr.intensity) == len(tr.merged)
        assert np.all(np.diff(tr.frames) == 1)
        assert tr.detected[0] and tr.detected[-1]
        assert np.isnan(tr.intensity[~tr.detected]).all()  # coasting: no colour from a predicted position
    # bulbs are always lit: tracks rarely coast
    det = np.concatenate([tr.detected for tr in scan.tracks])
    assert det.mean() >= 0.9, det.mean()
    # the colour value follows the bulb's code: green (1) positive, red (0) negative
    dt = scene.t_ms[1] - scene.t_ms[0]
    agree = []
    for tr, lab in zip(scan.tracks, match_tracks(scene, scan.tracks)):
        if lab < 0:
            continue
        for t, d, c in zip(tr.t_ms, tr.detected, tr.intensity):
            frac = ((t - scene.word_offset_ms) / SLOT_MS) % 1
            if d and np.isfinite(c) and 0.25 <= frac < 0.75:
                agree.append((c > 0) == (bulb_green(scene, t, t + dt / 2)[lab] > 0.5))
    assert len(agree) > 1000 and np.mean(agree) >= 0.95, (len(agree), np.mean(agree))


@pytest.mark.parametrize("colour", ["green", "red"])
def test_colour_sample_signs(colour):
    green = [(200 + 150 * i, 300, 230, 2) for i in range(5)]
    red = [(200 + 150 * i, 700, 230, 2) for i in range(5)]
    bgr = _frame(green, red=red, background=np.full((1080, 1920), 30.0))
    xy = np.array([(x, y) for x, y, _, _ in (green if colour == "green" else red)] + [(1500, 500)], float)
    c = _colour_sample(bgr, xy, 1.0)
    assert ((c[:5] > 0.3) if colour == "green" else (c[:5] < -0.3)).all(), c
    assert np.isfinite(c[5]) and abs(c[5]) < 0.05, c[5]  # plain background: G + R = 60, readable and neutral
    dark = _frame(green, background=np.full((1080, 1920), 15.0))
    assert np.isnan(_colour_sample(dark, np.array([[1500.0, 500]]), 1.0)).all()  # G + R = 30: too dark to read


@pytest.mark.parametrize("colour", ["green", "red"])
@pytest.mark.parametrize("core_px", [4, 10, 14])
def test_colour_sample_close_up(core_px, colour):
    c = _colour_sample(_close_up(core_px, colour), np.array([[960.0, 540]]), 1.0)[0]
    assert (c > 0.2) if colour == "green" else (c < -0.2), c


def test_static_camera_tracks_every_bulb(tmp_path):
    """Always lit: one track per bulb for the whole video, detected in every frame whose exposure does not
    span the bulb's colour switch (a yellow frame coasts)."""
    scene = make_scene(n_bulbs=30, seconds=8, orbit_deg=0)
    render_video(scene, tmp_path / "v.mp4", distractor=False)
    scan = scan_video(tmp_path / "v.mp4", tmp_path / "kf", n_keyframes=2)
    n = len(scene.t_ms)
    always = np.flatnonzero(np.all([project(scene, k)[1] for k in range(n)], axis=0))
    assert len(always) >= 10
    labels = match_tracks(scene, scan.tracks)
    dt = scene.t_ms[1] - scene.t_ms[0]
    pure = np.array([np.isin(bulb_green(scene, t, t + dt / 2), (0.0, 1.0)) for t in scene.t_ms])  # (frames, bulbs)
    for b in always:
        mine = [tr for tr, lab in zip(scan.tracks, labels) if lab == b]
        assert len(mine) == 1, (b, len(mine))
        tr = mine[0]
        assert tr.frames[0] == 0 and tr.frames[-1] == n - 1, (b, tr.frames[0], tr.frames[-1])
        assert tr.detected[pure[:, b]].all(), (b, np.flatnonzero(~tr.detected & pure[:, b]))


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


def _dense_colour(bgr, xy, a):
    """Reference: the colour scores and value from whole-frame planes (the formulas before ring gathering)."""
    from xmas_lights.track_decode import _ring_quads, _second_least
    b, g, r = (bgr[..., i].astype(np.float32) for i in range(3))
    green = _second_least(_ring_quads(g - r, xy, a))
    qr = _ring_quads(r, xy, a)
    with np.errstate(invalid="ignore", divide="ignore"):
        red = _second_least(np.where(qr > 0, _ring_quads(r - np.maximum(g, b), xy, a) / qr,
                                     np.where(np.isnan(qr), np.nan, 0.0)))
    return green, red


def test_colour_scores_match_dense_planes():
    """Gathering ring pixels gives exactly what whole-frame planes gave, at the border too."""
    from xmas_lights.track_decode import _scores
    rng = np.random.default_rng(3)
    bgr = _frame(_scatter(15, 5, 230), red=_scatter(15, 6, 230), background=rng.normal(40, 8, (1080, 1920)))
    bgr = np.clip(bgr.astype(int) + rng.integers(-20, 20, bgr.shape), 0, 255).astype(np.uint8)
    xy = np.vstack([rng.uniform(0, [1919, 1079], (200, 2)), [[0, 0], [1919, 1079], [2, 540], [960, 1078]]])
    for a in (1.0, 2.0, 4.0, 0.5):
        got, want = _scores(bgr, xy, a), _dense_colour(bgr, xy, a)
        for x, y in zip(got, want):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-4, equal_nan=True)


@pytest.mark.parametrize("colour", ["green", "red"])
def test_detect_blobs_colour_matches_sampler(colour):
    """The detector returns each detection's colour value, reusing its own ring choice: the same as sampling
    afresh, close-up bulbs (wider ring) included."""
    bgr = np.maximum(_close_up(10, colour), _frame(_scatter(10, 7, 230), red=_scatter(10, 8, 230, away=[(960, 540)])))
    xy, merged, c = _detect_blobs(bgr)
    assert len(xy) >= 15 and c.shape == (len(xy),)
    np.testing.assert_allclose(c, _colour_sample(bgr, xy, 1.0), equal_nan=True)
