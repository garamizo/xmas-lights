"""Single streaming video pass: frames, bulb blob tracks with intensity samples, and keyframes."""
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree

from xmas_lights import CalibrationError
from xmas_lights.blinkcode import SLOT_MS, WORD_SLOTS, decode

log = logging.getLogger(__name__)

# pixel values are for 1080p and scale with the shorter image side (areas with its square)
TOPHAT_PX = 41
MARGIN = 60  # gray levels above the local background
MIN_AREA, MAX_AREA = 4, 800
NEIGHBOR_PX = 80
GATE_PX, GATE_GROWTH_PX = 6, 2  # gate radius, plus this per coasted frame
MIN_NEIGHBORS = 1  # a track counts as its own neighbour: LK corners (background) suffer parallax
SAMPLE_HALF = 2  # 5x5 window
MAX_COAST_MS = 3 * SLOT_MS
MAX_ON_MS = 5 * SLOT_MS  # a bulb is never ON longer than 4 slots; a light seen longer is steady
MIN_OFF_MS = 0.75 * SLOT_MS  # a shorter gap between detections is a dropout, not a blink
MERGE_AREA, MERGE_AXIS, MERGE_SHAPE_MIN_AREA = 3.0, 1.6, 8  # two bulbs in one blob: sampled intensity mixes their words
MERGE_K = 8  # area is compared with the median of this many nearest blobs: brightness varies across the tree


def read_frames(path: str | Path, max_side: int = 1080) -> Iterator[tuple[int, float, np.ndarray]]:
    """Frames downscaled so the shorter side is at most max_side."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise CalibrationError(f"cannot open video {path}")
    try:
        prev, i = -np.inf, 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC)
            if not np.isfinite(t) or t <= prev:
                raise CalibrationError(
                    f"bad timestamp {t} ms at frame {i} of {path}: re-export the video at constant frame rate")
            h, w = bgr.shape[:2]
            if min(h, w) > max_side:
                f = max_side / min(h, w)
                bgr = cv2.resize(bgr, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
            yield i, t, bgr
            prev, i = t, i + 1
    finally:
        cap.release()


def _background(gray):
    k = 2 * round(TOPHAT_PX * min(gray.shape) / 1080 / 2) + 1
    return cv2.morphologyEx(gray, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))


def detect_blobs(gray: np.ndarray) -> np.ndarray:
    return _detect_blobs(gray)[0]


def _detect_blobs(gray):
    """Blob centroids (K, 2) and merged flags (K,): area > MERGE_AREA x median of the MERGE_K nearest blobs,
    or axis ratio > MERGE_AXIS."""
    a = min(gray.shape) / 1080
    top = gray - _background(gray)  # top-hat; opening <= gray, so no underflow
    n, lab, stats, _ = cv2.connectedComponentsWithStats((top > MARGIN).astype(np.uint8))
    area = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.flatnonzero((area >= max(1, MIN_AREA * a * a)) & (area <= MAX_AREA * a * a))
    ys, xs = np.nonzero(lab)
    lab, wt = lab[ys, xs], top[ys, xs].astype(float)  # background-subtracted centroid
    sw = np.bincount(lab, wt, n)[keep]
    xy = np.stack([np.bincount(lab, wt * xs, n)[keep] / sw, np.bincount(lab, wt * ys, n)[keep] / sw], 1)
    # unweighted second moments of the blob pixels give its axis ratio
    m = np.bincount(lab, minlength=n)[keep].astype(float)
    mx, my = np.bincount(lab, xs, n)[keep] / m, np.bincount(lab, ys, n)[keep] / m
    cxx = np.bincount(lab, xs * xs.astype(float), n)[keep] / m - mx * mx
    cyy = np.bincount(lab, ys * ys.astype(float), n)[keep] / m - my * my
    cxy = np.bincount(lab, xs * ys.astype(float), n)[keep] / m - mx * my
    root = np.sqrt(((cxx - cyy) / 2) ** 2 + cxy ** 2)
    lmax, lmin = (cxx + cyy) / 2 + root, (cxx + cyy) / 2 - root
    ratio = np.sqrt(lmax / np.maximum(lmin, 1e-9))
    # a few pixels cannot show a shape: their minor-axis variance is ~0 and the ratio explodes
    shaped = m >= MERGE_SHAPE_MIN_AREA * a * a
    merged = shaped & (ratio > MERGE_AXIS)
    if len(m) > 1:
        k = min(MERGE_K, len(m) - 1)
        near = cKDTree(xy).query(xy, k + 1)[1][:, 1:]  # column 0 is the blob itself
        merged |= m > MERGE_AREA * np.median(m[near], axis=1)
    return xy, merged


@dataclass
class Track:
    frames: np.ndarray
    t_ms: np.ndarray
    xy: np.ndarray
    detected: np.ndarray
    intensity: np.ndarray  # NaN = discarded sample


@dataclass
class Scan:
    tracks: list[Track]
    frame_t_ms: np.ndarray
    keyframes: list[tuple[int, float, str]]
    image_size: tuple[int, int]
    merged_fraction: float  # of all detections; high = bulbs too close in the image, intensity samples lost


class _Live:
    def __init__(self, k, t, xy):
        self.frames, self.t, self.xy, self.det, self.inten = [], [], [], [], []
        self.t_det, self.n_det, self.vel = t, None, None
        self.add(k, t, xy, True)

    def add(self, k, t, xy, det):
        if det and (self.n_det is None or t - self.t_det >= MIN_OFF_MS):  # first detection or back from OFF
            self.on_since = t
        self.frames.append(k)
        self.t.append(t)
        self.xy.append(np.asarray(xy, float))
        self.det.append(det)
        if det:
            if self.n_det is not None:  # px per frame between the last two detections
                self.vel = (self.xy[-1] - self.xy[self.n_det - 1]) / (len(self.det) - self.n_det)
            self.t_det, self.n_det = t, len(self.det)

    def coasted(self):
        return len(self.det) - self.n_det

    def finish(self) -> Track:
        n = self.n_det  # drop the trailing coast
        return Track(np.array(self.frames[:n]), np.array(self.t[:n]), np.array(self.xy[:n]),
                     np.array(self.det[:n]), np.array(self.inten[:n], float))


def _near_pairs(a, b, r):
    """Pairs (i, j, |a_i - b_j|) with the distance within about r (scalar or per a); callers apply the exact test.

    A k-d tree instead of the full |a| x |b| distance matrix: noisy videos have thousands of blobs per frame."""
    if not len(a) or not len(b):
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    r = np.broadcast_to(np.asarray(r, float), len(a))
    near = cKDTree(b).query_ball_point(a, r * (1 + 1e-9))  # widened: the tree's distance may round differently
    i = np.repeat(np.arange(len(a)), [len(x) for x in near])
    j = np.concatenate([np.zeros(0, int), *near]).astype(int)
    return i, j, np.linalg.norm(a[i] - b[j], axis=1)


def _local_motion(pos, anchors, disp, radius):
    """Median displacement of anchors within radius of each position; NaN where fewer than MIN_NEIGHBORS."""
    out = np.full((len(pos), 2), np.nan)
    if len(anchors) >= MIN_NEIGHBORS and len(pos):
        i, j, d = _near_pairs(pos, anchors, radius)
        i, j = i[d < radius], j[d < radius]
        n = np.bincount(i, minlength=len(pos))
        rows = np.flatnonzero(n >= MIN_NEIGHBORS)
        keep = n[i] >= MIN_NEIGHBORS
        i, j = i[keep], j[keep]
        if len(rows):
            # NaN-padded rows of neighbour displacements, one row per position; i is sorted
            pad = np.full((len(pos), n.max(), 2), np.nan, disp.dtype)  # LK flow is float32: median in its dtype
            pad[i, np.arange(len(i)) - np.searchsorted(i, i)] = disp[j]
            out[rows] = np.nanmedian(pad[rows], axis=1)
    return out


def _lk_flow(prev, gray, s, pts):
    """LK flow of corners from prev to gray; corners carry over between frames and are re-found when few."""
    if pts is None or len(pts) < 100:
        pts = cv2.goodFeaturesToTrack(prev, 300, 0.01, 10 * s)
    if pts is None:
        return np.zeros((0, 2)), np.zeros((0, 2)), None
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None)
    ok = st.ravel() == 1
    return pts[ok, 0], (nxt - pts)[ok, 0], nxt[ok]


def _predict(live, prev_gray, gray, s, corners):
    """Predicted track positions, and the LK corners in gray if LK ran (else None)."""
    pos = np.array([tr.xy[-1] for tr in live]).reshape(-1, 2)
    # detections matched in both of the last two frames give local displacements. Not steady lights (lamps,
    # monitors): they sit at other depths, and in an all-OFF slot, as a coasting bulb's only anchors, they
    # drift it onto a neighbouring bulb. Lights seen only in that slot still anchor: requiring a blink first
    # disqualified too many young bulb tracks on a real video (tracks lasting a word 94 -> 64)
    moved = [tr for tr in live if len(tr.det) >= 2 and tr.det[-1] and tr.det[-2]
             and tr.t[-1] - tr.on_since <= MAX_ON_MS]
    anchors = np.array([tr.xy[-1] for tr in moved]).reshape(-1, 2)
    disp = np.array([tr.xy[-1] - tr.xy[-2] for tr in moved]).reshape(-1, 2)
    motion = _local_motion(pos, anchors, disp, NEIGHBOR_PX * s)
    lost, nxt = np.isnan(motion[:, 0]), None
    # no anchors (e.g. preamble slot 3, all OFF): background LK median can jump tracks onto neighbours
    vel = np.array([np.full(2, np.nan) if tr.vel is None else tr.vel for tr in live]).reshape(-1, 2)
    motion[lost] = vel[lost]
    lost = np.isnan(motion[:, 0])
    if lost.any() and prev_gray is not None:
        corners, flow, nxt = _lk_flow(prev_gray, gray, s, corners)
        motion[lost] = _local_motion(pos[lost], corners, flow, NEIGHBOR_PX * s)
        lost = np.isnan(motion[:, 0])
        if lost.any() and len(flow):
            motion[lost] = np.median(flow, axis=0)
    return pos + np.nan_to_num(motion), nxt


def _associate(pred, gates, dets):
    """Return (pairs, ended track indices). Ambiguous associations end tracks instead of guessing."""
    i, j, d = _near_pairs(pred, dets, gates)
    cost = d / gates[i]
    inside = cost <= 1
    i, j, cost = i[inside], j[inside], cost[inside]
    order = np.lexsort((cost, i))  # by track, cheapest detection first
    i, j, cost = i[order], j[order], cost[order]
    # a detection inside two gates ends both tracks
    ended = set(i[np.bincount(j, minlength=len(dets))[j] >= 2].tolist())
    first = np.diff(i, prepend=-1) != 0
    # a track whose two best detections are near-equal ends
    second = np.flatnonzero(~first & np.r_[False, first[:-1]])
    ended |= set(i[second][cost[second] <= 1.2 * cost[second - 1]].tolist())
    # no detection is left in two surviving gates, so the optimal assignment is each track's cheapest
    return [(a, b) for a, b in zip(i[first].tolist(), j[first].tolist()) if a not in ended], ended


def _sample(gray, xy, half):
    """Max of the (2 half + 1)^2 window around each xy (N, 2), clipped to the image; xy must lie in it."""
    pad = cv2.copyMakeBorder(gray, half, half, half, half, cv2.BORDER_CONSTANT, value=0)  # 0 never wins a max
    peak = cv2.dilate(pad, np.ones((2 * half + 1, 2 * half + 1), np.uint8))
    x, y = (np.rint(xy).astype(int) + half).T
    return peak[y, x].astype(float)


def _duration_ms(path):
    cap = cv2.VideoCapture(str(path))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not (n > 0 and fps > 0):
        raise CalibrationError(f"cannot open video {path} or read its frame count and rate")
    return n / fps * 1000


def _with_progress(frames, duration_ms):
    """Pass frames through, logging every 10% of the duration (from container metadata, so approximate)."""
    next_pct, t0 = 10, None
    for k, t, bgr in frames:
        t0 = t if t0 is None else t0
        if next_pct < 100 and 100 * (t - t0) >= next_pct * duration_ms:
            log.info("video scan %d%% (%d frames)", next_pct, k + 1)
            next_pct += 10
        yield k, t, bgr


def scan_video(path, keyframe_dir: Path, n_keyframes: int = 250, seed: int = 0) -> Scan:
    keyframe_dir = Path(keyframe_dir)
    keyframe_dir.mkdir(parents=True, exist_ok=True)
    duration = _duration_ms(path)
    win = duration / n_keyframes
    bounds = win * (np.arange(1, n_keyframes) + np.random.default_rng(seed).uniform(-0.3, 0.3, n_keyframes - 1))
    keyframes, best = [], None  # best = (sharpness, index, t, bgr) of the open window

    def close_window():
        _, k, t, bgr = best
        name = f"f{k:06d}.jpg"
        if not cv2.imwrite(str(keyframe_dir / name), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise CalibrationError(f"cannot write keyframe {keyframe_dir / name}")
        keyframes.append((k, t, name))

    live, done, frame_t, prev_gray, corners, w_idx, t0 = [], [], [], None, None, 0, None
    n_det = n_merged = 0
    for k, t, bgr in _with_progress(read_frames(path), duration):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        s = min(h, w) / 1080
        frame_t.append(t)
        t0 = t if t0 is None else t0

        while w_idx < len(bounds) and t - t0 >= bounds[w_idx]:
            if best is not None:
                close_window()
            best, w_idx = None, w_idx + 1
        # bulbs removed, so blink states do not lock keyframes to a slot phase
        sharp = cv2.meanStdDev(cv2.Laplacian(_background(gray), cv2.CV_64F))[1][0, 0] ** 2
        if best is None or sharp > best[0]:
            best = (sharp, k, t, bgr.copy())

        dets, merged = _detect_blobs(gray)
        n_det, n_merged = n_det + len(dets), n_merged + merged.sum()
        pred, corners = _predict(live, prev_gray, gray, s, corners)
        gates = np.array([(GATE_PX + GATE_GROWTH_PX * tr.coasted()) * s for tr in live])
        pairs, ended = _associate(pred, gates, dets)
        matched = dict(pairs)
        survivors, det_of = [], []  # det_of: this frame's detection index of each live track, -1 if coasting
        for i, tr in enumerate(live):
            x, y = pred[i]
            if i in matched:
                tr.add(k, t, dets[matched[i]], True)
            elif i in ended or t - tr.t_det > MAX_COAST_MS or not (0 <= x < w and 0 <= y < h):
                done.append(tr)
                continue
            else:
                tr.add(k, t, pred[i], False)
            survivors.append(tr)
            det_of.append(matched.get(i, -1))
        used = set(matched.values())
        # a bulb back ON just outside a coasting gate would spawn a twin track and end both as ambiguous
        coast = [tr for tr in survivors if not tr.det[-1]]
        if coast:
            cxy = np.array([tr.xy[-1] for tr in coast])
            cgate = np.array([(GATE_PX + GATE_GROWTH_PX * tr.coasted()) * s for tr in coast])
            ci, cj, cd = _near_pairs(cxy, dets, 2 * cgate)
            used |= set(cj[cd < 2 * cgate[ci]].tolist())
        new = [j for j in range(len(dets)) if j not in used]
        live = survivors + [_Live(k, t, dets[j]) for j in new]
        det_of = np.array(det_of + new, int)

        half = max(1, round(SAMPLE_HALF * s))
        xy = np.array([tr.xy[-1] for tr in live]).reshape(-1, 2)
        inten = _sample(gray, xy, half)
        erased = np.zeros(len(live), bool)
        # a merged blob is still used for position, but its intensity is an erasure
        on = det_of >= 0
        # by centroid, as before: distinct blobs (a ring around a dot) can share one
        if merged.any() and on.any():
            erased[on] = cKDTree(dets[merged]).query(dets[det_of[on]])[0] == 0  # 0 only for equal coordinates
        # a coasted window holding another track's detection would sample that bulb instead
        if len(dets) and (~on).any():
            erased[~on] = cKDTree(dets).query(xy[~on], p=np.inf)[0] <= half + 0.5
        inten[erased] = np.nan
        for tr, v in zip(live, inten.tolist()):
            tr.inten.append(v)
        prev_gray = gray

    if t0 is None:
        raise CalibrationError(f"no frames in video {path}")
    if best is not None:
        close_window()
    return Scan([tr.finish() for tr in done + live], np.array(frame_t), keyframes, (w, h),
                float(n_merged / max(n_det, 1)))


@dataclass
class Clock:
    period_ms: float
    t0_ms: float  # start of some word's slot 0

    def slot_of(self, t_ms) -> np.ndarray:
        return np.floor((np.asarray(t_ms) - self.t0_ms) / self.period_ms).astype(int)

    def slot_frac(self, t_ms) -> np.ndarray:
        rel = (np.asarray(t_ms) - self.t0_ms) / self.period_ms
        return rel - np.floor(rel)


def track_levels(intensity: np.ndarray) -> tuple[float, float, float]:
    """(off, on, contrast) by two-class Otsu; contrast = (on - off) / pooled within-class std."""
    v = np.sort(intensity[np.isfinite(intensity)])
    if len(v) < 2 or v[0] == v[-1]:
        m = float(v.mean()) if len(v) else np.nan
        return m, m, 0.0
    n, k = len(v), np.arange(1, len(v))
    c1, c2 = np.cumsum(v)[:-1], np.cumsum(v * v)[:-1]
    m0, m1 = c1 / k, (v.sum() - c1) / (n - k)
    i = np.argmax(k * (n - k) * (m1 - m0) ** 2)
    ss = (c2[i] - c1[i] ** 2 / k[i]) + ((v * v).sum() - c2[i]) - (v.sum() - c1[i]) ** 2 / (n - k[i])
    noise = np.sqrt(max(ss, 0) / n)
    return float(m0[i]), float(m1[i]), float((m1[i] - m0[i]) / noise) if noise > 0 else np.inf


def _phase_scores(t, on_frac, period):
    """Preamble agreement for each word phase on a ~1 ms grid; phase j puts slot 0 at j * word / nb."""
    word = WORD_SLOTS * period
    nb = int(round(word))
    b = np.minimum((np.mod(t, word) / word * nb).astype(int), nb - 1)
    S = np.concatenate([[0], np.cumsum(np.tile(np.bincount(b, on_frac, nb), 2))])
    N = np.concatenate([[0], np.cumsum(np.tile(np.bincount(b, minlength=nb), 2))])
    j, e3, e4 = np.arange(nb), round(3 * nb / WORD_SLOTS), round(4 * nb / WORD_SLOTS)
    err = (N[j + e3] - N[j]) - (S[j + e3] - S[j]) + (S[j + e4] - S[j + e3])  # template 1 1 1 0
    tot = N[j + e4] - N[j]
    return 1 - err / np.maximum(tot, 1)


def _plateau_center(sc, i, cyclic):
    """Fractional index of the middle of the run of scores equal to sc[i] (the maximum) around i."""
    n, top = len(sc), sc[i] - 1e-9
    lo = hi = 0
    while lo < n - 1 and (cyclic or i - lo > 0) and sc[(i - lo - 1) % n] >= top:
        lo += 1
    while hi < n - 1 and (cyclic or i + hi < n - 1) and sc[(i + hi + 1) % n] >= top:
        hi += 1
    return i + (hi - lo) / 2


def fit_clock(tracks: list[Track], min_contrast: float = 6.0) -> Clock:
    fr, ts, on = [], [], []
    for tr in tracks:
        off, hi, contrast = track_levels(tr.intensity)
        ok = np.isfinite(tr.intensity)
        if contrast >= min_contrast:
            fr.append(tr.frames[ok])
            ts.append(tr.t_ms[ok])
            on.append(tr.intensity[ok] > (off + hi) / 2)
    if not fr:
        raise CalibrationError("clock not found: no track blinks clearly; check focus and exposure")
    fr = np.concatenate(fr)
    cnt = np.bincount(fr)
    has = cnt > 0
    t = (np.bincount(fr, np.concatenate(ts)) / np.maximum(cnt, 1))[has]
    on_frac = (np.bincount(fr, np.concatenate(on).astype(float)) / np.maximum(cnt, 1))[has]

    tc = (t[0] + t[-1]) / 2  # phase referenced mid-video, so period and phase errors decouple
    t = t - tc

    def best(p):
        return _phase_scores(t, on_frac, p).max()

    periods = SLOT_MS * (1 + 0.001 * np.arange(-30, 31))
    p = periods[np.argmax([best(p) for p in periods])]
    p = minimize_scalar(lambda q: -best(q), bounds=(p - 0.001 * SLOT_MS, p + 0.001 * SLOT_MS),
                        method="bounded", options={"xatol": 1e-5}).x
    # few words or commensurate frame rates leave a plateau of equal scores: take its middle
    grid = p + 0.005 * np.arange(-120, 121)
    p = np.interp(_plateau_center(np.array([best(q) for q in grid]), 120, cyclic=False),
                  np.arange(len(grid)), grid)
    sc = _phase_scores(t, on_frac, p)
    nb, i = len(sc), int(np.argmax(sc))
    center = _plateau_center(sc, i, cyclic=True)
    d = np.abs(np.arange(nb) - center) % nb
    runner = sc[np.minimum(d, nb - d) >= 2 * nb / WORD_SLOTS].max()
    word = WORD_SLOTS * p
    t0 = tc + (center + 0.5) * word / nb
    n_words = np.floor((t[-1] + tc - t0) / word) - np.ceil((t[0] + tc - t0) / word)
    if n_words < 3:
        raise CalibrationError(f"clock not found: video covers {max(n_words, 0):.0f} complete blink words, "
                               "need at least 3; record longer")
    if sc[i] - runner < 0.2:
        raise CalibrationError(f"clock not found: preamble score {sc[i]:.2f} vs {runner:.2f} at another phase; "
                               "check that the tree runs the calibration sketch")
    return Clock(float(p), float(t0))


def decode_track(track: Track, clock: Clock) -> list[tuple[int, int | None]]:
    """Decode every 24-slot window fully inside the track, stepped by 24 from its first complete slot."""
    slot, frac = clock.slot_of(track.t_ms), clock.slot_frac(track.t_ms)
    first = int(np.ceil((track.t_ms[0] - clock.t0_ms) / clock.period_ms))
    last = int(np.floor((track.t_ms[-1] - clock.t0_ms) / clock.period_ms)) - 1
    ok = (frac >= 0.25) & (frac < 0.75) & np.isfinite(track.intensity)
    s_ok, v_ok = slot[ok], track.intensity[ok]
    out = []
    for s0 in range(first, last - WORD_SLOTS + 2, WORD_SLOTS):
        edges = np.searchsorted(s_ok, np.arange(s0, s0 + WORD_SLOTS + 1))
        word = np.empty(WORD_SLOTS)
        # a bulb's word repeats, so rotating by the clock phase puts the preamble first
        word[(s0 + np.arange(WORD_SLOTS)) % WORD_SLOTS] = [
            np.median(v_ok[a:b]) if b > a else np.nan for a, b in zip(edges[:-1], edges[1:])]
        if np.isnan(word).any():
            out.append((s0, None))
            continue
        out.append((s0, decode(word > (word[:3].mean() + word[3]) / 2)))
    return out


@dataclass
class DecodedTrack:
    track: Track
    bulb_id: int
    t0_ms: float
    t1_ms: float
    n_words: int


def assign_ids(tracks: list[Track], clock: Clock, num_bulbs: int, min_contrast: float = 6.0) -> list[DecodedTrack]:
    out = []
    for tr in tracks:
        if track_levels(tr.intensity)[2] < min_contrast:
            continue
        valid = [(s, i) for s, i in decode_track(tr, clock) if i is not None]
        ids = {i for _, i in valid}
        if len(ids) != 1 or (bulb := ids.pop()) >= num_bulbs:
            continue
        t0 = clock.t0_ms + valid[0][0] * clock.period_ms - 3 * SLOT_MS
        t1 = clock.t0_ms + (valid[-1][0] + WORD_SLOTS) * clock.period_ms + 3 * SLOT_MS
        out.append(DecodedTrack(tr, bulb, t0, t1, len(valid)))
    return out
