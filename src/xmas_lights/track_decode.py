"""Single streaming video pass: frames, bulb blob tracks with intensity samples, and keyframes."""
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations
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
# bulb detection: the video is exposed so bulb cores do not clip, so each bulb keeps its own hue. Pixels of a
# code colour (green = 1, red = 0), saturated and bright enough, closed, as blobs; OpenCV HSV (H 0..180). From
# labelled pixels of tree_calib_450.mp4 (decoded ID + clock give each bulb's colour): green cores H 83-92, red
# 2-17, 95% of both V >= 113; warm room light and white glints are reddish but pale (S < 60).
# shortcut: thresholds fit that one video's exposure and white balance; a clipped white core fails MIN_SAT
# (its coloured rim still passes, centred on it); recalibrate them from labelled pixels for other recordings
GREEN_HUE = (40, 100)  # pure green is 60; these LEDs read cyan-green (B about as high as G); 40-70 is empty on that video
RED_HUE = (20, 170)  # red is H <= 20 or H >= 170 (hue wraps)
MIN_SAT, MIN_VAL = 60, 80
CLOSE_PX = 2  # closing disk radius: a needle across a bulb leaves one blob, not two
MIN_BLOB_PX = 12  # blob area: smaller ones are lit needle tips and glints (real bulbs >= 60)
# a green and a red blob that touch (within TOUCH_PX) are two bulbs on top of each other: a track there could
# read either colour. Side by side with a dark gap (10-15 px apart on the real video), both are kept
TOUCH_PX = 2
# a blob with two V peaks at least PEAK_SEP_PX apart and a dip between them below VALLEY x the lower peak is two
# touching bulbs of one colour (merged). A smeared or side-on bulb has no such dip: 3-5% of blobs on the real video
PEAK_SEP_PX, VALLEY = 4, 0.6
MAX_PEAKS = 8  # more peaks than this is a lit surface, not one bulb: merged without the pairwise test
NEIGHBOR_PX = 80
GATE_PX, GATE_GROWTH_PX = 6, 2  # gate radius, plus this per coasted frame
# a detection in two gates goes to the track whose cost (distance / gate) is at most WIN_RATIO x the other's;
# a coasting track's cost is raised by COAST_PENALTY, so a detected neighbour keeps its bulb. Only near-ties end both
WIN_RATIO, COAST_PENALTY = 0.5, 0.5
# this frame's motion: track-detection pairs within this of the prediction, each the other's nearest
REPREDICT_PX = 12
# a missing data slot is filled from its Manchester partner only if the partner is at least this fraction of the
# way from the threshold to its colour's preamble level: two overlapping bulbs blend near the threshold
FILL_MARGIN = 0.5
MIN_NEIGHBORS = 1  # a track counts as its own neighbour: LK corners (background) suffer parallax
MAX_COAST_MS = 3 * SLOT_MS
# a 100 ms slot needs a few frames in its middle half; faster videos only cost scan time (118 fps: 2x)
MAX_SCAN_FPS = 60


def read_frames(path: str | Path, max_side: int = 1080,
                max_fps: float | None = None) -> Iterator[tuple[int, float, np.ndarray]]:
    """Frames downscaled so the shorter side is at most max_side. Above max_fps only every
    ceil(fps / max_fps)-th frame is read (by the container's frame rate); indices count the frames yielded."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise CalibrationError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = int(np.ceil(fps / max_fps)) if max_fps and fps > max_fps else 1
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
            for _ in range(step - 1):  # grab without converting: the skipped frames are never looked at
                if not cap.grab():
                    break
    finally:
        cap.release()


def _background(gray):
    k = 2 * round(TOPHAT_PX * min(gray.shape) / 1080 / 2) + 1
    return cv2.morphologyEx(gray, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))


def detect_blobs(bgr: np.ndarray) -> np.ndarray:
    return _detect_blobs(bgr)[0]


def _detect_blobs(bgr):
    """Bulb centroids (K, 2), merged flags (K,) and colour values c (K,) in [-1, 1], green > 0, from a BGR frame.

    Each code colour's mask (hue, saturation, value) is closed and split into blobs; a blob's position is its
    V-weighted centroid and its colour (sum G - sum R) / (sum G + sum R) over its pixels. The colours are kept
    apart, so a green and a red neighbour never fuse; a green and a red blob that touch are both merged.
    Two bulbs of one colour that touch are one blob: decoding's single-ID check and triangulation's
    ambiguity check guard against those mixed words."""
    a = min(bgr.shape[:2]) / 1080
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, val = hsv[..., 0], hsv[..., 2]
    lit = (hsv[..., 1] >= MIN_SAT) & (val >= MIN_VAL)
    r = max(1, round(CLOSE_PX * a))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    vb = cv2.GaussianBlur(val, (0, 0), max(0.5, a)).astype(float)
    pr = max(1, round(2 * a))
    is_peak = (vb == cv2.dilate(vb, np.ones((2 * pr + 1, 2 * pr + 1), np.uint8))) & (vb >= MIN_VAL)
    xy, colour, two, blobs = [], [], [], []
    for mask in (lit & (hue >= GREEN_HUE[0]) & (hue <= GREEN_HUE[1]), lit & ((hue <= RED_HUE[0]) | (hue >= RED_HUE[1]))):
        closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, disk)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        ys, xs = np.nonzero(lab)
        k = lab[ys, xs]
        w = val[ys, xs] + 1.0
        g, rd = bgr[ys, xs, 1].astype(float), bgr[ys, xs, 2].astype(float)
        sw, sg, sr = np.bincount(k, w, n), np.bincount(k, g, n), np.bincount(k, rd, n)
        keep = stats[:, cv2.CC_STAT_AREA] >= MIN_BLOB_PX * a * a
        keep[0] = False  # the background
        xy.append(np.c_[np.bincount(k, w * xs, n), np.bincount(k, w * ys, n)][keep] / sw[keep, None])
        colour.append((sg - sr)[keep] / np.maximum(sg + sr, 1)[keep])
        two.append(_two_peaks(vb, lab, n, is_peak & (closed > 0), PEAK_SEP_PX * a)[keep])
        blobs.append((keep[lab].astype(np.uint8), lab, keep))  # rejected specks do not touch anything
    t = max(1, round(TOUCH_PX * a))
    near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * t + 1, 2 * t + 1))
    touch = []
    for (_, lab, keep), (other, _, _) in zip(blobs, blobs[::-1]):
        hit = np.zeros(len(keep), bool)
        hit[np.unique(lab[cv2.dilate(other, near) > 0])] = True
        touch.append(hit[keep])
    merged = np.concatenate(touch) | np.concatenate(two)
    return np.concatenate(xy), merged, np.concatenate(colour)


def _two_peaks(vb, lab, n, peaks, sep):
    """Per blob label (n,): two of its peaks (plateaus count once) at least sep apart with a dip on the line between
    them below VALLEY x the lower one."""
    out = np.zeros(n, bool)
    m, _, _, pc = cv2.connectedComponentsWithStats(peaks.astype(np.uint8))
    pc = pc[1:]
    ij = np.rint(pc).astype(int)
    owner = lab[ij[:, 1], ij[:, 0]]
    s = np.linspace(0, 1, 16)[:, None]
    count = np.bincount(owner, minlength=n)
    out[count > MAX_PEAKS] = True
    for b in np.flatnonzero((count >= 2) & (count <= MAX_PEAKS)):
        p, v = pc[owner == b], vb[ij[owner == b, 1], ij[owner == b, 0]]
        for i, j in combinations(range(len(p)), 2):
            if np.linalg.norm(p[i] - p[j]) >= sep:
                line = np.rint(p[i] + s * (p[j] - p[i])).astype(int)
                if vb[line[:, 1], line[:, 0]].min() < VALLEY * min(v[i], v[j]):
                    out[b] = True
                    break
    return out


@dataclass
class Track:
    frames: np.ndarray
    t_ms: np.ndarray
    xy: np.ndarray
    detected: np.ndarray
    intensity: np.ndarray  # colour value c in [-1, 1] (green > 0, red < 0); NaN = coasting or unreadable
    merged: np.ndarray  # bool: the detection was a merged blob, its centroid between two bulbs


@dataclass
class Scan:
    tracks: list[Track]
    frame_t_ms: np.ndarray
    keyframes: list[tuple[int, float, str]]
    image_size: tuple[int, int]
    merged_fraction: float  # of all detections; high = bulbs too close in the image, intensity samples lost


class _Live:
    def __init__(self, k, t, xy):
        self.frames, self.t, self.xy, self.det, self.inten, self.merged = [], [], [], [], [], []
        self.t_det, self.n_det, self.vel = t, None, None
        self.add(k, t, xy, True)

    def add(self, k, t, xy, det):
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
                     np.array(self.det[:n]), np.array(self.inten[:n], float), np.array(self.merged[:n], bool))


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
    # detections matched in both of the last two frames give local displacements. Bulbs are always lit, so
    # nearby bulbs anchor a track that coasts (blur, occlusion, a colour switch mid-exposure); a steady lamp
    # at another depth is one anchor among many
    moved = [tr for tr in live if len(tr.det) >= 2 and tr.det[-1] and tr.det[-2]]
    anchors = np.array([tr.xy[-1] for tr in moved]).reshape(-1, 2)
    disp = np.array([tr.xy[-1] - tr.xy[-2] for tr in moved]).reshape(-1, 2)
    motion = _local_motion(pos, anchors, disp, NEIGHBOR_PX * s)
    lost, nxt = np.isnan(motion[:, 0]), None
    # no anchors (e.g. every bulb nearby yellow at a colour switch): background LK median can jump tracks onto neighbours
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


def _repredict(live, pred, dets, s):
    """Predictions moved by this frame's motion. Handheld shake changes the motion between frames, so last
    frame's misses by several px: pairs of a track detected last frame and a detection within REPREDICT_PX of
    its prediction, each the other's nearest, measure the motion now, and the local median moves every track."""
    if len(live) < 3 or len(dets) < 3:
        return pred
    d, j = cKDTree(dets).query(pred)
    back = cKDTree(pred).query(dets)[1]
    last = np.array([tr.xy[-1] for tr in live])
    ok = (d < REPREDICT_PX * s) & (back[j] == np.arange(len(live))) & np.array([tr.det[-1] for tr in live])
    if ok.sum() < 3:  # too few to trust: one wrong pair would move a whole neighbourhood
        return pred
    motion = _local_motion(last, last[ok], dets[j[ok]] - last[ok], NEIGHBOR_PX * s)
    good = np.isfinite(motion[:, 0])
    out = pred.copy()
    out[good] = last[good] + motion[good]
    return out


def _associate(pred, gates, dets, coasting):
    """Return (pairs, ended track indices). A detection in several gates goes to a clear winner (WIN_RATIO,
    COAST_PENALTY); ambiguous associations end tracks instead of guessing."""
    i, j, d = _near_pairs(pred, dets, gates)
    cost = d / gates[i]
    inside = cost <= 1
    i, j, cost = i[inside], j[inside], cost[inside]
    shared = np.bincount(j, minlength=len(dets))[j] >= 2
    if shared.any():  # the losers lose only this detection, and may still take their own
        lose = np.zeros(len(i), bool)
        for b in np.unique(j[shared]):
            idx = np.flatnonzero(j == b)
            c = cost[idx] + COAST_PENALTY * coasting[i[idx]]
            o = np.argsort(c, kind="stable")
            if c[o[0]] <= WIN_RATIO * c[o[1]]:
                lose[idx[o[1:]]] = True
        i, j, cost = i[~lose], j[~lose], cost[~lose]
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
    for k, t, bgr in _with_progress(read_frames(path, max_fps=MAX_SCAN_FPS), duration):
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

        dets, merged, colour = _detect_blobs(bgr)
        n_det, n_merged = n_det + len(dets), n_merged + merged.sum()
        pred, corners = _predict(live, prev_gray, gray, s, corners)
        pred = _repredict(live, pred, dets, s)
        gates = np.array([(GATE_PX + GATE_GROWTH_PX * tr.coasted()) * s for tr in live])
        pairs, ended = _associate(pred, gates, dets, np.array([not tr.det[-1] for tr in live], bool))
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

        # colour of detected tracks only: with no dark state, a value at a coasting track's predicted
        # position could only come from the wrong place (missing is better than wrong)
        on = det_of >= 0
        inten = np.full(len(live), np.nan)
        is_merged = np.zeros(len(live), bool)
        if on.any():
            inten[on] = colour[det_of[on]]
            is_merged[on] = merged[det_of[on]]
        inten[is_merged] = np.nan  # a merged blob is still used for position, but its colour mixes two bulbs
        for tr, v, m in zip(live, inten.tolist(), is_merged.tolist()):
            tr.inten.append(v)
            tr.merged.append(m)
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


def _word_normalise(t_ms: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(v - m) / s, with m and s the mean and std of the finite samples within half a word of each sample.

    Every Manchester word has exactly 13 green slots of 24 (3 preamble + one per bit), so a whole-word window
    holds the same mix at any phase: m and s follow only slow drift (distance, exposure, white balance),
    which whole-track contrast would count as noise. NaN where the window holds < 2 samples or no spread."""
    ok = np.isfinite(v)
    tf, vf = t_ms[ok], v[ok]
    half = WORD_SLOTS * SLOT_MS / 2
    lo, hi = np.searchsorted(tf, t_ms - half, "left"), np.searchsorted(tf, t_ms + half, "right")
    c1, c2 = np.r_[0, np.cumsum(vf)], np.r_[0, np.cumsum(vf * vf)]
    n = hi - lo
    with np.errstate(invalid="ignore", divide="ignore"):
        m = (c1[hi] - c1[lo]) / n
        sd = np.sqrt(np.maximum((c2[hi] - c2[lo]) / n - m * m, 0))
        return np.where((n >= 2) & (sd > 1e-9), (v - m) / sd, np.nan)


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
        v = _word_normalise(tr.t_ms, tr.intensity)
        off, hi, contrast = track_levels(v)
        ok = np.isfinite(v)
        if contrast >= min_contrast:
            fr.append(tr.frames[ok])
            ts.append(tr.t_ms[ok])
            on.append(v[ok] > (off + hi) / 2)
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
        out.append((s0, _decode_with_gaps(word)))
    return out


def _decode_with_gaps(word: np.ndarray) -> int | None:
    """decode() of a word of slot values (24,), NaN = no sample in that slot (the bulb was not detected for
    ~50 ms). A missing preamble slot takes its known value; a missing data slot is the complement of its
    Manchester partner, if that partner is clear (FILL_MARGIN). None if both slots of a bit are missing, the
    partner is unclear, or the threshold has no reference (slot 3, or all of slots 0-2)."""
    green = word[:3][np.isfinite(word[:3])]
    if not len(green) or np.isnan(word[3]):
        return None
    thr, half = (green.mean() + word[3]) / 2, (green.mean() - word[3]) / 2
    bits = word > thr
    gap = np.isnan(word)
    bits[:3][gap[:3]] = True
    data = np.flatnonzero(gap[4:]) + 4
    partner = data ^ 1  # data slots pair as (4, 5), (6, 7), ...
    if gap[partner].any() or (np.abs(word[partner] - thr) < FILL_MARGIN * abs(half)).any():
        return None
    bits[data] = ~bits[partner]
    return decode(bits)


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
        if track_levels(_word_normalise(tr.t_ms, tr.intensity))[2] < min_contrast:
            continue
        valid = [(s, i) for s, i in decode_track(tr, clock) if i is not None]
        ids = {i for _, i in valid}
        if len(ids) != 1 or (bulb := ids.pop()) >= num_bulbs:
            continue
        t0 = clock.t0_ms + valid[0][0] * clock.period_ms - 3 * SLOT_MS
        t1 = clock.t0_ms + (valid[-1][0] + WORD_SLOTS) * clock.period_ms + 3 * SLOT_MS
        out.append(DecodedTrack(tr, bulb, t0, t1, len(valid)))
    return out
