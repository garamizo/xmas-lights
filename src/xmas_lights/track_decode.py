"""Single streaming video pass: frames, bulb blob tracks with intensity samples, and keyframes."""
import functools
import logging
import warnings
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
# bulb detection: local maxima of the lightly blurred max(R, G) (a green bulb peaks in G, a red one in R),
# then a colour test, then suppression
PEAK_R_PX = 2  # local-maximum radius: small, so a brighter neutral peak can only hide a bulb closer than this
PEAK_MARGIN = 40  # max(R, G) levels above the top-hat background
PEAK_FLOOR = 40  # max(R, G) level, absolute minimum
# Bulb-lit needles take the bulbs' colour too: only brightness separates them, and gray more than one
# channel (a bulb's core is white, a needle only coloured). Per colour class, keep peaks whose blurred gray
# is within FLOOR_FRAC of that class's brightest peaks (their FLOOR_PCTL percentile after dropping the
# FLOOR_SKIP brightest, so a few steady lights of bulb colour, e.g. red standby LEDs, do not raise it); per
# frame, so it needs no history. Per class: a red bulb is dimmer on gray than a green one. Colour-passing
# peaks only: a bright lamp must not raise it. A class with at most FLOOR_SKIP peaks gets no floor.
FLOOR_FRAC, FLOOR_PCTL, FLOOR_SKIP = 0.7, 99, 4
NMS_PX = 16  # one detection per bulb: a lit cap tip or split saturated plateau is a weaker peak nearby
VALLEY = 0.75  # ...joined to the bulb without a real dip: cap tip 0.85, separate bulbs 6-12 px apart 0.4-0.6
# The calibration sketch lights bulbs green (bit 1, LED_GREEN) or red (bit 0, LED_RED): on camera the core
# saturates to white but the glow ring around it keeps the bulb's colour; wall, lamps and screens are
# neutral or warm, and warm light (G close to R) fails both tests.
RING_PX = (3, 7)
COLOUR_MIN = 20  # green: mean G - mean R over the ring
# red: (mean R - mean max(G, B)) / mean R over the ring, a ratio so a bright warm lamp does not pass by
# being bright
RED_MIN = 0.35  # provisional: replaced from the test_strips clip (plan Task 8)
SATURATED = 250  # blurred max(R, G) at the peak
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
MIN_RING_LIGHT = 40  # ring mean G + R below this: too dark to read a colour. provisional: replaced from the test_strips clip (plan Task 8)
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


@functools.lru_cache(maxsize=16)
def _ring(a):
    """Ring offsets (dy, dx) and their quadrant 0..3 (diagonal boundaries: same quadrants in portrait)."""
    lo, hi = RING_PX[0] * a, RING_PX[1] * a
    n = int(np.ceil(hi))
    dy, dx = np.mgrid[-n:n + 1, -n:n + 1]
    r = np.hypot(dx, dy)
    keep = (r >= lo) & (r <= hi)
    dy, dx = dy[keep], dx[keep]
    quad = np.where(np.abs(dx) > np.abs(dy), np.where(dx > 0, 0, 2), np.where(dy > 0, 1, 3))
    quad[np.abs(dx) == np.abs(dy)] = -1  # diagonals belong to no quadrant, so transposing keeps quadrants whole
    return dy, dx, quad


def _ring_gather(img, xy, a):
    """Ring pixels of img (H, W) or (H, W, C) around each (x, y) at scale a, as float32 (K, M[, C]); pixels off
    the image are 0 and marked False in inside (K, M); quad (M,) as in _ring. Only the ring pixels are read:
    whole-frame float planes for a few hundred points were most of the scan time."""
    h, w = img.shape[:2]
    dy, dx, quad = _ring(a)
    x, y = np.rint(xy[:, 0]).astype(int)[:, None] + dx, np.rint(xy[:, 1]).astype(int)[:, None] + dy
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    v = img[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)].astype(np.float32)
    v[~inside] = 0  # off-image pixels do not vote
    return v, inside, quad


def _quad_mean(v, inside, quad):
    """(K, 4) mean of gathered ring values v (K, M) per quadrant; NaN for a quadrant with no pixel in the image."""
    # sums per quadrant, not a matrix product: BLAS threads would compete with OpenCV's for the whole scan
    s = np.stack([v[:, quad == q].sum(1) for q in range(4)], 1)  # diagonals (-1) in no quadrant
    n = np.stack([inside[:, quad == q].sum(1) for q in range(4)], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / n


def _ring_quads(plane, xy, a):
    """(K, 4) mean of plane (H, W) over each ring quadrant around each (x, y) at scale a, counting pixels in
    the image; NaN for a quadrant with no pixel in the image."""
    return _quad_mean(*_ring_gather(plane, xy, a))


def _second_least(q):
    """The second-least quadrant: one quadrant may be spoiled (a bright neutral neighbour clips it); the
    least when only one is in the image. A bulb glows all around; a neutral peak with a bulb on one side
    has its colour on that side only."""
    q = np.sort(q, 1)  # NaN last
    return np.where(np.isfinite(q[:, 1]), q[:, 1], q[:, 0])


def _scores(bgr, xy, a):
    v, inside, quad = _ring_gather(bgr, xy, a)
    b, g, r = v[..., 0], v[..., 1], v[..., 2]
    green = _second_least(_quad_mean(g - r, inside, quad))  # G - R ignores neutral light behind the glow
    qr = _quad_mean(r, inside, quad)
    with np.errstate(invalid="ignore", divide="ignore"):
        red = np.where(qr > 0, _quad_mean(r - np.maximum(g, b), inside, quad) / qr,
                       np.where(np.isnan(qr), np.nan, 0.0))
    return green, _second_least(red)


def _colour_scores(bgr, xy, a, val):
    """(green, red, scale) per point: the colour scores of the ring at a x scale. Scale 1; a saturated peak
    (val >= SATURATED) that passes neither test retries at 2 then 4: a close-up bulb's white core can fill
    the ring. Shared by the detector and the colour sampler, so a close-up bulb that is found is also read."""
    green, red = _scores(bgr, xy, a) if len(xy) else (np.zeros(0), np.zeros(0))
    scale = np.ones(len(xy), int)
    for k in (2, 4):
        redo = (scale == 1) & ~((green >= COLOUR_MIN) | (red >= RED_MIN)) & (val >= SATURATED)
        if redo.any():
            g2, r2 = _scores(bgr, xy[redo], k * a)
            ok = (g2 >= COLOUR_MIN) | (r2 >= RED_MIN)
            idx = np.flatnonzero(redo)[ok]
            green[idx], red[idx], scale[idx] = g2[ok], r2[ok], k
    return green, red, scale


def _same_object(g, p, q):
    """No real dip between two peaks: the line between them stays above VALLEY x the weaker one.
    A lit cap tip joins its bulb through the diffuser glow; two separate bulbs have a darker gap."""
    n = int(np.ceil(np.hypot(*(q - p)))) + 1
    x, y = np.rint(np.linspace(p, q, n)).astype(int).T
    line = g[y, x].astype(float)
    return line.min() >= VALLEY * min(line[0], line[-1])


def _suppress(xy, key, radius, g):
    """Highest key first; drop a peak that is the same object as a kept one within radius (_same_object).
    Equal-key peaks of one object become one detection at their mean, so the result does not depend on
    scan order. key: (K, 2) sort columns, most significant first. Returns the detections (N, 2) and, for each,
    the index of one peak of its group (the lowest), so per-peak values can follow the detection."""
    tree, kept, out, first = cKDTree(xy), np.zeros(len(xy), bool), [], []
    levels, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    same = lambda i, k: _same_object(g, xy[i], xy[k])
    for lv in range(len(levels) - 1, -1, -1):
        level = np.flatnonzero(inv == lv)
        level = [i for i in level if not any(kept[k] and same(i, k) for k in tree.query_ball_point(xy[i], radius))]
        while level:  # clusters of equal peaks of one object
            group, todo = {level[0]}, [level[0]]
            while todo:
                j = todo.pop()
                for k in tree.query_ball_point(xy[j], radius):
                    if k in level and k not in group and same(j, k):
                        group.add(k)
                        todo.append(k)
            out.append(xy[sorted(group)].mean(0))
            first.append(min(group))
            kept[list(group)] = True
            level = [i for i in level if i not in group]
    return np.array(out).reshape(-1, 2), np.array(first, int)


def _refine(top, xy, a):
    """Sub-pixel positions: the top-hat-weighted centroid of each peak's whole core (pixels connected to it
    with top-hat >= half its own) within NMS_PX. The whole core, not a window around the peak: the brightest
    pixel wanders over a clipped or streaked core, so a small window jitters with it. Another kept peak in
    the same core owns the pixels nearer to it, so two peaks never collapse onto one position. A brighter
    light touching the bulb is part of its core and pulls it: that looks the same as a white clipped core
    beside a bulb-lit leaf, which is far more common, and cutting it out brings the jitter back."""
    h, w = top.shape
    half = max(1, round(NMS_PX * a))
    pts = np.array(xy, float).reshape(-1, 2)
    fine = pts.copy()
    for i, (x, y) in enumerate(np.rint(pts).astype(int)):
        y0, x0 = max(y - half, 0), max(x - half, 0)
        win = top[y0:min(y + half + 1, h), x0:min(x + half + 1, w)].astype(float)
        thr = max(1, top[y, x] / 2)
        lab = cv2.connectedComponents((win >= thr).astype(np.uint8))[1]
        c = lab[y - y0, x - x0]
        if c == 0:
            continue
        core = lab == c
        others = pts[(np.abs(pts - (x, y)).max(1) <= 2 * half) & (np.arange(len(pts)) != i)]
        if len(others):
            gy, gx = np.mgrid[y0:y0 + win.shape[0], x0:x0 + win.shape[1]]
            mine = (gx - x) ** 2 + (gy - y) ** 2
            for q in others:
                core &= mine <= (gx - q[0]) ** 2 + (gy - q[1]) ** 2
        ys, xs = np.nonzero(core)
        wt = win[ys, xs] - thr + 1
        fine[i] = (wt @ (xs + x0)) / wt.sum(), (wt @ (ys + y0)) / wt.sum()
    return fine


def _detect_blobs(bgr):
    """Bulb centroids (K, 2), merged flags (K,) and colour values (K,) (see _colour_sample) from a BGR frame. Merged is always False for now: real
    single-bulb cores are elongated and uneven, so no single-frame shape rule told overlapping bulbs apart
    without flagging good ones; decoding's single-ID check and triangulation's ambiguity check guard
    against mixed words instead."""
    h, w = bgr.shape[:2]
    a = min(h, w) / 1080
    # the bulbs' own channel: a dim bulb beside a brighter neutral light is still a maximum in it, not in gray
    g = cv2.GaussianBlur(np.maximum(bgr[..., 1], bgr[..., 2]), (0, 0), max(0.5, a))  # a split saturated plateau has several
    top = g - _background(g)  # top-hat; opening <= g, so no underflow
    r = max(1, round(PEAK_R_PX * a))
    cand = (g == cv2.dilate(g, np.ones((2 * r + 1, 2 * r + 1), np.uint8))) & (top >= PEAK_MARGIN) & (g >= PEAK_FLOOR)
    n, lab, _, cen = cv2.connectedComponentsWithStats(cand.astype(np.uint8))
    xy, val = cen[1:], np.zeros(n)
    val[lab[cand]] = g[cand]  # a component of local maxima is a plateau: one value
    val = val[1:]
    # colour before suppression: a brighter neutral peak must not suppress a bulb and then vanish itself
    green, red, scale = _colour_scores(bgr, xy, a, val)
    is_g = green >= COLOUR_MIN
    is_r = (red >= RED_MIN) & ~is_g  # exclusive in practice: one needs G > R, the other R > G
    # brightness on gray: a bulb's core is white, a bulb-lit needle only coloured, so gray separates them more
    gb = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (0, 0), max(0.5, a))
    ij = np.rint(xy).astype(int)
    bright = gb[ij[:, 1], ij[:, 0]].astype(float) if len(xy) else np.zeros(0)
    ok = np.zeros(len(xy), bool)
    for cls in (is_g, is_r):
        if cls.sum() <= FLOOR_SKIP:
            ok |= cls
            continue
        # white close-up cores pass on their own, but would lift the floor over the other bulbs
        ref = bright[cls & (scale == 1)] if (cls & (scale == 1)).sum() > FLOOR_SKIP else bright[cls]
        ok |= cls & (bright >= FLOOR_FRAC * np.percentile(np.sort(ref)[:-FLOOR_SKIP], FLOOR_PCTL))
    # the most bulb-coloured peak wins: a neutral light beside a bulb borrows some of its glow, but less
    key = np.maximum(np.nan_to_num(green / COLOUR_MIN, nan=-np.inf), np.nan_to_num(red / RED_MIN, nan=-np.inf))
    if ok.any():
        xy, first = _suppress(xy[ok], np.stack([np.round(key[ok], 6), val[ok]], 1), NMS_PX * a, g)
        scale = scale[ok][first]
    else:
        xy, scale = np.zeros((0, 2)), np.zeros(0, int)
    xy = _refine(gb - _background(gb), xy, a)
    # the colour value is read on the ring the colour test chose for this bulb, not chosen again
    return xy, np.zeros(len(xy), bool), _colour_value(bgr, xy, a, scale)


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


def _colour_sample(bgr: np.ndarray, xy: np.ndarray, a: float) -> np.ndarray:
    """Colour value c in [-1, 1] at each xy (N, 2): (G - R) / (G + R) of the glow ring, green > 0, red < 0.

    From the ring, not the core: both colours clip to white there. The ring is the one the detector's
    colour test uses (_colour_scores), so a close-up bulb whose white core fills the normal ring is read
    farther out. NaN where the ring is too dark or off the image (_colour_value)."""
    if not len(xy):
        return np.full(0, np.nan)
    g = cv2.GaussianBlur(np.maximum(bgr[..., 1], bgr[..., 2]), (0, 0), max(0.5, a))
    ij = np.clip(np.rint(xy).astype(int), 0, [bgr.shape[1] - 1, bgr.shape[0] - 1])
    _, _, scale = _colour_scores(bgr, xy, a, g[ij[:, 1], ij[:, 0]].astype(float))
    return _colour_value(bgr, xy, a, scale)


def _colour_value(bgr, xy, a, scale):
    """c per point on its ring at a x scale: per quadrant (G - R) / (G + R), then the median (a neighbour's
    glow spoils one quadrant at most); NaN where the ring's mean G + R < MIN_RING_LIGHT or it is off the image."""
    out = np.full(len(xy), np.nan)
    for k in np.unique(scale):
        sel = scale == k
        v, inside, quad = _ring_gather(bgr, xy[sel], k * a)
        qg, qr = _quad_mean(v[..., 1], inside, quad), _quad_mean(v[..., 2], inside, quad)
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows: off the image
            cq = np.where(qg + qr > 0, (qg - qr) / (qg + qr), np.nan)
            light, c = np.nanmean(qg + qr, 1), np.nanmedian(cq, 1)
        out[sel] = np.where(light >= MIN_RING_LIGHT, c, np.nan)
    return out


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
