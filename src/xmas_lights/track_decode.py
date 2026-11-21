"""Single streaming video pass: frames, bulb blob tracks with intensity samples, and keyframes."""
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from xmas_lights import CalibrationError
from xmas_lights.blinkcode import SLOT_MS

# pixel values are for 1080p and scale with image height (areas with the diagonal)
TOPHAT_PX = 41
MARGIN = 60  # gray levels above the local background
MIN_AREA, MAX_AREA = 4, 800
NEIGHBOR_PX = 80
GATE_PX, GATE_GROWTH_PX = 6, 2  # gate radius, plus this per coasted frame
MIN_NEIGHBORS = 1  # a track counts as its own neighbour: LK corners (background) suffer parallax
SAMPLE_HALF = 2  # 5x5 window
MAX_COAST_MS = 3 * SLOT_MS


def read_frames(path: str | Path, max_height: int = 1080) -> Iterator[tuple[int, float, np.ndarray]]:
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
            if h > max_height:
                bgr = cv2.resize(bgr, (round(w * max_height / h), max_height), interpolation=cv2.INTER_AREA)
            yield i, t, bgr
            prev, i = t, i + 1
    finally:
        cap.release()


def _background(gray):
    k = 2 * round(TOPHAT_PX * gray.shape[0] / 1080 / 2) + 1
    return cv2.morphologyEx(gray, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))


def detect_blobs(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    a = np.hypot(w, h) / np.hypot(1920, 1080)
    top = gray - _background(gray)  # top-hat; opening <= gray, so no underflow
    n, lab, stats, _ = cv2.connectedComponentsWithStats((top > MARGIN).astype(np.uint8))
    area = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.flatnonzero((area >= max(1, MIN_AREA * a * a)) & (area <= MAX_AREA * a * a))
    ys, xs = np.nonzero(lab)
    lab, wt = lab[ys, xs], top[ys, xs].astype(float)  # background-subtracted centroid
    sw = np.bincount(lab, wt, n)[keep]
    return np.stack([np.bincount(lab, wt * xs, n)[keep] / sw, np.bincount(lab, wt * ys, n)[keep] / sw], 1)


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


class _Live:
    def __init__(self, k, t, xy):
        self.frames, self.t, self.xy, self.det, self.inten = [], [], [], [], []
        self.t_det = t
        self.add(k, t, xy, True)

    def add(self, k, t, xy, det):
        self.frames.append(k)
        self.t.append(t)
        self.xy.append(np.asarray(xy, float))
        self.det.append(det)
        if det:
            self.t_det, self.n_det = t, len(self.det)

    def coasted(self):
        return len(self.det) - self.n_det

    def finish(self) -> Track:
        n = self.n_det  # drop the trailing coast
        return Track(np.array(self.frames[:n]), np.array(self.t[:n]), np.array(self.xy[:n]),
                     np.array(self.det[:n]), np.array(self.inten[:n], float))


def _local_motion(pos, anchors, disp, radius):
    """Median displacement of anchors within radius of each position; NaN where fewer than MIN_NEIGHBORS."""
    out = np.full((len(pos), 2), np.nan)
    if len(anchors) >= MIN_NEIGHBORS and len(pos):
        near = np.linalg.norm(pos[:, None] - anchors[None], axis=2) < radius
        for i in np.flatnonzero(near.sum(1) >= MIN_NEIGHBORS):
            out[i] = np.median(disp[near[i]], axis=0)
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
    # detections matched in both of the last two frames give local displacements
    moved = [tr for tr in live if len(tr.det) >= 2 and tr.det[-1] and tr.det[-2]]
    anchors = np.array([tr.xy[-1] for tr in moved]).reshape(-1, 2)
    disp = np.array([tr.xy[-1] - tr.xy[-2] for tr in moved]).reshape(-1, 2)
    motion = _local_motion(pos, anchors, disp, NEIGHBOR_PX * s)
    lost, nxt = np.isnan(motion[:, 0]), None
    if lost.any() and prev_gray is not None:
        corners, flow, nxt = _lk_flow(prev_gray, gray, s, corners)
        motion[lost] = _local_motion(pos[lost], corners, flow, NEIGHBOR_PX * s)
        lost = np.isnan(motion[:, 0])
        if lost.any() and len(flow):
            motion[lost] = np.median(flow, axis=0)
    return pos + np.nan_to_num(motion), nxt


def _associate(pred, gates, dets):
    """Return (pairs, ended track indices). Ambiguous associations end tracks instead of guessing."""
    if not len(pred) or not len(dets):
        return [], set()
    cost = np.linalg.norm(pred[:, None] - dets[None], axis=2) / gates[:, None]
    inside = cost <= 1
    ended = set(np.flatnonzero(inside[:, inside.sum(0) >= 2].any(1)))
    for i in np.flatnonzero(inside.sum(1) >= 2):
        c = np.sort(cost[i][inside[i]])
        if c[1] <= 1.2 * c[0]:
            ended.add(i)
    ok = inside.copy()
    ok[list(ended)] = False
    rows, cols = linear_sum_assignment(np.where(ok, cost, 1e6))
    return [(r, c) for r, c in zip(rows, cols) if ok[r, c]], ended


def _sample(gray, xy, half):
    x, y = int(round(xy[0])), int(round(xy[1]))
    win = gray[max(y - half, 0):y + half + 1, max(x - half, 0):x + half + 1]
    return float(win.max()) if win.size else np.nan


def _duration_ms(path):
    cap = cv2.VideoCapture(str(path))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not (n > 0 and fps > 0):
        raise CalibrationError(f"cannot open video {path} or read its frame count and rate")
    return n / fps * 1000


def scan_video(path, keyframe_dir: Path, n_keyframes: int = 250, seed: int = 0) -> Scan:
    keyframe_dir = Path(keyframe_dir)
    keyframe_dir.mkdir(parents=True, exist_ok=True)
    win = _duration_ms(path) / n_keyframes
    bounds = win * (np.arange(1, n_keyframes) + np.random.default_rng(seed).uniform(-0.3, 0.3, n_keyframes - 1))
    keyframes, best = [], None  # best = (sharpness, index, t, bgr) of the open window

    def close_window():
        _, k, t, bgr = best
        name = f"f{k:06d}.jpg"
        if not cv2.imwrite(str(keyframe_dir / name), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise CalibrationError(f"cannot write keyframe {keyframe_dir / name}")
        keyframes.append((k, t, name))

    live, done, frame_t, prev_gray, corners, w_idx, t0 = [], [], [], None, None, 0, None
    for k, t, bgr in read_frames(path):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        s = h / 1080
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

        dets = detect_blobs(gray)
        pred, corners = _predict(live, prev_gray, gray, s, corners)
        gates = np.array([(GATE_PX + GATE_GROWTH_PX * tr.coasted()) * s for tr in live])
        pairs, ended = _associate(pred, gates, dets)
        matched = dict(pairs)
        survivors = []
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
        used = set(matched.values())
        # a bulb back ON just outside a coasting gate would spawn a twin track and end both as ambiguous
        coast = [tr for tr in survivors if not tr.det[-1]]
        if coast:
            cxy = np.array([tr.xy[-1] for tr in coast])
            cgate = np.array([(GATE_PX + GATE_GROWTH_PX * tr.coasted()) * s for tr in coast])
            used |= {j for j, d in enumerate(dets) if (np.linalg.norm(cxy - d, axis=1) < 2 * cgate).any()}
        live = survivors + [_Live(k, t, d) for j, d in enumerate(dets) if j not in used]

        half = max(1, round(SAMPLE_HALF * s))
        for tr in live:
            v = _sample(gray, tr.xy[-1], half)
            # a coasted window holding another track's detection would sample that bulb instead
            if not tr.det[-1] and len(dets) and np.abs(dets - tr.xy[-1]).max(1).min() <= half + 0.5:
                v = np.nan
            tr.inten.append(v)
        prev_gray = gray

    if t0 is None:
        raise CalibrationError(f"no frames in video {path}")
    if best is not None:
        close_window()
    return Scan([tr.finish() for tr in done + live], np.array(frame_t), keyframes, (w, h))
