"""Synthetic tree videos with known geometry and blink timing, for tests."""
from dataclasses import dataclass

import cv2
import numpy as np

from xmas_lights.blinkcode import SLOT_MS, WORD_SLOTS, encode

DISTRACTOR = np.array([-1.0, -1.8, 0.6])  # a constant lamp beside the tree
MIRROR_X = -2.0  # vertical mirror plane x = MIRROR_X; reflects bulbs 0..9
WARM_LAMP = np.array([1.2, -1.6, 0.4])  # a steady warm-white lamp: the colour test must reject it
WARM_BGR = (0.5, 0.8, 1.0)
# Bulbs glow in the calibration sketch's code colours, green (bit 1) or red (bit 0): a saturated core
# turns whitish (the other channels at CORE_RB of the light), and a halo of the bulb's own colour,
# HALO_PX wide (1080p), surrounds it at HALO_GAIN of the bulb's peak, whatever its core size, as on a
# real camera.
CORE_RB, HALO_PX, HALO_GAIN = 0.4, 6, 0.4


@dataclass
class Scene:
    points: np.ndarray  # (N, 3)
    K: np.ndarray  # (3, 3)
    size: tuple[int, int]  # (w, h)
    poses: list[np.ndarray]  # cam_from_world (3, 4) per frame
    t_ms: np.ndarray
    word_offset_ms: float


def look_at(c, target):
    z = (target - c) / np.linalg.norm(target - c)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])  # image y = world -z: upright
    return np.hstack([R, (-R @ c)[:, None]])


def make_scene(n_bulbs=100, seconds=30.0, fps=30.0, orbit_deg=360.0, size=(960, 540), seed=0) -> Scene:
    rng = np.random.default_rng(seed)
    u = (np.arange(n_bulbs) + 0.5) / n_bulbs
    z = 2 * (1 - np.sqrt(1 - u))  # uniform density over the cone surface
    phi = 2 * np.pi * 6 * u + rng.normal(0, 0.1, n_bulbs)  # 6 turns, strand order upwards
    r = 0.7 * (1 - z / 2)
    points = np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)
    w, h = size
    f = 0.85 * h
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    t_ms = np.arange(int(round(seconds * fps))) * 1000 / fps
    freq, phase = rng.uniform(0.1, 0.5, 3), rng.uniform(0, 2 * np.pi, 3)
    poses = []
    for t in t_ms / 1000:
        a = np.radians(orbit_deg) * (t / seconds - 0.5)
        wobble = 0.05 * np.sin(2 * np.pi * freq * t + phase)
        poses.append(look_at(np.array([3 * np.cos(a), 3 * np.sin(a), 1.0]), np.array([0, 0, 1.0]) + wobble))
    return Scene(points, K, size, poses, t_ms, float(rng.uniform(0, SLOT_MS * WORD_SLOTS)))


def project(scene: Scene, k: int, X: np.ndarray | None = None):
    """Pixel xy (M, 2) of world points X (default: the bulbs) in frame k, and bulb visibility.

    A bulb is visible when it faces the camera (the cone hides its back side) and lies in the image.
    """
    P = scene.poses[k]
    X = scene.points if X is None else X
    p = (scene.K @ (P[:, :3] @ X.T + P[:, 3:])).T
    xy = p[:, :2] / p[:, 2:]
    c = -P[:, :3].T @ P[:, 3]
    normal = np.stack([X[:, 0], X[:, 1], 0.5 * np.hypot(X[:, 0], X[:, 1])], 1)  # cone slope 0.35 ~ r/2
    w, h = scene.size
    inside = (p[:, 2] > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    return xy, inside & (np.sum(normal * (c - X), 1) > 0)


def bulb_green(scene: Scene, t0: float, t1: float) -> np.ndarray:
    """Fraction of [t0, t1] each bulb shows green (bit 1); the rest of the time it shows red."""
    words = np.array([encode(i) for i in range(len(scene.points))], float)
    s0, s1 = (int(np.floor((t - scene.word_offset_ms) / SLOT_MS)) for t in (t0, t1))
    out = np.zeros(len(scene.points))
    for s in range(s0, s1 + 1):
        a = max(t0, scene.word_offset_ms + s * SLOT_MS)
        b = min(t1, scene.word_offset_ms + (s + 1) * SLOT_MS)
        out += max(b - a, 0) * words[:, s % WORD_SLOTS]
    return out / (t1 - t0)


def _planes(room: bool, rng):
    """(corners (4, 3) counter-clockwise from the textured side, texture) for each background patch."""
    if not room:
        corners = [np.array([[-6, 20, -6], [-6, -20, -6], [-6, -20, 10], [-6, 20, 10]], float)]
    else:
        corners = []
        for a in range(4):  # walls at distance 5, 2x2 tiles each, so partly visible walls still draw
            R = np.array([[np.cos(a * np.pi / 2), -np.sin(a * np.pi / 2), 0],
                          [np.sin(a * np.pi / 2), np.cos(a * np.pi / 2), 0], [0, 0, 1]])
            for y0 in (5, 0):
                for z0 in (0, 2):
                    corners.append(np.array([[-5, y0, z0], [-5, y0 - 5, z0], [-5, y0 - 5, z0 + 2], [-5, y0, z0 + 2]]) @ R.T)
        for x0 in (-5, 0):
            for y0 in (-5, 0):
                corners.append(np.array([[x0, y0, 0], [x0 + 5, y0, 0], [x0 + 5, y0 + 5, 0], [x0, y0 + 5, 0]], float))
    # contrast stays below the detector margin, as in a dim room
    tex = [cv2.resize(rng.integers(20, 60, (64, 128), dtype=np.uint8), (512, 256), interpolation=cv2.INTER_CUBIC)
           for _ in corners]
    return list(zip(corners, tex))


def _add_dot(img, x, y, amp, sigma):
    r = int(4 * sigma) + 1
    x0, y0 = int(round(x)), int(round(y))
    ys, xs = np.mgrid[max(y0 - r, 0):min(y0 + r + 1, img.shape[0]), max(x0 - r, 0):min(x0 + r + 1, img.shape[1])]
    img[ys, xs] += amp * np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * sigma ** 2))


def _glow(light, r):
    """(clipped peak, halo) of bulb light: each bulb's peak spread over a disk of radius r, then
    softened, so the halo's strength follows the bulb's peak, not the width of its core (a plain blur
    of a narrow dot is too faint)."""
    peak = np.clip(light, 0, 255).astype(np.float32)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return peak, HALO_GAIN * cv2.GaussianBlur(cv2.dilate(peak, disk), (0, 0), r / 2)


def bulb_bgr(light: np.ndarray, background: np.ndarray | None = None, red: np.ndarray | None = None) -> np.ndarray:
    """uint8 BGR frame of green bulb light and optional red bulb light (float (H, W), sums of _add_dot)
    over a neutral gray background."""
    h, w = light.shape
    r = max(1, round(HALO_PX * min(h, w) / 1080))
    bg = np.zeros((h, w)) if background is None else background
    # the other channels leak from a clipped core: an overexposed bulb's ring keeps its colour (spike, real frame 1050)
    peak, halo = _glow(light, r)
    b, g, rr = bg + CORE_RB * peak, bg + light + halo, bg + CORE_RB * peak
    if red is not None:
        peak, halo = _glow(red, r)
        b, g, rr = b + CORE_RB * peak, g + CORE_RB * peak, rr + red + halo
    return np.clip(np.rint(np.stack([b, g, rr], -1)), 0, 255).astype(np.uint8)


def render_video(scene: Scene, path, distractor=True, mirror=False, room=False) -> None:
    w, h = scene.size
    sigma = 1.5 * h / 540
    planes = _planes(room, np.random.default_rng(1))
    fps = 1000 / (scene.t_ms[1] - scene.t_ms[0])
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert out.isOpened(), path
    mirrored = scene.points[:10] * [-1, 1, 1] + [2 * MIRROR_X, 0, 0]
    for k, t in enumerate(scene.t_ms):
        P = scene.poses[k]
        img = np.zeros((h, w), np.uint8)
        for corners, tex in planes:
            pc = P[:, :3] @ corners.T + P[:, 3:]
            if (pc[2] <= 0.1).any():
                continue
            p = scene.K @ pc
            th, tw = tex.shape
            H = cv2.getPerspectiveTransform(np.float32([[0, th], [tw, th], [tw, 0], [0, 0]]),
                                            np.float32((p[:2] / p[2]).T))
            cv2.warpPerspective(tex, H, (w, h), dst=img, borderMode=cv2.BORDER_TRANSPARENT)
        img = img.astype(np.float32)
        light, red = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
        # a frame's exposure (half a frame interval) can span a colour switch: the two colours blend by time
        f = bulb_green(scene, t, t + 500 / fps)
        xy, vis = project(scene, k)
        for (x, y), v, g in zip(xy, vis, f):
            if v:
                _add_dot(light, x, y, 230 * g, sigma)
                _add_dot(red, x, y, 230 * (1 - g), sigma)
        if mirror:
            mxy, _ = project(scene, k, mirrored)
            for (x, y), g in zip(mxy, f[:10]):
                if 0 <= x < w and 0 <= y < h:
                    _add_dot(light, x, y, 140 * g, sigma)
                    _add_dot(red, x, y, 140 * (1 - g), sigma)
        warm = None
        if distractor:
            (x, y), = project(scene, k, DISTRACTOR[None])[0]
            if 0 <= x < w and 0 <= y < h:
                _add_dot(light, x, y, 230, sigma)  # a steady green light: never blinks, never decodes
            (x, y), = project(scene, k, WARM_LAMP[None])[0]
            if 0 <= x < w and 0 <= y < h:
                warm = np.zeros((h, w), np.float32)
                _add_dot(warm, x, y, 230, sigma)
        frame = bulb_bgr(light, img, red=red)
        if warm is not None:
            frame = np.clip(frame + warm[..., None] * np.array(WARM_BGR, np.float32), 0, 255).astype(np.uint8)
        out.write(frame)
    out.release()


if __name__ == "__main__":  # `just synth [out=..] [bulbs=..] [seconds=..] [orbit=..]`
    import sys
    from pathlib import Path

    opts = {"out": "data/synth/tree.mp4", "bulbs": 450, "seconds": 40.0, "orbit": 360.0}
    for arg in sys.argv[1:]:
        key, sep, value = arg.partition("=")
        if not sep or key not in opts:
            sys.exit(f"synth: expected key=value with key in {', '.join(opts)}, got {arg!r}")
        try:
            opts[key] = type(opts[key])(value)
        except ValueError:
            sys.exit(f"synth: {key} must be {type(opts[key]).__name__}, got {value!r}")
    Path(opts["out"]).parent.mkdir(parents=True, exist_ok=True)
    scene = make_scene(n_bulbs=opts["bulbs"], seconds=opts["seconds"], orbit_deg=opts["orbit"])
    render_video(scene, opts["out"], room=True)
