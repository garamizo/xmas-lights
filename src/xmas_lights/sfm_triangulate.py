"""Camera poses from keyframes with pycolmap SfM, and per-bulb triangulation against them."""
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations, count
from pathlib import Path

import numpy as np
import pycolmap
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist

from xmas_lights import CalibrationError
from xmas_lights.track_decode import DecodedTrack

log = logging.getLogger(__name__)
ADVICE = "not enough texture or the camera moved too fast"


@dataclass
class Cameras:
    camera: pycolmap.Camera
    poses: dict[int, np.ndarray]  # frame index -> (3,4) cam_from_world
    n_keyframes: int


def run_sfm(keyframes: list[tuple[int, float, str]], image_dir: Path, work_dir: Path) -> Cameras:
    work_dir.mkdir(parents=True, exist_ok=True)
    db = work_dir / "database.db"
    db.unlink(missing_ok=True)
    names = [name for _, _, name in keyframes]
    pairs = work_dir / "pairs.txt"
    pairs.write_text("".join(f"{a} {b}\n" for a, b in combinations(names[::5], 2)))
    pycolmap.logging.minloglevel = 2  # warnings and errors only
    registrations = count(1)

    def on_next_image():  # also counts images of sub-models that are later dropped, and not the initial pair
        if (n := next(registrations)) % 25 == 0:
            log.info("SfM mapping: %d image registrations so far", n)

    try:
        log.info("SfM: features in %d keyframes", len(names))
        pycolmap.extract_features(
            db, image_dir, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=pycolmap.ImageReaderOptions(camera_model="SIMPLE_RADIAL"))
        log.info("SfM: matching keyframes")
        pycolmap.match_sequential(db, pairing_options=pycolmap.SequentialPairingOptions(overlap=10))
        pycolmap.match_image_pairs(db, pairing_options=pycolmap.ImportedPairingOptions(match_list_path=pairs))
        log.info("SfM: mapping camera poses (the slowest step)")
        models = pycolmap.incremental_mapping(db, image_dir, work_dir / "sparse", next_image_callback=on_next_image)
    except Exception as e:  # pycolmap raises plain RuntimeError/ValueError
        raise CalibrationError(f"SfM failed ({e}): {ADVICE}") from e
    if not models:
        raise CalibrationError(f"SfM found no camera model: {ADVICE}")
    rec = max(models.values(), key=lambda r: r.num_reg_images())
    frame_of = {name: idx for idx, _, name in keyframes}
    poses = {frame_of[img.name]: img.cam_from_world().matrix() for img in rec.images.values() if img.has_pose}
    pct = 100 * len(poses) / len(keyframes)
    if pct < 70:
        raise CalibrationError(f"SfM registered only {pct:.0f}% of keyframes: {ADVICE}")
    if len(models) > 1:
        log.warning("warning: SfM split into %d models; %d keyframes left out", len(models), len(keyframes) - len(poses))
    if rec.compute_mean_reprojection_error() > 2:
        log.warning("warning: SfM reprojection error is high; turn off video stabilization on the camera")
    log.info("SfM: %d of %d keyframes posed", len(poses), len(keyframes))
    return Cameras(next(iter(rec.cameras.values())), poses, len(keyframes))


def camera_centers(cams: Cameras) -> np.ndarray:
    return np.array([-P[:, :3].T @ P[:, 3] for _, P in sorted(cams.poses.items())])


def camera_ups(cams: Cameras) -> np.ndarray:
    # world direction of image -y is -(row 1 of R)
    return np.array([-P[1, :3] for _, P in sorted(cams.poses.items())])


INLIER_PX = 4.0  # at 1080p
MIN_PAIR_DEG, MIN_ANGLE_DEG = 5.0, 10.0
MIN_VIEWS = 3
MAX_STD = 0.02  # of the scene scale
SEPARATE_STD = 10  # a second point (from other tracks) this many std away makes the ID ambiguous
RANSAC_PAIRS = 300


def observations(decoded: list[DecodedTrack], frame_indices: Iterable[int]) -> dict[int, list[tuple[int, int, float, float]]]:
    keep = np.fromiter(frame_indices, int)
    obs = {}
    for k, d in enumerate(decoded):
        t = d.track
        # a merged blob's centroid sits between two bulbs; an unreadable colour (NaN) still has a valid position
        sel = np.isin(t.frames, keep) & t.detected & ~t.merged & (t.t_ms >= d.t0_ms) & (t.t_ms <= d.t1_ms)
        obs.setdefault(d.bulb_id, []).extend(
            (int(f), k, float(x), float(y)) for f, (x, y) in zip(t.frames[sel], t.xy[sel]))
    return obs


@dataclass
class BulbFit:
    status: str  # "ok" | "missing" | "ambiguous"
    n_views: int
    rms_px: float  # 1080p-equivalent
    max_angle_deg: float


def _errors(cam, R, t, xy, X):
    """Distorted-pixel reprojection errors of X per view; inf where X is behind the camera."""
    pc = np.einsum("nij,j->ni", R, X) + t
    err = np.linalg.norm(cam.img_from_cam(pc) - xy, axis=1)
    return np.where((pc[:, 2] > 0) & np.isfinite(err), err, np.inf)


def _dlt(P, uv):
    A = np.concatenate([uv[:, :1] * P[:, 2] - P[:, 0], uv[:, 1:] * P[:, 2] - P[:, 1]])
    X = np.linalg.svd(A)[2][-1]
    return X[:3] / X[3] if abs(X[3]) > 1e-12 else None


def _ransac(cam, P, uv, dirs, xy, idx, thr, rng):
    """Point with the most inliers (subset of idx) from pairs of rays meeting at >= MIN_PAIR_DEG."""
    pairs = np.array(list(combinations(idx, 2))).reshape(-1, 2)
    pairs = pairs[np.einsum("ij,ij->i", dirs[pairs[:, 0]], dirs[pairs[:, 1]]) <= np.cos(np.radians(MIN_PAIR_DEG))]
    if len(pairs) > RANSAC_PAIRS:
        pairs = pairs[rng.choice(len(pairs), RANSAC_PAIRS, replace=False)]
    best, best_key = None, (0, 0.0)
    for i, j in pairs:
        X = _dlt(P[[i, j]], uv[[i, j]])
        if X is None:
            continue
        err = _errors(cam, P[idx, :, :3], P[idx, :, 3], xy[idx], X)
        inl = err <= thr
        key = (inl.sum(), -err[inl].sum())
        if key > best_key:
            best, best_key = (X, idx[inl]), key
    return best


def _refine(cam, P, xy, X0):
    def res(X):
        pc = np.einsum("nij,j->ni", P[:, :, :3], X) + P[:, :, 3]
        return np.nan_to_num(cam.img_from_cam(pc) - xy, nan=1e3).ravel()  # NaN: point went behind a camera
    return least_squares(res, X0, loss="huber", f_scale=1.0)


def triangulate(obs: dict[int, list[tuple[int, int, float, float]]], cams: Cameras,
                num_bulbs: int) -> tuple[np.ndarray, list[BulbFit]]:
    cam = cams.camera
    px = min(cam.height, cam.width) / 1080
    centers = camera_centers(cams)
    scale = np.median(pdist(centers)) if len(centers) > 1 else 0.0
    rng = np.random.default_rng(0)
    xyz = np.full((num_bulbs, 3), np.nan)
    fits = []
    for b in range(num_bulbs):
        o = [v for v in obs.get(b, []) if v[0] in cams.poses]
        fit = BulbFit("missing", 0, np.nan, np.nan)
        fits.append(fit)
        if len(o) < MIN_VIEWS:
            continue
        P = np.array([cams.poses[v[0]] for v in o])
        xy = np.array([v[2:] for v in o])
        uv = cam.cam_from_img(xy)
        dirs = np.einsum("nji,nj->ni", P[:, :, :3], np.column_stack([uv, np.ones(len(o))]))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        idx = np.arange(len(o))
        best = _ransac(cam, P, uv, dirs, xy, idx, INLIER_PX * px, rng)
        if best is None or len(best[1]) < MIN_VIEWS:
            continue
        inl = best[1]
        sol = _refine(cam, P[inl], xy[inl], best[0])
        X = sol.x
        err = _errors(cam, P[inl, :, :3], P[inl, :, 3], xy[inl], X)
        C = -np.einsum("nji,nj->ni", P[inl, :, :3], P[inl, :, 3])
        rays = (X - C) / np.linalg.norm(X - C, axis=1, keepdims=True)
        angle = np.degrees(np.arccos(np.clip((rays @ rays.T).min(), -1, 1)))
        dof = max(2 * len(inl) - 3, 1)
        sigma2 = (sol.fun ** 2).sum() / dof
        try:
            std = np.sqrt(np.linalg.eigvalsh(np.linalg.inv(sol.jac.T @ sol.jac) * sigma2).max())
        except np.linalg.LinAlgError:
            std = np.inf
        fit.n_views, fit.max_angle_deg = len(inl), angle
        fit.rms_px = float(np.sqrt(np.mean(err ** 2)) / px)
        if not (np.isfinite(err).all() and angle >= MIN_ANGLE_DEG and std < MAX_STD * scale):
            continue
        # other tracks only: random outliers within the winner's own tracks too often line up into a 3-view "point";
        # a track is the winner's own when most of its views are inliers (a reflection may have a coincidental one)
        _, tid = np.unique([v[1] for v in o], return_inverse=True)
        win = np.isin(idx, inl)
        own = (np.bincount(tid, win) / np.bincount(tid))[tid] > 0.5
        rest = idx[~own & ~win]
        second = _ransac(cam, P, uv, dirs, xy, rest, INLIER_PX * px, rng) if len(rest) >= MIN_VIEWS else None
        if second is not None and len(second[1]) >= MIN_VIEWS and np.linalg.norm(second[0] - X) > SEPARATE_STD * std:
            fit.status = "ambiguous"
            continue
        fit.status = "ok"
        xyz[b] = X
    return xyz, fits
