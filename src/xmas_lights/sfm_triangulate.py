"""Camera poses from the decoded bulbs with pycolmap SfM, and per-bulb triangulation against them."""
import logging
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pycolmap
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist

from xmas_lights import CalibrationError
from xmas_lights.track_decode import DecodedTrack, Track

log = logging.getLogger(__name__)
ADVICE = "too few decoded bulbs shared between keyframes: walk slower and all the way around the tree"
ANON = 1 << 20  # keypoint labels >= ANON: an undecoded track (ANON + its index), matched only while it lives
MIN_SHARED = 8  # labels two keyframes must share to be matched


@dataclass
class Cameras:
    camera: pycolmap.Camera
    poses: dict[int, np.ndarray]  # frame index -> (3,4) cam_from_world
    n_keyframes: int


def bulb_keypoints(tracks: list[Track], decoded: list[DecodedTrack],
                   keyframes: list[tuple[int, float, str]]) -> dict[int, dict[int, np.ndarray]]:
    """Per keyframe index: label -> image xy of each bulb detected there. A decoded track's ID labels the whole
    track, so keyframes outside its decoded words match too; an undecoded track in two keyframes or more gets
    its own label (ANON + its index). A label seen twice in one keyframe is dropped there; merged blobs too."""
    kf = np.array([k for k, _, _ in keyframes])
    label = {id(d.track): d.bulb_id for d in decoded}
    seen = defaultdict(lambda: defaultdict(list))
    for i, t in enumerate(tracks):
        sel = t.detected & ~t.merged & np.isin(t.frames, kf)
        b = label.get(id(t), ANON + i)
        if b >= ANON and sel.sum() < 2:
            continue
        for f, xy in zip(t.frames[sel], t.xy[sel]):
            seen[int(f)][b].append(xy)
    return {f: {b: v[0] for b, v in ids.items() if len(v) == 1} for f, ids in seen.items()}


def run_sfm(keypoints: dict[int, dict[int, np.ndarray]], keyframes: list[tuple[int, float, str]],
            image_dir: Path, work_dir: Path) -> Cameras:
    """Camera poses from the bulbs alone (bulb_keypoints): keypoints are bulb centroids, matches the same label in
    two keyframes; COLMAP verifies, maps and bundle-adjusts poses, bulbs and the focal length together. Needs no
    room texture, so the room can be dark."""
    work_dir.mkdir(parents=True, exist_ok=True)
    db_path = work_dir / "database.db"
    db_path.unlink(missing_ok=True)
    name = {k: n for k, _, n in keyframes}
    frames = sorted(f for f in keypoints if f in name and len(keypoints[f]) >= 4)
    pycolmap.logging.minloglevel = 2  # warnings and errors only
    log.info("SfM: bulb keypoints in %d of %d keyframes", len(frames), len(keyframes))
    try:
        pycolmap.Database.open(db_path).close()  # import_images needs the file
        pycolmap.import_images(db_path, image_dir, camera_mode=pycolmap.CameraMode.SINGLE,
                               image_names=[name[f] for f in frames],
                               options=pycolmap.ImageReaderOptions(camera_model="SIMPLE_RADIAL"))
        db = pycolmap.Database.open(db_path)
        img_id = {im.name: im.image_id for im in db.read_all_images()}
        order = {f: sorted(keypoints[f]) for f in frames}
        for f in frames:  # COLMAP puts pixel centres at +0.5
            db.write_keypoints(img_id[name[f]], np.array([keypoints[f][b] for b in order[f]], np.float32) + 0.5)
        pairs = []
        for f1, f2 in combinations(frames, 2):
            i2 = {b: i for i, b in enumerate(order[f2])}
            m = [(i, i2[b]) for i, b in enumerate(order[f1]) if b in i2]
            if len(m) >= MIN_SHARED:
                db.write_matches(img_id[name[f1]], img_id[name[f2]], np.array(m, np.uint32))
                pairs.append(f"{name[f1]} {name[f2]}\n")
        db.close()
        log.info("SfM: %d keyframe pairs share >= %d bulbs", len(pairs), MIN_SHARED)
        if not pairs:
            raise CalibrationError(f"SfM: no keyframe pair shares {MIN_SHARED} bulbs: {ADVICE}")
        (work_dir / "pairs.txt").write_text("".join(pairs))
        tvg = pycolmap.TwoViewGeometryOptions()
        tvg.min_num_inliers = MIN_SHARED
        tvg.filter_stationary_matches = False  # bulbs near the image centre barely move between close keyframes
        tvg.detect_watermark = False
        pycolmap.verify_matches(db_path, work_dir / "pairs.txt", options=tvg)
        opt = pycolmap.IncrementalPipelineOptions()
        opt.min_num_matches = MIN_SHARED
        opt.mapper.init_min_num_inliers = 20
        opt.mapper.abs_pose_min_num_inliers = MIN_SHARED
        opt.mapper.init_min_tri_angle = 8
        opt.extract_colors = False
        log.info("SfM: mapping camera poses")
        models = pycolmap.incremental_mapping(db_path, image_dir, work_dir / "sparse", options=opt)
    except CalibrationError:
        raise
    except Exception as e:  # pycolmap raises plain RuntimeError/ValueError
        raise CalibrationError(f"SfM failed ({e}): {ADVICE}") from e
    if not models:
        raise CalibrationError(f"SfM found no camera model: {ADVICE}")
    rec = max(models.values(), key=lambda r: r.num_reg_images())
    frame_of = {n: k for k, n in name.items()}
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
            (int(f), k, float(x), float(y)) for f, (x, y) in zip(t.frames[sel], t.xy[sel] + 0.5))  # COLMAP pixel centres, as in run_sfm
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
