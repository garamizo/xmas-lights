"""Camera poses from keyframes with pycolmap SfM."""
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pycolmap

from xmas_lights import CalibrationError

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
    try:
        pycolmap.extract_features(
            db, image_dir, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=pycolmap.ImageReaderOptions(camera_model="SIMPLE_RADIAL"))
        pycolmap.match_sequential(db, pairing_options=pycolmap.SequentialPairingOptions(overlap=10))
        pycolmap.match_image_pairs(db, pairing_options=pycolmap.ImportedPairingOptions(match_list_path=pairs))
        models = pycolmap.incremental_mapping(db, image_dir, work_dir / "sparse")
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
        print(f"SfM split into {len(models)} models; {len(keyframes) - len(poses)} keyframes left out")
    if rec.compute_mean_reprojection_error() > 2:
        print("SfM reprojection error is high; turn off video stabilization on the camera")
    return Cameras(next(iter(rec.cameras.values())), poses, len(keyframes))


def camera_centers(cams: Cameras) -> np.ndarray:
    return np.array([-P[:, :3].T @ P[:, 3] for _, P in sorted(cams.poses.items())])


def camera_ups(cams: Cameras) -> np.ndarray:
    # world direction of image -y is -(row 1 of R)
    return np.array([-P[1, :3] for _, P in sorted(cams.poses.items())])
