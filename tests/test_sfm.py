import cv2
import numpy as np
import pytest

from xmas_lights import CalibrationError
from xmas_lights.sfm_triangulate import ANON, bulb_keypoints, camera_centers, camera_ups, observations, run_sfm, triangulate
from xmas_lights.track_decode import DecodedTrack, Track

W, H, F = 640, 480, 500.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])


def look_at(c, target=np.array([0, 0, 1.0])):
    z = (target - c) / np.linalg.norm(target - c)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ c


def orbit(tmp_path, n_views=40, n_bulbs=200, noise=0.3):
    """Keypoints of bulbs on a cone 'tree' (label = bulb number) seen from a full orbit, and blank keyframes."""
    rng = np.random.default_rng(0)
    u = rng.uniform(0, 1, n_bulbs)
    phi = rng.uniform(0, 2 * np.pi, n_bulbs)
    X = np.c_[(1 - u) * np.cos(phi), (1 - u) * np.sin(phi), 2 * u]
    keypoints, keyframes, centers = {}, [], []
    for i, a in enumerate(np.linspace(0, 2 * np.pi, n_views, endpoint=False)):
        c = np.array([4 * np.cos(a), 4 * np.sin(a), 1.5])
        R, t = look_at(c)
        p = (K @ (X @ R.T + t).T).T
        uv = p[:, :2] / p[:, 2:]
        front = (X - [0, 0, 1]) @ (c - [0, 0, 1]) > -0.3  # the far side of the tree is hidden
        name = f"f{i:03d}.png"
        cv2.imwrite(str(tmp_path / name), np.zeros((H, W), np.uint8))
        keypoints[i * 3] = {b: uv[b] + rng.normal(0, noise, 2) for b in np.flatnonzero(front)}
        keyframes.append((i * 3, i * 100.0, name))
        centers.append(c)
    return keypoints, keyframes, np.array(centers)


def test_run_sfm_from_bulb_keypoints(tmp_path):
    keypoints, keyframes, truth = orbit(tmp_path)
    cams = run_sfm(keypoints, keyframes, tmp_path, tmp_path / "work")
    assert cams.n_keyframes == 40 and len(cams.poses) >= 36
    assert all(P.shape == (3, 4) for P in cams.poses.values())
    est = camera_centers(cams)
    tru = truth[[k // 3 for k in sorted(cams.poses)]]
    a, b = est - est.mean(0), tru - tru.mean(0)
    U, S, Vt = np.linalg.svd(a.T @ b)  # similarity Procrustes, proper rotation
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (a ** 2).sum()
    assert np.linalg.norm(s * a @ R - b, axis=1).max() < 0.05 * 4
    true_ups = np.array([-look_at(c)[0][1] for c in tru])  # image -y in world
    assert np.sum(camera_ups(cams) @ R * true_ups, axis=1).min() > np.cos(np.radians(2))


def test_sfm_poses_fit_the_tracker_pixels(tmp_path):
    """Triangulation reads the tracker's pixels (centres at integers) with the camera SfM fitted: noise-free bulbs
    reproject onto them, so both steps use one pixel convention."""
    keypoints, keyframes, _ = orbit(tmp_path, noise=0.0)
    cams = run_sfm(keypoints, keyframes, tmp_path, tmp_path / "work")
    decoded = []
    for b in sorted({b for kp in keypoints.values() for b in kp}):
        fr = [f for f in sorted(keypoints) if b in keypoints[f]]
        n = len(fr)
        t = Track(np.array(fr), np.array(fr, float) * 10, np.array([keypoints[f][b] for f in fr]), np.ones(n, bool),
                  np.zeros(n), np.zeros(n, bool))
        decoded.append(DecodedTrack(t, b, 0.0, 1e9, 1))
    _, fits = triangulate(observations(decoded, cams.poses), cams, 200)
    rms = np.array([f.rms_px for f in fits if f.status == "ok"])
    assert len(rms) > 150 and np.median(rms) < 0.2, np.median(rms)


def test_run_sfm_too_few_bulbs(tmp_path):
    keypoints, keyframes, _ = orbit(tmp_path, n_views=6, n_bulbs=3)
    with pytest.raises(CalibrationError, match="bulbs"):
        run_sfm(keypoints, keyframes, tmp_path, tmp_path / "work")


def _track(frames, xy, merged=None):
    n = len(frames)
    return Track(np.array(frames), np.array(frames, float) * 10, np.array(xy, float), np.ones(n, bool),
                 np.zeros(n), np.zeros(n, bool) if merged is None else np.array(merged))


def test_bulb_keypoints_labels():
    keyframes = [(0, 0.0, "a"), (2, 20.0, "b")]
    a = _track([0, 1, 2], [(1, 1), (2, 2), (3, 3)])  # decoded only in frames 0-1: its ID labels the whole track
    b = _track([0, 1, 2], [(5, 5), (6, 6), (7, 7)])  # undecoded, in both keyframes
    c = _track([0, 1], [(9, 9), (9, 9)])  # undecoded, one keyframe only: matches nothing
    d, e = _track([2], [(20, 20)]), _track([2], [(30, 30)])  # one ID twice in a keyframe: dropped there
    f = _track([0, 2], [(40, 40), (41, 41)], merged=[True, False])  # a merged blob is not an observation
    decoded = [DecodedTrack(a, 7, 0.0, 10.0, 1), DecodedTrack(d, 9, 20.0, 20.0, 1), DecodedTrack(e, 9, 20.0, 20.0, 1),
               DecodedTrack(f, 11, 0.0, 20.0, 1)]
    kp = bulb_keypoints([a, b, c, d, e, f], decoded, keyframes)
    assert sorted(kp[0]) == [7, ANON + 1] and sorted(kp[2]) == [7, 11, ANON + 1], kp
    np.testing.assert_array_equal(kp[2][7], [3, 3])
