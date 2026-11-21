import cv2
import numpy as np
import pytest

from xmas_lights import CalibrationError
from xmas_lights.sfm_triangulate import camera_centers, camera_ups, run_sfm

W, H, F = 640, 480, 500.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
# three faces of the unit box [-1,1]^3: corners (counter-clockwise from outside) and normals
FACES = [
    (np.array([[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1]], float), np.array([1, 0, 0])),
    (np.array([[1, 1, -1], [-1, 1, -1], [-1, 1, 1], [1, 1, 1]], float), np.array([0, 1, 0])),
    (np.array([[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float), np.array([0, 0, 1])),
]


def look_at(c):
    z = -c / np.linalg.norm(c)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ c


def render_box(tmp_path, n=40):
    rng = np.random.default_rng(0)
    tex = [cv2.resize(rng.integers(0, 256, (48, 48), dtype=np.uint8), (512, 512),
                      interpolation=cv2.INTER_CUBIC) for _ in FACES]
    src = np.float32([[0, 511], [511, 511], [511, 0], [0, 0]])
    centers, keyframes = [], []
    for i, a in enumerate(np.linspace(0, np.pi / 2, n)):
        c = np.array([6 * np.cos(a), 6 * np.sin(a), 3.0])
        R, t = look_at(c)
        img = np.zeros((H, W), np.uint8)
        for (corners, normal), tx in zip(FACES, tex):
            if normal @ (c - corners.mean(0)) <= 0:
                continue
            p = (K @ (R @ corners.T + t[:, None])).T
            dst = np.float32(p[:, :2] / p[:, 2:])
            warped = cv2.warpPerspective(tx, cv2.getPerspectiveTransform(src, dst), (W, H))
            mask = cv2.warpPerspective(np.full_like(tx, 255), cv2.getPerspectiveTransform(src, dst), (W, H))
            img[mask > 0] = warped[mask > 0]
        name = f"f{i:03d}.png"
        cv2.imwrite(str(tmp_path / name), img)
        keyframes.append((i * 3, i * 100.0, name))
        centers.append(c)
    return keyframes, np.array(centers)


def test_run_sfm_smoke(tmp_path):
    keyframes, truth = render_box(tmp_path)
    cams = run_sfm(keyframes, tmp_path, tmp_path / "work")
    assert cams.n_keyframes == 40
    assert len(cams.poses) >= 32
    assert all(P.shape == (3, 4) for P in cams.poses.values())

    est = camera_centers(cams)
    tru = truth[[k[0] // 3 for k in keyframes if k[0] in cams.poses]]
    a, b = est - est.mean(0), tru - tru.mean(0)
    # similarity Procrustes (proper rotation: the centers are coplanar, so a reflection would fit too)
    U, S, Vt = np.linalg.svd(a.T @ b)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (a ** 2).sum()
    err = np.linalg.norm(s * a @ R - b, axis=1)
    assert err.max() < 0.05 * np.linalg.norm(b, axis=1).max()

    # image -y in world: compare with the renderer's camera up after alignment
    true_ups = np.array([-look_at(c)[0][1] for c in tru])
    cos = np.sum(camera_ups(cams) @ R * true_ups, axis=1)
    assert cos.min() > np.cos(np.radians(2))


def test_run_sfm_too_few(tmp_path):
    keyframes = []
    for i in range(5):
        cv2.imwrite(str(tmp_path / f"b{i}.png"), np.zeros((H, W), np.uint8))
        keyframes.append((i, i * 100.0, f"b{i}.png"))
    with pytest.raises(CalibrationError, match="texture"):
        run_sfm(keyframes, tmp_path, tmp_path / "work")
