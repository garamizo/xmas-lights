import numpy as np
import pycolmap

from xmas_lights.sfm_triangulate import Cameras, observations, triangulate
from xmas_lights.track_decode import DecodedTrack, Track

W, H = 1920, 1080


def make_camera():
    cam = pycolmap.Camera.create_from_model_name(1, "SIMPLE_RADIAL", 1000.0, W, H)
    cam.params = [1000.0, W / 2, H / 2, 0.05]
    return cam


def look_at(c):
    z = -c / np.linalg.norm(c)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return np.hstack([R, (-R @ c)[:, None]])


def arc_cameras(n=30, span_deg=120.0):
    angles = np.radians(np.linspace(0, span_deg, n))
    poses = {10 * i: look_at(np.array([6 * np.cos(a), 6 * np.sin(a), 1.0])) for i, a in enumerate(angles)}
    return Cameras(make_camera(), poses, n)


def project(cams, frame, X):
    P = cams.poses[frame]
    return cams.camera.img_from_cam((P[:, :3] @ X + P[:, 3])[None])[0]


def views(cams, X, rng, track=0, outliers=0.1, frames=None):
    out = []
    for f in frames if frames is not None else cams.poses:
        xy = project(cams, f, X) + rng.normal(0, 0.5, 2)
        if rng.random() < outliers:
            a = rng.uniform(0, 2 * np.pi)
            xy += 30 * np.array([np.cos(a), np.sin(a)])
        out.append((f, track, *xy))
    return out


def test_triangulate_accuracy():
    rng = np.random.default_rng(1)
    cams = arc_cameras()
    pts = rng.uniform(-1.5, 1.5, (100, 3))
    obs = {i: views(cams, X, rng) for i, X in enumerate(pts)}
    xyz, fits = triangulate(obs, cams, 100)
    assert all(f.status == "ok" for f in fits)
    assert np.abs(xyz - pts).max() < 0.01
    assert max(f.rms_px for f in fits) < 1.0
    assert min(f.max_angle_deg for f in fits) >= 10


def test_triangulate_rejects_weak_geometry():
    rng = np.random.default_rng(2)
    cams = arc_cameras()  # neighbours are 120/29 ~ 4.1 deg apart
    narrow = arc_cameras(n=3, span_deg=2.0)  # 3 cameras 1 deg apart
    X = np.array([0.3, -0.2, 0.5])
    xyz, fits = triangulate({0: views(narrow, X, rng, outliers=0)}, narrow, 1)
    assert fits[0].status == "missing" and np.isnan(xyz[0]).all()

    # a point behind every camera: X/z with z < 0 equals (-X)/(-z), so project -X_cam
    B = np.array([12.5, 21.7, 1.0])  # behind the middle of the arc, far enough to be behind all
    obs = []
    for f, P in cams.poses.items():
        Xc = P[:, :3] @ B + P[:, 3]
        assert Xc[2] < 0
        obs.append((f, 0, *cams.camera.img_from_cam(-Xc[None])[0]))
    xyz, fits = triangulate({0: obs}, cams, 1)
    assert fits[0].status == "missing" and np.isnan(xyz[0]).all()


def test_triangulate_missing_and_ambiguous():
    rng = np.random.default_rng(3)
    cams = arc_cameras()
    frames = sorted(cams.poses)
    X = np.array([0.2, 0.1, 0.4])
    # a reflection: a second track 0.5 away, seen by fewer views
    obs = {1: views(cams, X, rng, track=0, outliers=0, frames=frames[:20])
           + views(cams, X + [0.5, 0, 0], rng, track=1, outliers=0, frames=frames[20:])}
    xyz, fits = triangulate(obs, cams, 2)
    assert fits[0].status == "missing" and np.isnan(xyz[0]).all()
    assert fits[1].status == "ambiguous" and np.isnan(xyz[1]).all()


def test_reflection_with_coincidental_inlier_is_ambiguous():
    rng = np.random.default_rng(5)
    cams = arc_cameras()
    frames = sorted(cams.poses)
    X = np.array([0.2, 0.1, 0.4])
    refl = views(cams, X + [0.5, 0, 0], rng, track=1, outliers=0, frames=frames[15:])
    refl[5] = views(cams, X, rng, track=1, outliers=0, frames=[refl[5][0]])[0]  # lands on the real bulb once
    xyz, (fit,) = triangulate({0: views(cams, X, rng, track=0, outliers=0, frames=frames[:15]) + refl}, cams, 1)
    assert fit.status == "ambiguous" and np.isnan(xyz[0]).all()


def test_observations_keep_unreadable_colour():
    """NaN colour only means the colour was unreadable: the centroid is still a valid observation.
    A merged blob's centroid sits between two bulbs: not an observation."""
    n = 4

    def obs_frames(merged):
        track = Track(frames=np.arange(n), t_ms=100.0 * np.arange(n), xy=np.zeros((n, 2)), detected=np.ones(n, bool),
                      intensity=np.array([1.0, np.nan, 1.0, 1.0]), merged=np.array(merged))
        return [o[0] for o in observations([DecodedTrack(track, 0, 0.0, 900.0, 1)], range(n))[0]]

    assert obs_frames([False] * 4) == [0, 1, 2, 3]
    assert obs_frames([False, True, False, False]) == [0, 2, 3]


def test_observations_respects_span_and_detection():
    n = 10
    track = Track(frames=np.arange(n), t_ms=100.0 * np.arange(n), xy=np.arange(2 * n, dtype=float).reshape(n, 2),
                  detected=np.array([True] * 5 + [False] + [True] * 4), intensity=np.ones(n),
                  merged=np.zeros(n, bool))
    decoded = [DecodedTrack(track, 7, 200.0, 800.0, 2), DecodedTrack(track, 9, 0.0, 900.0, 1)]
    obs = observations(decoded, [0, 2, 5, 6, 8, 9])
    assert obs[7] == [(2, 0, 4.5, 5.5), (6, 0, 12.5, 13.5), (8, 0, 16.5, 17.5)]  # COLMAP pixel centres (+0.5)
    assert [o[0] for o in obs[9]] == [0, 2, 6, 8, 9] and all(o[1] == 1 for o in obs[9])


def test_rms_px_is_1080p_equivalent():
    rng = np.random.default_rng(4)
    cams = arc_cameras()
    o = views(cams, np.array([0.1, 0.2, 0.3]), rng)
    s = 720 / 1080
    small = Cameras(pycolmap.Camera.create_from_model_name(1, "SIMPLE_RADIAL", 1000.0 * s, 1280, 720), cams.poses, 30)
    small.camera.params = [1000.0 * s, W * s / 2, H * s / 2, 0.05]
    _, (big,) = triangulate({0: o}, cams, 1)
    _, (sm,) = triangulate({0: [(f, k, x * s, y * s) for f, k, x, y in o]}, small, 1)
    assert big.status == sm.status == "ok" and np.isclose(sm.rms_px, big.rms_px)
