import os
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from xmas_lights import CalibrationError
from xmas_lights import export
from xmas_lights.export import (
    face_x,
    heading_warning,
    coverage_deg,
    evaluate_gates,
    gap_fill,
    normalize,
    orient,
    parse_num_leds,
    snippet,
    to_int8,
    tree_dims,
    update_header,
    write_header_atomic,
)
from xmas_lights.sfm_triangulate import BulbFit

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "Arduino" / "music_layered" / "coordinates.h"
SKETCH = ROOT / "Arduino" / "calibrate_blinker" / "calibrate_blinker.ino"


def cone(levels=20, per_ring=20, h=2.0, r=0.7):
    """Symmetric rings from base (z=0) to apex (z=h), plus the apex (repeated so the 99.9 % quantile is it)."""
    pts = []
    for z in np.linspace(0, h, levels, endpoint=False):
        rad = r * (1 - z / h)
        a = np.linspace(0, 2 * np.pi, per_ring, endpoint=False)
        pts += list(np.c_[rad * np.cos(a), rad * np.sin(a), np.full(per_ring, z)])
    return np.array(pts + [[0, 0, h]] * 3)


def circle_cams(n=40, radius=3.0, z=1.0, span=2 * np.pi):
    a = np.linspace(0, span, n, endpoint=False)
    centers = np.c_[radius * np.cos(a), radius * np.sin(a), np.full(n, z)]
    ups = np.tile([0, 0, 1.0], (n, 1)) + 0.05 * np.random.default_rng(0).normal(size=(n, 3))
    return centers, ups


def test_orient_recovers_tilt():
    Q = Rotation.random(random_state=3).as_matrix()
    off = np.array([5.0, -2.0, 7.0])
    pts, (centers, ups) = cone(), circle_cams()
    pts_w, centers_w, ups_w = pts @ Q.T + off, centers @ Q.T + off, ups @ Q.T
    pts_w[[3, 50]] = np.nan
    R, warning = orient(pts_w, centers_w, ups_w)
    assert warning is None
    axis = Q @ [0, 0, 1.0]
    assert np.degrees(np.arccos(np.clip(R[2] @ axis, -1, 1))) < 2
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
    tree, T = normalize(pts_w, R)
    assert np.isnan(tree[[3, 50]]).all()
    assert np.allclose((T[:3, :3] @ pts_w[0] + T[:3, 3]), tree[0])
    tree[[3, 50]] = 0
    cart = to_int8(tree)
    assert -1 <= cart[:20, 2].min() and cart[:20, 2].max() <= 1  # base ring
    assert 99 <= cart[-1, 2] <= 101  # apex
    assert np.abs(cart[-1, :2]).max() <= 2


def test_face_x_turns_point_onto_plus_x():   # bulb 0 defines the x axis; only a turn about z
    T = np.eye(4)
    T[:3, :3] = 2 * Rotation.from_euler("z", 30, degrees=True).as_matrix()
    T[:3, 3] = [1.0, 2.0, 3.0]
    w = np.array([3.0, -1.0, 5.0])
    p = T[:3, :3] @ w + T[:3, 3]
    T2 = face_x(T, p)
    q = T2[:3, :3] @ w + T2[:3, 3]
    assert q[1] == pytest.approx(0, abs=1e-9) and q[0] > 0
    assert q[2] == pytest.approx(p[2]) and np.hypot(*q[:2]) == pytest.approx(np.hypot(*p[:2]))
    assert np.allclose(T2[2], T[2]) and np.isclose(np.linalg.det(T2[:3, :3]), np.linalg.det(T[:3, :3]))


def test_face_x_point_on_axis_keeps_heading():
    T = np.eye(4)
    assert np.array_equal(face_x(T, np.array([0.0, 0.0, 4.0])), T)


def test_heading_warning():   # bulb 0 sets the x axis: say when it is a poor reference
    a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    pts = np.c_[20 * np.cos(a), 20 * np.sin(a), np.linspace(0, 100, 20)]
    ok = np.zeros(20, bool)
    assert heading_warning(pts, ok) is None
    assert "not reconstructed" in heading_warning(pts, np.r_[True, ok[1:]])
    near = pts.copy()
    near[0, :2] = [3.0, 0.0]
    assert "close to the vertical axis" in heading_warning(near, ok)


def test_orient_warns_on_disagreement():
    pts, (centers, ups) = cone(), circle_cams()
    tilt = Rotation.from_euler("x", 30, degrees=True).as_matrix()
    R, warning = orient(pts, centers @ tilt.T, ups)
    assert isinstance(warning, str)
    # keeps the camera-path axis
    assert np.degrees(np.arccos(abs(R[2] @ (tilt @ [0, 0, 1.0])))) < 1


def test_orient_too_few_points():
    pts = np.full((50, 3), np.nan)
    pts[:5] = np.random.default_rng(1).normal(size=(5, 3))
    centers, ups = circle_cams()
    with pytest.raises(CalibrationError, match="too few bulbs reconstructed"):
        orient(pts, centers, ups)
    with pytest.raises(CalibrationError, match="too few bulbs reconstructed"):
        normalize(pts, np.eye(3))
    flat = np.c_[np.random.default_rng(2).normal(size=(20, 2)), np.zeros(20)]
    with pytest.raises(CalibrationError, match="too few bulbs reconstructed"):
        normalize(flat, np.eye(3))


def test_tree_dims_ignores_filled():
    cart = to_int8(cone(h=100, r=36))
    rec = np.ones(len(cart), bool)
    h, d = tree_dims(cart, rec)
    assert h == 100 and 60 < d <= 72
    far = np.tile(np.array([[120, 0, 0]], np.int8), (50, 1))
    h2, d2 = tree_dims(np.r_[cart, far], np.r_[rec, np.zeros(50, bool)])
    assert (h2, d2) == (h, d)


def test_coverage_deg():
    half, _ = circle_cams(n=19, span=np.pi + np.pi / 18)  # 0..180 deg
    assert abs(coverage_deg(half) - 180) < 1
    full, _ = circle_cams()
    assert coverage_deg(full) > 350


def test_gap_fill_rules():
    rng = np.random.default_rng(4)
    pts = rng.normal(size=(100, 3))
    pts[10:12] = np.nan  # gap 2
    pts[20:25] = np.nan  # gap 5
    pts[49] = np.nan  # strip end
    pts[50:100] = np.nan  # empty strip
    out, filled, flagged = gap_fill(pts)
    assert np.isfinite(out).all()
    assert np.allclose(out[10], pts[9] + (pts[12] - pts[9]) / 3)
    assert np.allclose(out[11], pts[9] + 2 * (pts[12] - pts[9]) / 3)
    assert filled[10:12].all() and not flagged[10:12].any()
    assert filled[20:25].all() and flagged[20:25].all()
    assert np.allclose(out[49], pts[48]) and filled[49] and not flagged[49]
    assert flagged[50:].all() and filled[50:].all()
    assert np.allclose(out[50:], np.nanmedian(pts, axis=0))  # no leak from strip 0's end
    assert filled.sum() == 2 + 5 + 1 + 50 and not filled[:10].any()


def ok_fits(n, rms=1.0):
    return [BulbFit("ok", 5, rms, 30.0) for _ in range(n)]


def strand(n=50, jumps=0):
    steps = np.tile([1.0, 0, 0], (n, 1))
    steps[1 : 1 + 2 * jumps : 2] *= 10  # isolated 10x steps
    return np.cumsum(steps, axis=0)


def gates(fits, pts, cov):
    return {name: ok for name, ok, _ in evaluate_gates(fits, pts, cov)}


def test_gate_message_does_not_round_up_to_the_limit():
    fits = ok_fits(1000)
    for i in range(301):
        fits[i] = BulbFit("missing", 0, np.nan, 0.0)
    pts = strand(1000)
    pts[:301] = np.nan
    ok, msg = next((o, m) for n, o, m in evaluate_gates(fits, pts, 300.0) if n == "reconstructed")
    assert not ok and "69.9%" in msg, msg


def test_gates():
    pts = strand(100)
    good = gates(ok_fits(100), pts, 300.0)
    assert len(good) == 4 and all(good.values())

    fits = ok_fits(100)
    for i in range(31):
        fits[i] = BulbFit("missing" if i % 2 else "ambiguous", 0, np.nan, 0.0)
    pts_m = pts.copy()
    pts_m[:31] = np.nan
    names = list(good)
    assert gates(fits, pts_m, 300.0)[names[0]] is False  # 69 % reconstructed
    fits[30], pts_m[30] = BulbFit("ok", 5, 1.0, 30.0), pts[30]
    assert gates(fits, pts_m, 300.0)[names[0]] is True  # exactly 70 %
    assert gates(ok_fits(100, rms=2.5), pts, 300.0)[names[1]] is False
    assert gates(ok_fits(100), pts, 269.0)[names[2]] is False
    assert gates(ok_fits(50), strand(50, jumps=1), 300.0)[names[3]] is True  # 48/49
    assert gates(ok_fits(50), strand(50, jumps=5), 300.0)[names[3]] is False  # 44/49


def test_to_int8_range():
    with pytest.raises(CalibrationError, match="bulbs 1 fall outside.*reflection"):
        to_int8(np.array([[0, 0, 1], [0, 0, 128.4]]))
    with pytest.raises(CalibrationError):
        to_int8(np.array([[0, np.nan, 1]]))
    out = to_int8(np.array([[-128, 0.4, 126.6]]))
    assert out.dtype == np.int8 and out.tolist() == [[-128, 0, 127]]


def test_parse_num_leds():
    assert parse_num_leds(HEADER.read_text()) == 450
    assert parse_num_leds(SKETCH.read_text(), "LED_COUNT") == 450
    with pytest.raises(CalibrationError):
        parse_num_leds("int x;")


def test_update_header_real_file():
    text = HEADER.read_text()
    cart = to_int8(np.random.default_rng(5).integers(-128, 128, size=(450, 3)))
    new = update_header(text, cart, 98, 64.5)
    tail = text.index("class AngularPattern")
    assert new[new.index("class AngularPattern") :] == text[tail:]
    assert "const float height = 98;" in new and "const float diameter = 64.5;" in new
    assert new.startswith("#define NUM_LEDS    450")
    body = new[new.index("cartesian[NUM_LEDS][3] = {") :].split("};")[0]
    rows = body.splitlines()[1:]
    assert rows[0] == "    {%d, %d, %d}," % tuple(cart[0])
    assert rows[-1] == "    {%d, %d, %d}" % tuple(cart[-1])
    assert len(rows) == 450
    assert update_header(new, cart, 98, 64.5) == new
    assert "const int8_t cartesian[NUM_LEDS][3]" in snippet(cart, 98, 64.5)


def test_update_header_rejects_bad_structure():
    text = HEADER.read_text()
    cart = np.zeros((450, 3), np.int8)
    arr = text[text.index("const int8_t cartesian") : text.index("};") + 2]
    no_diameter = re.sub(r"const float diameter\s*=[^;]*;", "", text)
    assert no_diameter != text
    bad = [
        text.replace("NUM_LEDS    450", "NUM_LEDS    449"),
        text.replace(arr, arr + "\n" + arr),
        no_diameter,
    ]
    for b in bad:
        with pytest.raises(CalibrationError):
            update_header(b, cart, 100, 70)


def test_write_header_atomic(tmp_path):
    path = tmp_path / "coordinates.h"
    shutil.copy(HEADER, path)
    old = path.read_text()
    write_header_atomic(path, "new text\n")
    assert path.read_text() == "new text\n"
    assert (tmp_path / "coordinates.h.bak").read_text() == old


def _raise(*a, **k):
    raise OSError("boom")


@pytest.mark.parametrize("target", ["write", "fsync", "copy2", "replace"])
def test_write_header_atomic_failures(tmp_path, monkeypatch, target):
    path = tmp_path / "coordinates.h"
    shutil.copy(HEADER, path)
    old = path.read_text()
    monkeypatch.setattr(export.shutil if target == "copy2" else export.os, target, _raise)
    with pytest.raises(CalibrationError):
        write_header_atomic(path, "new text\n")
    monkeypatch.undo()
    assert path.read_text() == old
    assert sorted(p.name for p in tmp_path.iterdir() if p.name != "coordinates.h.bak") == ["coordinates.h"]
