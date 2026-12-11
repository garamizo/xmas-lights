import json
from pathlib import Path

import numpy as np
import pycolmap
import pytest
from synth import make_scene, project, render_video

from xmas_lights import CalibrationError, cli, export
from xmas_lights.blinkcode import SLOT_MS, WORD_SLOTS
from xmas_lights.export import normalize, update_header
from xmas_lights.sfm_triangulate import Cameras

HEADER = Path(__file__).parents[1] / "Arduino" / "music_layered" / "coordinates.h"


def make_tree(tmp, n_leds, n_sketch=None):
    h = tmp / "Arduino" / "music_layered" / "coordinates.h"
    h.parent.mkdir(parents=True)
    h.write_text(HEADER.read_text().replace("#define NUM_LEDS    450", f"#define NUM_LEDS    {n_leds}"))
    sketch = tmp / "Arduino" / "calibrate_blinker" / "calibrate_blinker.ino"
    sketch.parent.mkdir(parents=True)
    sketch.write_text(f"#ifndef LED_COUNT\n#define LED_COUNT {n_sketch or n_leds}\n#endif\n")
    return h


def stub_sfm(monkeypatch, scene):
    def run_sfm(keypoints, keyframes, image_dir, work_dir):
        w, h = scene.size
        cam = pycolmap.Camera.create_from_model_name(1, "SIMPLE_RADIAL", scene.K[0, 0], w, h)
        cam.params = [scene.K[0, 0], w / 2 + 0.5, h / 2 + 0.5, 0.0]  # synth pixel centres at integers; COLMAP's at +0.5
        return Cameras(cam, {k: scene.poses[k] for k, _, _ in keyframes}, len(keyframes))
    monkeypatch.setattr(cli, "run_sfm", run_sfm)


def render(tmp_path_factory, name, **kw):
    tmp = tmp_path_factory.mktemp(name)
    room = kw.pop("room", False)
    scene = make_scene(**kw)
    render_video(scene, tmp / "v.mp4", distractor=True, room=room)
    return scene, tmp


def ok_mask(video):
    res = json.loads((video.parent / "v_calib" / "results.json").read_text())
    return np.array([b["status"] == "ok" for b in res["bulbs"]])


def best_z_rotation(a, b):
    """Rotation about z (applied to a) that best matches b, both (N, 3)."""
    U, _, Vt = np.linalg.svd(a[:, :2].T @ b[:, :2])
    R2 = U @ np.diag([1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return a @ np.block([[R2, np.zeros((2, 1))], [np.zeros((1, 2)), np.ones((1, 1))]])


def header_cart(text, n):
    body = text[text.index("cartesian[NUM_LEDS][3] = {") :].split("};")[0]
    rows = [r.strip(" {},") for r in body.splitlines()[1:]]
    return np.array([[int(v) for v in r.split(",")] for r in rows[:n]], float)


@pytest.fixture(scope="module")
def full_orbit(tmp_path_factory):
    return render(tmp_path_factory, "full", n_bulbs=100, seconds=30, orbit_deg=360)


@pytest.fixture(scope="module")
def half_orbit(tmp_path_factory):
    return render(tmp_path_factory, "half", n_bulbs=100, seconds=30, orbit_deg=150)


def test_cli_full_orbit_writes_header(full_orbit, tmp_path, monkeypatch):
    scene, vdir = full_orbit
    stub_sfm(monkeypatch, scene)
    h = make_tree(tmp_path, 100)
    old = h.read_text()
    video = vdir / "v.mp4"
    assert cli.main([str(video), "--header", str(h)]) == 0
    assert h.with_suffix(".h.bak").read_text() == old
    ok = ok_mask(video)
    # the spiral's crowded top: touching neighbours are merged (no colour), traded for no wrong IDs
    assert ok.mean() >= 0.85
    new = h.read_text()
    tail = old.index("class AngularPattern")
    assert new[new.index("class AngularPattern") :] == old[tail:]
    # truth normalized the same way: same rotation (identity up to heading) and same bulb set
    _, T = normalize(np.where(ok[:, None], scene.points, np.nan), np.eye(3))
    truth = scene.points @ T[:3, :3].T + T[:3, 3]
    got = best_z_rotation(header_cart(new, 100), truth)
    err = np.linalg.norm(got - truth, axis=1)[ok]
    assert np.quantile(err, 0.95) <= 3, np.sort(err)[-10:]
    x0, y0, _ = header_cart(new, 100)[0]   # bulb 0 defines +x
    assert x0 > 0 and abs(y0) <= 1


def test_cli_half_orbit_exit_2(half_orbit, tmp_path, monkeypatch, capsys):
    scene, vdir = half_orbit
    stub_sfm(monkeypatch, scene)
    h = make_tree(tmp_path, 100)
    old = h.read_bytes()
    video = vdir / "v.mp4"
    assert cli.main([str(video), "--header", str(h)]) == 2
    assert "  FAIL camera azimuth coverage" in capsys.readouterr().out  # ASCII: stdout may not be UTF-8
    assert h.read_bytes() == old
    out = vdir / "v_calib"
    for name in ("coordinates_snippet.h", "report.png", "results.json", "results.npz"):
        assert (out / name).exists(), name
    assert cli.main([str(video), "--header", str(h), "--force"]) == 0
    assert h.read_bytes() != old


def test_cli_count_mismatch_not_forced(tmp_path, capsys):
    h = make_tree(tmp_path, 401, n_sketch=100)
    old = h.read_bytes()
    assert cli.main([str(tmp_path / "missing.mp4"), "--header", str(h), "--force"]) == 1
    assert h.read_bytes() == old
    err = capsys.readouterr().err
    assert "401" in err and "100" in err


def test_cli_too_many_bulbs(tmp_path, capsys):
    h = make_tree(tmp_path, 513)
    assert cli.main([str(tmp_path / "missing.mp4"), "--header", str(h), "--force"]) == 1
    assert "512" in capsys.readouterr().err


def test_cli_malformed_header_before_video(tmp_path, capsys):
    h = make_tree(tmp_path, 100)
    text = h.read_text()
    arr = text[text.index("const int8_t cartesian") : text.index("};") + 2]
    h.write_text(text.replace(arr, arr + "\n" + arr))
    assert cli.main([str(tmp_path / "missing.mp4"), "--header", str(h), "--force"]) == 1
    err = capsys.readouterr().err
    assert "cartesian" in err and "missing.mp4" not in err


def test_cli_sketch_missing_says_where(tmp_path, capsys):
    h = tmp_path / "coordinates.h"
    h.write_text(HEADER.read_text())
    assert cli.main([str(tmp_path / "missing.mp4"), "--header", str(h)]) == 1
    err = capsys.readouterr().err
    assert "calibrate_blinker.ino" in err and "--header must point into" in err


def test_cli_header_inside_output_dir_refused(tmp_path, capsys):
    out = tmp_path / "take_calib"
    h = make_tree(out, 100)
    assert cli.main([str(tmp_path / "take.mp4"), "--header", str(h)]) == 1
    assert "inside the output dir" in capsys.readouterr().err
    assert h.exists()


def test_cli_unopenable_video_keeps_previous_output(tmp_path, capsys):
    out = tmp_path / "take_calib"
    out.mkdir()
    (out / "results.json").write_text("{}")
    assert cli.main([str(tmp_path / "take.mvo")]) == 1
    assert "cannot open video" in capsys.readouterr().err
    assert (out / "results.json").exists()


def test_crlf_header_preserved(tmp_path):
    h = tmp_path / "coordinates.h"
    old = HEADER.read_bytes().replace(b"\n", b"\r\n")
    h.write_bytes(old)
    export.write_header_atomic(h, update_header(cli._read(h), np.zeros((450, 3), np.int8), 100, 70))
    new = h.read_bytes()
    assert new[: new.index(b"const float height")] == old[: old.index(b"const float height")]
    assert new[new.index(b"class AngularPattern") :] == old[old.index(b"class AngularPattern") :]


def test_cli_int8_overflow_writes_diagnostics(full_orbit, tmp_path, monkeypatch, capsys):
    scene, vdir = full_orbit
    stub_sfm(monkeypatch, scene)
    real = cli.triangulate

    def far_bulb(*a):
        pts, fits = real(*a)
        i = next(i for i, f in enumerate(fits) if f.status == "ok")
        pts[i, :2] += 10  # tree height ~2 -> ~700 tree units sideways
        return pts, fits
    monkeypatch.setattr(cli, "triangulate", far_bulb)
    h = make_tree(tmp_path, 100)
    old = h.read_bytes()
    video = vdir / "v.mp4"
    assert cli.main([str(video), "--header", str(h), "--force"]) == 1
    assert "reflection" in capsys.readouterr().err
    assert h.read_bytes() == old
    out = vdir / "v_calib"
    for name in ("report.png", "results.json", "results.npz"):
        assert (out / name).exists(), name


def test_update_header_internal_error(monkeypatch):
    calls = []
    real = export._outside

    def corrupt(text, spans):
        calls.append(1)
        return real(text, spans) + (["changed"] if len(calls) > 1 else [])
    monkeypatch.setattr(export, "_outside", corrupt)
    with pytest.raises(CalibrationError, match="internal error"):
        update_header(HEADER.read_text(), np.zeros((450, 3), np.int8), 100, 70)


def test_cli_sfm_failure_message(full_orbit, tmp_path, monkeypatch, capsys):
    _, vdir = full_orbit

    def fail(*a):
        raise CalibrationError("too few decoded bulbs shared between keyframes")
    monkeypatch.setattr(cli, "run_sfm", fail)
    assert cli.main([str(vdir / "v.mp4")]) == 1
    err = capsys.readouterr().err
    assert "bulbs" in err and "Traceback" not in err


@pytest.mark.slow
def test_cli_real_sfm_handoff(tmp_path_factory):
    scene, vdir = render(tmp_path_factory, "room", n_bulbs=50, seconds=20, orbit_deg=120, room=True)
    video = vdir / "v.mp4"
    # gates run over the default 450 IDs, so the reconstructed gate fails without --header
    assert cli.main([str(video)]) in (0, 2)
    ok = ok_mask(video)[:50]
    # denominator: bulbs in frame for one full word, as the back of the cone hides some for the whole 120 deg walk
    vis = np.array([project(scene, k)[1] for k in range(len(scene.t_ms))])
    n = int(np.ceil(WORD_SLOTS * SLOT_MS * 30 / 1000))
    seen = (np.apply_along_axis(np.convolve, 0, vis, np.ones(n), "valid") == n).any(0)
    assert ok[seen].mean() >= 0.8, (ok.sum(), seen.sum())
    pts = np.load(vdir / "v_calib" / "results.npz")["points_tree"][:50][ok]
    # similarity-align the truth onto the tree-unit points, so errors are in tree units
    a, b = scene.points[ok] - scene.points[ok].mean(0), pts - pts.mean(0)
    U, S, Vt = np.linalg.svd(a.T @ b)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    s = (S * np.diag(D)).sum() / (a ** 2).sum()
    err = np.linalg.norm(s * a @ (U @ D @ Vt) - b, axis=1)
    assert np.quantile(err, 0.95) <= 5, np.sort(err)[-10:]
