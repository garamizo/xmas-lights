import shutil

import numpy as np
import pytest

from xmas_lights.firmware_preview import front_deg_default, main
from xmas_lights.firmware_host import build_host, bulb_fields, fastled_dir, glow, list_patterns, output, render, run


@pytest.fixture(scope="module")
def exe():
    if not shutil.which("c++"):
        pytest.skip("needs a host C++ compiler")
    if not fastled_dir().exists():
        pytest.skip("needs the FastLED source (pio pkg install -d Arduino/patterns_layered)")
    return build_host()


def test_show_selftest(exe):
    assert run(exe, "selftest").strip().endswith("selftest ok")


PATTERN_NAMES = ["stripes", "windmill", "fireworks", "spiral", "rings", "splash", "rays",
                 "candycane", "fire", "clouds", "snow", "fill"]


def test_listed_patterns_match(exe):
    assert list_patterns(exe) == PATTERN_NAMES


@pytest.mark.parametrize("name", PATTERN_NAMES)
def test_pattern_overlay_lights_and_moves(exe, name):
    f, _ = render(exe, "overlay", pattern=name, seconds=30)
    assert f.max() > 0 and (np.diff(f.astype(int), axis=0) != 0).any()


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("name", PATTERN_NAMES)
def test_pattern_power(exe, name, seed):   # 31.5 s: the outgoing pattern keeps drawing through the fade
    o = output(render(exe, "composite", pattern=name, seconds=31.5, seed=seed)[0])
    assert o.mean() <= 0.30 and o.max() <= 0.40


@pytest.mark.parametrize("name", ["windmill", "splash", "rays"])
def test_flat_patterns_follow_front(exe, name):   # rotating FRONT by 90 degrees changes the picture
    a = render(exe, "overlay", pattern=name, seconds=1, front_deg=0)[0]
    b = render(exe, "overlay", pattern=name, seconds=1, front_deg=90)[0]
    assert (a != b).any()


@pytest.mark.parametrize("name", ["fireworks", "snow"])
@pytest.mark.parametrize("fps", [10, 0.25])   # 0.25 fps: one 4 s step crosses several scheduled spawns
def test_particles_speed_independent_of_frame_rate(exe, fps, name):
    k = int(40 / fps)
    coarse = render(exe, "overlay", pattern=name, seconds=20, fps=fps)[0].astype(int)
    fine = render(exe, "overlay", pattern=name, seconds=20, fps=40)[0][::k].astype(int)
    n = min(len(coarse), len(fine))
    assert coarse[:n].max() >= 64 and fine[:n].max() >= 64   # compared frames really are lit
    assert np.abs(coarse[:n] - fine[:n]).max() <= 2   # same seed, same timestamps -> same picture


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_snow_falls(exe, seed):   # flakes move down: brightness at a bulb reaches the bulb just below it later, not earlier
    f, _ = render(exe, "overlay", pattern="snow", seconds=6, fps=20, seed=seed)
    from xmas_lights.firmware_host import _coordinates
    c = _coordinates().astype(float)
    w = f.astype(float).sum(axis=2)
    dxy = np.hypot(c[:, 0][:, None] - c[:, 0][None], c[:, 1][:, None] - c[:, 1][None])
    dz = c[:, 2][:, None] - c[:, 2][None]
    i, j = np.nonzero((dxy < 4) & (dz >= 3) & (dz <= 8))   # j lies below i
    lag = 5
    fwd = (w[:-lag, i] * w[lag:, j]).mean()
    back = (w[:-lag, j] * w[lag:, i]).mean()
    assert len(i) > 100 and fwd >= 2 * back


def test_blank_stdout_line_ignored(exe, monkeypatch):
    import xmas_lights.firmware_host as fh
    real = fh.run
    monkeypatch.setattr(fh, "run", lambda *a: "\n" + real(*a))
    assert len(fh.render(exe, "overlay", seconds=0.1)[1]) == 1  # the one start event, despite the blank line


@pytest.mark.parametrize("bad", ["nan", "inf"])
def test_render_rejects_non_finite(exe, bad, tmp_path):
    with pytest.raises(RuntimeError):
        run(exe, "render", "--layer", "overlay", "--seconds", bad, "--out", str(tmp_path / "x"))
    with pytest.raises(RuntimeError):
        run(exe, "render", "--layer", "overlay", "--seconds", "1", "--fps", bad, "--out", str(tmp_path / "x"))


def test_star_alone(exe):
    f, _ = render(exe, "star", seconds=10)
    h = bulb_fields()["h"]
    assert f[:, h < 0.9].max() == 0 and f[:, h >= 0.9].max() > 0
    assert (np.diff(f.astype(int), axis=0) != 0).any()


def test_compass_sectors(exe):
    f, _ = render(exe, "compass", seconds=0.05)
    a = np.degrees(bulb_fields()["angle"]) % 360
    sector = (((a + 22.5) // 45) % 8).astype(int)
    colours = {s: {tuple(c) for c in f[0, sector == s]} for s in range(8)}
    assert all(len(c) == 1 for c in colours.values()) and len({next(iter(c)) for c in colours.values()}) == 8
    r, g, b = next(iter(colours[0])); assert r > g and r > b   # sector 0 (+x) is red


def test_composite_never_below_glow(exe):
    f, _ = render(exe, "composite", seconds=70)
    assert (f >= glow()).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_playlist_power(exe, seed):   # a full round plus one: every transition of that order, mid-fade frames included
    f, _ = render(exe, "composite", seconds=13 * 30 + 2, fps=10, seed=seed)
    assert output(f).max() <= 0.40


def test_playlist_across_wrap_with_jitter(exe):
    _, ev = render(exe, "composite", seconds=100, start_ms=2**32 - 50_000, jitter=True)
    t = np.array([ms for _, ms in ev], dtype=np.uint64)
    gaps = np.diff(t.astype(np.int64)) % 2**32
    assert len(ev) >= 4 and ((gaps >= 30_000) & (gaps <= 30_000 + 80)).all()


def test_star_continuous_across_wrap(exe):
    f, _ = render(exe, "star", seconds=4, fps=50, start_ms=2**32 - 2000)
    g, _ = render(exe, "star", seconds=4, fps=50, start_ms=1_000_000)
    jump = lambda x: np.abs(np.diff(x.astype(int), axis=0)).max()
    assert jump(f) <= jump(g) + 2   # no bigger step at the wrap than anywhere else


def test_front_deg_default_parses():
    assert front_deg_default() == 0.0


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_preview_writes_video(exe, tmp_path):
    out = main(["stripes", "2", "--out", str(tmp_path / "p.mp4")])
    assert out.exists() and out.stat().st_size > 1000
