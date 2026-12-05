import shutil

import numpy as np
import pytest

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


def test_list(exe):
    assert list_patterns(exe) == ["solid"]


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
