import hashlib
import shutil

import numpy as np
import pytest

from xmas_lights.firmware_preview import front_deg_default, main
from xmas_lights.firmware_host import _coordinates, build_host, bulb_fields, fastled_dir, glow, list_patterns, output, render, run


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


LONG_S, LONG_FPS = 280, 5   # music_layered holds a pattern for a whole song (up to its 4-minute cap)


@pytest.fixture(scope="module")
def long_runs(exe):
    return {n: render(exe, "overlay", pattern=n, seconds=LONG_S, fps=LONG_FPS)[0] for n in PATTERN_NAMES}


@pytest.mark.parametrize("name", PATTERN_NAMES)
def test_pattern_long_run_lights_and_moves(long_runs, name):
    # alone for 280 s: the last 30 s still light and move, about as bright as the first 30 s (no freeze, no
    # drift to dark or white from the run length)
    f = long_runs[name].astype(int)
    k = 30 * LONG_FPS
    first, last = f[:k], f[-k:]
    assert last.max() > 0 and (np.diff(last, axis=0) != 0).any()
    ratio = last.mean() / first.mean()
    assert 0.5 <= ratio <= 2.0


def test_fill_colour_keeps_changing(long_runs):
    # one colour per 10 s fill-and-drain cycle: every cycle's colour differs from the one before, past the
    # palette's 4 entries too (it used to stay on the 4th from 40 s on)
    f = long_runs["fill"].astype(float)
    peaks = [f[(10 * c + 5) * LONG_FPS] for c in range(LONG_S // 10)]   # mid-cycle: the tree is full
    cols = [p.mean(axis=0) for p in peaks]
    assert all(c.max() > 20 for c in cols)
    for a, b in zip(cols, cols[1:]):
        assert np.abs(a - b).max() > 5
    assert len({tuple(np.round(c).astype(int)) for c in cols[4:]}) >= 3


CLOUDS_PALETTE_SEEDS = [1, 8, 20]   # one per Clouds palette (checked in test_clouds_seeds_cover_palettes)


@pytest.mark.parametrize("name, seed", [(n, s) for n in PATTERN_NAMES
                                        for s in (CLOUDS_PALETTE_SEEDS if n == "clouds" else [1, 2, 3])])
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


def test_clouds_seeds_cover_palettes(exe):   # ocean is blue-led, forest green-led, party red-led
    lead = {int(render(exe, "overlay", pattern="clouds", seconds=10, seed=s)[0].reshape(-1, 3).mean(axis=0).argmax())
            for s in CLOUDS_PALETTE_SEEDS}
    assert lead == {0, 1, 2}


@pytest.mark.parametrize("name", PATTERN_NAMES)
def test_pattern_repeats_differ(exe, name):   # parameters are randomised in start(): another seed, another look
    a = render(exe, "overlay", pattern=name, seconds=3, seed=1)[0]
    b = render(exe, "overlay", pattern=name, seconds=3, seed=2)[0]
    assert (a != b).any()


def test_playlist_particles_independent_of_frame_rate(exe):
    # seed 4 runs fireworks then snow (fade at 150 s): during the fade both draw spawns, and the frame rate
    # must not change which random numbers each spawn gets
    fine, ev = render(exe, "overlay", seconds=156, fps=40, seed=4)
    names = [n for n, _ in ev]
    assert names[4:6] == ["fireworks", "snow"] and ev[5][1] == 150_000
    coarse = render(exe, "overlay", seconds=156, fps=2, seed=4)[0].astype(int)
    fine = fine[::20].astype(int)
    assert len(coarse) == len(fine) and fine[240:].max() >= 64   # fireworks and snow frames really are lit
    assert np.abs(coarse - fine).max() <= 2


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


def test_front_deg_default_parses():   # the shipped .ino, whatever FRONT_DEG it is calibrated to
    assert np.isfinite(front_deg_default())


@pytest.mark.parametrize("text, deg", [("#define FRONT_DEG -45\n", -45.0),
                                       ("// x\n  #define FRONT_DEG 135  // tuned\n", 135.0),
                                       ("#ifndef FRONT_DEG\n#define FRONT_DEG 12.5\n#endif\n", 12.5),
                                       ("#define OTHER 3\n", 0.0)])
def test_front_deg_parser(text, deg):   # FRONT_DEG: offset from bulb 0's side, 0 when absent
    assert front_deg_default(text) == deg


def test_coordinates_bulb0_on_plus_x():   # the calibration export puts bulb 0 at azimuth 0
    x0, y0, _ = _coordinates()[0]
    assert x0 > 0 and abs(y0) <= 1


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("name", ["stripes", "playlist"])
def test_preview_writes_video(exe, tmp_path, name):
    out = main([name, "2", "--out", str(tmp_path / "p.mp4")])
    assert out.exists() and out.stat().st_size > 1000


@pytest.mark.parametrize("args", [["400"], ["nope", "2"]])
def test_preview_rejects_unknown_pattern(exe, args, capsys):   # a clean argparse error, not a RuntimeError
    with pytest.raises(SystemExit) as e:
        main(args)
    assert e.value.code == 2 and "playlist" in capsys.readouterr().err


@pytest.mark.parametrize("args, deg", [([], None), (["--front-deg", "90"], 90.0)])
def test_preview_front_deg(exe, monkeypatch, tmp_path, args, deg):
    import xmas_lights.firmware_preview as fp
    seen = {}
    monkeypatch.setattr(fp, "render", lambda *a, **k: (seen.update(k), (np.zeros((1, 1, 3), np.uint8), []))[1])
    monkeypatch.setattr(fp, "write_video", lambda frames, out, fps, front, orbit: seen.setdefault("video_front", front))
    fp.main(["playlist", "1", "--out", str(tmp_path / "p.mp4"), *args])
    want = front_deg_default() if deg is None else deg
    assert seen["front_deg"] == want and seen["video_front"] == want and seen["pattern"] is None


# Frozen before the heap levers (spec "Heap levers" 2-3): the playlist must stay byte-identical.
PLAYLIST_SHA = {
    1: "e48bc90b627e88d717c8bcb697af51971f59845bf775ec8d9f02c8395650d75e",
    7: "f31c3d6b33df342bd26059784c141b430ad3ccef7bd02b9bfe2b3ef440ff70cd",
}


@pytest.mark.parametrize("seed", [1, 7])
def test_playlist_bytes_frozen(exe, seed):  # 13 runs, every fade of the first round, across the millis() wrap
    f, ev = render(exe, "composite", seconds=400, fps=10, seed=seed, start_ms=0xFFFFFFFF - 200000)
    assert hashlib.sha256(f.tobytes() + repr(ev).encode()).hexdigest() == PLAYLIST_SHA[seed]
