"""Host tests of music_layered's mic glue (`Arduino/music_layered/mic_hops.h`) through tests/mic_layered_host.cpp."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(not shutil.which("c++"), reason="needs a host C++ compiler")

KHOP = 220


def build(out, *flags):
    subprocess.run(
        ["c++", "-std=c++17", "-Wall", "-Werror", *flags,
         "-I", str(ROOT / "Arduino/music_3d"), "-I", str(ROOT / "Arduino/music_portal"),
         "-I", str(ROOT / "Arduino/music_layered"),
         str(ROOT / "tests/mic_layered_host.cpp"), str(ROOT / "Arduino/music_portal/portal_core.cpp"),
         str(ROOT / "Arduino/music_3d/beat_tracker.cpp"), "-o", str(out)],
        check=True, cwd=ROOT)
    return out


@pytest.fixture(scope="module")
def exes(tmp_path_factory):
    d = tmp_path_factory.mktemp("mic_layered")
    return build(d / "host", "-O1"), build(d / "host_gain", "-O1", "-DMIC_GAIN_DB=20")


def kv(line):
    return {k: v for k, v in (p.split("=", 1) for p in line.split()[1:] if "=" in p)}


def hops(exe, script):
    r = subprocess.run([str(exe), "hops"], input=script, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return [{k: int(v) for k, v in kv(line).items()} for line in r.stdout.splitlines()]


def test_sample_scale(exes):
    out = hops(exes[0], "hop 10000 0 0 2147483392\nhop 20000 0 0 -2147483648\nhop 30000 0 0 74496\n")
    assert [o["x0"] for o in out] == [32767, -32768, 1]
    assert all(o["xlast"] == o["x0"] for o in out)


def test_positions_without_gaps(exes):
    out = hops(exes[0], "hop 10000 0 0 0\nhop 20000 0 0 0\nhop 30000 0 0 0\n")
    assert [o["end_pos"] for o in out] == [220, 440, 660]
    assert all(o["lost"] == 0 and o["gen"] == 1 for o in out)
    assert all(o["arrival"] == o["t_end"] for o in out)
    assert [o["t_end"] for o in out] == [10000, 20000, 30000]


def test_gap_uses_capture_times(exes):
    out = hops(exes[0], "hop 10000 0 0 0\nhop 40000 1 220 0\n")
    assert out[1]["lost"] == (30000 * 22000 // 1_000_000) - KHOP == 440
    assert out[1]["end_pos"] == 220 + 440 + KHOP  # += lost + 220 = 660 after the first 220


def test_gap_counted_exceeds_times(exes):
    out = hops(exes[0], "hop 10000 0 0 0\nhop 20000 1 1000 0\n")
    assert out[1]["lost"] == 1000
    assert out[1]["end_pos"] == 220 + 1000 + KHOP


def test_end_pos_wraps(exes):
    start = 2**32 - KHOP
    out = hops(exes[0], f"start {start}\nhop 10000 0 0 0\nhop 20000 0 0 0\n")
    assert out[0]["end_pos"] == 0
    assert out[1]["end_pos"] == KHOP


def test_fixed_gain_config(exes):
    d = {}
    for exe in exes:
        r = subprocess.run([str(exe), "gain"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        lines = r.stdout.splitlines()
        d[exe.name] = (kv("x " + lines[0]), kv("x " + lines[1]))
    cfg, fr = d["host"]
    assert cfg["agc"] == "1"
    cfg, fr = d["host_gain"]
    assert cfg["agc"] == "0" and float(cfg["fixed_gain_db"]) == 20.0
    assert float(fr["gain_db"]) == 20.0
