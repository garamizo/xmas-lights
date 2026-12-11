"""Host tests of music_layered's mic glue (`Arduino/music_layered/mic_hops.h`) through tests/mic_layered_host.cpp."""
import json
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
         "-I", str(ROOT / "Arduino/music_layered"), "-I", str(ROOT / "Arduino/music_layered"),
         "-I", str(ROOT / "Arduino/music_layered"),
         str(ROOT / "tests/mic_layered_host.cpp"), str(ROOT / "Arduino/music_layered/portal_core.cpp"),
         str(ROOT / "Arduino/music_layered/beat_tracker.cpp"), "-o", str(out)],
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


def run_json(exe, which):
    r = subprocess.run([str(exe), "json", which], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    head, body = r.stdout.split("\n", 1)
    return kv("x " + head), body.rstrip("\n")


BOARD_KEYS = {"hop_mean_ms", "hop_max_ms", "heap_free", "heap_min", "heap_largest", "stack_free", "fps",
              "draw_p99_ms", "draw_max_ms", "age_p95_ms", "overruns", "queue_peak", "stale_hops", "sends_skipped",
              "ring_overflow", "rssi", "lateness_max_ms", "uptime_s"}


def test_monitor_json_is_valid_and_complete(exes):
    h, body = run_json(exes[0], "basic")
    d = json.loads(body)  # the pattern's quote and backslash must not break it
    assert int(h["len"]) == len(body)
    assert set(d["board"]) == BOARD_KEYS
    assert {"gen", "processed", "acts", "events", "th", "level", "gain"} <= set(d)
    lay = d["layered"]
    assert set(lay) == {"pattern", "music", "live", "bpm", "bursts", "power", "level", "bright", "led", "sinric",
                        "silence_dbfs", "mic"}
    assert lay["silence_dbfs"] == -55.5
    assert lay["pattern"] == "rin_gs_" and lay["led"] == "restored" and lay["music"] is True
    assert lay["bpm"] == 121.3 and lay["bursts"] == 17 and lay["bright"] == 64
    assert lay["mic"] == {"capturing": True, "overruns": 2, "missed": 3, "init_failures": 4, "restarts": 5,
                          "front_ms": 2.5, "back_ms": 4.25, "err": "ESP_ERR_INVALID_STATE"}
    assert len(d["acts"]) == 16


def test_monitor_json_widest_values_fit_3072(exes):
    h, body = run_json(exes[0], "widest")  # 16 widest records, unterminated full-width strings
    d = json.loads(body)
    assert 0 < int(h["len"]) == len(body) < 3072
    assert d["layered"]["pattern"] == "p" * 24 and d["layered"]["led"] == "l" * 12
    assert d["layered"]["mic"]["err"] == "e" * 48 and len(d["acts"]) == 16
    assert d["layered"]["silence_dbfs"] == -999.9


def test_monitor_json_state_only_fits(exes):
    h, body = run_json(exes[0], "state")
    d = json.loads(body)
    assert d["acts"] == [] and d["events"] == [] and int(h["len"]) == len(body) < 1500


def test_monitor_json_refuses_small_buffer(exes):
    h, body = run_json(exes[0], "small")
    assert h["len"] == "0" and h["strlen"] == "0" and body == ""


def test_viewers_lifecycle(exes):
    r = subprocess.run([str(exes[0]), "viewers"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = [(l.split()[1], kv("x " + " ".join(l.split()[2:]))) for l in r.stdout.splitlines()]
    got = [(n, d["ret"], d["fds"]) for n, d in lines]
    assert got == [
        ("add5", "1", "5"), ("add7", "1", "5,7"), ("add9", "0", "5,7"),  # full: refused
        ("remove5", "-1", "7"), ("add9", "1", "7,9"),                    # 7 kept
        ("remove99", "-1", "7,9"),                                       # unknown: no-op
        ("remove7", "-1", "9"), ("add7", "1", "9,7"), ("add7again", "1", "9,7"),  # fd reuse: one entry
        ("remove9", "-1", "7"),                                          # a failed send's remove
    ]


def test_streaming_due_needs_all_three(exes):
    r = subprocess.run([str(exes[0]), "stage"], capture_output=True, text=True)
    out = {l.split()[1]: l.split()[2] for l in r.stdout.splitlines()}
    assert len(out) == 8 and [k for k, v in out.items() if v == "1"] == ["111"]
