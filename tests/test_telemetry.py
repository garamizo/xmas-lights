"""Host tests of music_layered's LED gate (`led_gate.h`) and telemetry lines (`telemetry.h`) through
tests/telemetry_host.cpp (one scenario per run, key=value lines out)."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(not shutil.which("c++"), reason="needs a host C++ compiler")


@pytest.fixture(scope="module")
def t(tmp_path_factory):
    exe = tmp_path_factory.mktemp("telemetry") / "telemetry_host"
    subprocess.run(
        ["c++", "-std=gnu++17", "-Wall", "-Werror", "-pthread", "-I", str(ROOT / "Arduino/music_layered"),
         str(ROOT / "tests/telemetry_host.cpp"), "-o", str(exe)],
        check=True, cwd=ROOT)

    def run(scenario):
        r = subprocess.run([str(exe), scenario], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return dict(line.split("=", 1) for line in r.stdout.split() if "=" in line)
    return run


def test_gate_restored(t):
    # connect at 2 s, first power callback at 2.3 s
    assert t("gate_restored") == {"why": "restored", "decided_ms": "2300", "window_at_4s": "1", "window_at_8s": "0"}


def test_gate_no_state(t):
    o = t("gate_no_state")  # connect at 2 s, no power callback
    assert o["why"] == "no_state" and o["decided_ms"] == "7000"


def test_gate_offline(t):
    assert t("gate_offline") == {"why": "offline", "decided_ms": "60000", "window_at_70s": "1"}


def test_gate_no_alexa(t):
    assert t("gate_no_alexa") == {"why": "no_alexa", "decided_ms": "0"}


def test_gate_decides_once(t):
    assert t("gate_once")["decisions"] == "1"


def _line(o, key="line"):
    return o[key].replace("~", " ")


def test_status_line_keys_and_length(t):
    o = t("status_line")
    line = _line(o)
    assert line.startswith("s id=")
    keys = [kv.split("=")[0] for kv in line.split()[1:]]
    assert keys[:4] == ["id", "b", "up", "n"]
    for k in ("rssi", "heap", "heapmin", "big", "sinric", "power", "level", "cap", "live", "music", "pat", "fps",
              "fpsmin", "fmax", "over", "qpeak", "bursts", "sendms", "drop", "sendfail"):
        assert k in keys, k
    assert int(o["len"]) == len(line) < 400


def test_window_keeps_a_dip_in_second_3(t):
    o = t("window_dip")  # 10 seconds; second 3 has heap 41000, a 250 ms frame and 4 fps
    assert o["heap_min_10s"] == "41000" and o["frame_max"] == "250.0" and o["fps_min"] == "4.0"


def test_ring_drops_oldest(t):
    o = t("ring_overflow")  # push 40 events with up 1..40, pop all
    assert o["first_up"] == "9" and o["count"] == "32" and o["dropped"] == "8"


def test_ring_concurrent_producers(t):
    o = t("ring_threads")  # 3 threads push 10000 events each while the main thread pops
    assert int(o["popped"]) + int(o["dropped"]) == 30000 and o["order_ok"] == "1"


def test_window_counts_overrun_deltas(t):
    assert t("window_overruns")["overruns"] == "1"  # since-boot readings 5, 6, 6, ...


def test_uptime_past_49_days(t):
    assert t("long_uptime")["up"] == "4320000000"  # 50 days in ms


def test_text_values_have_no_spaces(t):
    line = _line(t("pattern_spaces"))  # pattern "candy cane twist with a very long name"
    assert line.split()[-1] == "name=candy_cane_twist_with_a" and len(line) < 400


def test_event_lines(t):
    o = t("event_lines")  # one of each kind, l0..l8
    lines = [_line(o, f"l{i}") for i in range(9)]
    assert all(line.startswith("e id=") for line in lines)
    tail = [line.split()[5:] for line in lines]
    assert tail[0] == ["ev=boot", "rr=power_on", "prev_stage=streaming", "prev_up=43"]
    assert tail[1] == ["ev=led", "why=restored", "power=0", "level=80", "pwr_ms=310", "lvl_ms=-"]
    assert tail[2] == ["ev=alexa", "power=1", "level=50", "win=0"]
    assert tail[3] == ["ev=sinric", "link=1"]
    assert tail[4] == ["ev=wifi", "link=0", "reason=201"]
    assert tail[5] == ["ev=server", "ok=1"]
    assert tail[6] == ["ev=audio", "live=1", "gen=3"]
    assert tail[7] == ["ev=music", "on=1"]
    assert tail[8] == ["ev=pattern", "name=rings"]


def test_boot_without_previous_record(t):
    assert _line(t("boot_first")).split()[5:] == ["ev=boot", "rr=power_on", "prev_stage=-", "prev_up=-"]


def test_line_that_does_not_fit_is_refused(t):
    assert t("too_small")["n"] == "-1"


def test_first_second_of_a_link_sends_one_line(t):
    # lwIP keeps 3 packets while it looks up the PC's address and drops the rest: the first tick of each link
    # (boot, a reconnect, even one shorter than a tick) sends one line, the status line if due, else one event.
    assert t("pacer")["plan"] == "0.0,1.0,8.0,8.1,0.0,0.1,8.0,1.0"
