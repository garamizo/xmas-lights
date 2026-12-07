"""Host tests of Arduino/common/alexa.h against recording stubs (tests/alexa_stubs)."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(not shutil.which("c++"), reason="needs a host C++ compiler")


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    exe = tmp_path_factory.mktemp("alexa") / "alexa_host"
    subprocess.run(
        ["c++", "-std=gnu++17", "-Wall", "-I", str(ROOT / "tests/alexa_stubs"),
         str(ROOT / "tests/alexa_host.cpp"), "-o", str(exe)],
        check=True, cwd=ROOT)

    def run(scenario):
        r = subprocess.run([str(exe), scenario], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return dict(line.split("=", 1) for line in r.stdout.split() if "=" in line)
    return run


def test_state_only_never_touches_fastled(host):
    o = host("state_only")
    assert [o["b0"], o["b1"], o["b2"], o["b3"]] == ["0", "25", "32", "32"]
    assert o["fastled_calls"] == "0"
    assert (o["stack"], o["core"], o["prio"]) == ("8192", "0", "1")


def test_legacy_sets_fastled(host):
    o = host("legacy")
    assert o["fastled"] == "102"
    assert o["wifi_begin"] == "1"
    assert o["stack"] == "16384"


def test_begin_sinric_no_wifi(host):
    o = host("no_wifi")
    assert o["wifi_begin"] == "0" and o["serial_begin"] == "0"


def test_task_failure_reported(host):
    o = host("task_failure")
    assert o["ok"] == "0" and o["handle_null"] == "1"


def test_level_semantics_kept(host):
    o = host("levels")
    assert (o["a"], o["b"], o["c"], o["d"]) == ("0", "100", "100", "0")


def test_window_starts_open_before_any_frame(host):
    o = host("restore_off_then_level")   # no window call at all; power off; brightness 80
    assert o["bright"] == "0"
    assert o["cb0"] == "power,0,100,1" and o["cb1"] == "level,0,80,1"


def test_restore_window_brightness_then_off_stays_off(host):
    assert host("restore_level_then_off")["bright"] == "0"


def test_restore_window_on_takes_restored_level(host):
    assert host("restore_level_then_on")["bright"] == "80"


def test_after_window_brightness_turns_on_as_before(host):
    o = host("window_closed")            # power off; window closed; brightness 50
    assert o["bright"] == "50" and o["cb1"] == "level,1,50,0"


def test_observer_sees_connects(host):
    o = host("connects")
    assert (o["cb0"], o["cb1"], o["cb2"]) == ("connected,1,100,1", "disconnected,1,100,1", "connected,1,100,1")


def test_legacy_ignores_window(host):
    assert host("legacy_window")["fastled"] == "102"   # brightness 40 of 255 with the window open: on as before
