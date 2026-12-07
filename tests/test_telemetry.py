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
