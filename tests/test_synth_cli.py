import subprocess
import sys
from pathlib import Path

SYNTH = Path(__file__).with_name("synth.py")


def synth(*args):
    return subprocess.run([sys.executable, str(SYNTH), *args], capture_output=True, text=True)


def test_synth_key_value_args(tmp_path):
    out = tmp_path / "sub" / "t.mp4"
    r = synth(f"out={out}", "bulbs=5", "seconds=0.5", "orbit=10")
    assert r.returncode == 0, r.stderr
    assert out.stat().st_size > 0


def test_synth_rejects_unknown_key_and_bad_value():
    r = synth("bulb=5")
    assert r.returncode != 0 and "expected key=value" in r.stderr
    r = synth("bulbs=abc")
    assert r.returncode != 0 and "bulbs must be int" in r.stderr
