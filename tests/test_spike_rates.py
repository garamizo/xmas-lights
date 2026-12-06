"""The spike tools that drive the firmware tracker feed it audio at the firmware's rate, and the PC live page
parses (it is not covered by test_portal_page.py, which runs only portal.html's stream logic)."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from xmas_lights import music

ROOT = Path(__file__).resolve().parents[1]
SPIKE = ROOT / "spikes" / "music_beat"


@pytest.mark.skipif(not shutil.which("c++"), reason="needs a host C++ compiler")
def test_beatlab_firmware_tracker_gets_the_firmware_rate(monkeypatch, tmp_path):
    sys.path.insert(0, str(SPIKE))
    try:
        import beatlab
    finally:
        sys.path.remove(str(SPIKE))
    asked = []
    clip = music.synth_clip(1)  # 12 s, 128 bpm, at music.SR

    def load(name, sr=None):
        asked.append(sr)
        return clip

    monkeypatch.setattr(beatlab, "load", load)
    monkeypatch.setattr(beatlab, "_HOST", music.build_host(tmp_path))
    ev = beatlab.madmom_cpp("synth")
    assert asked == [music.SR]
    assert len(ev.t) > 10
    assert abs(60 / np.median(np.diff(ev.t)) - 128) < 3


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_live_page_scripts_parse(tmp_path):
    html = (SPIKE / "live.html").read_text()
    scripts = re.findall(r"<script(?: [^>]*)?>(.*?)</script>", html, re.S)
    assert scripts
    for i, s in enumerate(scripts):
        f = tmp_path / f"s{i}.js"
        f.write_text(s)
        r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
