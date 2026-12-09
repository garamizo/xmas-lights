"""music_layered monitor page: the `<script id="monitor-logic">` block of monitor.html (pure functions, no DOM)
is extracted and run by node with a per-case snippet; assertions are in JS. Also checks the generator."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAYERED = ROOT / "Arduino" / "music_layered"
PAGE = LAYERED / "monitor.html"


def run_js(snippet: str) -> None:
    if not shutil.which("node"):
        pytest.skip("needs node")
    m = re.search(r'<script id="monitor-logic">(.*?)</script>', PAGE.read_text(), re.S)
    assert m, 'monitor.html has no <script id="monitor-logic"> block'
    r = subprocess.run(["node", "-"], input="const assert = require('assert')\n" + m.group(1) + snippet,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr


def test_ws_url_has_no_rate():
    run_js("""
assert.strictEqual(wsUrl('http:', '192.168.1.8'), 'ws://192.168.1.8/ws')
assert.strictEqual(wsUrl('https:', 'tree.local:8443'), 'wss://tree.local:8443/ws')
""")


def test_reconnect_delay_caps_at_8s():
    run_js("""
assert.deepStrictEqual([0, 1, 4, 9].map(reconnectDelay), [500, 1000, 8000, 8000])
assert.strictEqual(reconnectDelay(2), 2000)
""")


def test_mode_names():
    run_js("""
const L = (capturing, gate, calm, stopped) => ({ gate, calm, stopped, layered: { mic: { capturing } } })
assert.strictEqual(modeName(L(false, true, false, false)), 'no audio')
assert.strictEqual(modeName(L(true, false, false, false)), 'quiet')
assert.strictEqual(modeName(L(true, true, true, false)), 'calm')
assert.strictEqual(modeName(L(true, true, false, true)), 'stopped')
assert.strictEqual(modeName(L(true, true, false, false)), 'tracking')
assert.strictEqual(modeName({ gate: true }), 'no audio')  // no layered object yet
""")


def test_mic_text():
    run_js("""
assert.strictEqual(micText({ capturing: true, overruns: 0, missed: 0, init_failures: 0, restarts: 0 }),
  'capturing, overruns 0, missed 0, init failures 0, restarts 0')
const t = micText({ capturing: false, overruns: 3, missed: 1, init_failures: 2, restarts: 1, err: 'no clock' })
assert(t.startsWith('not capturing, overruns 3, missed 1, init failures 2, restarts 1'), t)
assert(t.includes('no clock'), t)
assert.strictEqual(micText(undefined), 'no mic data')
""")


def test_meter_fraction_clamps():
    run_js("""
assert.strictEqual(meterFraction(-120), 0)
assert.strictEqual(meterFraction(0), 1)
assert.strictEqual(meterFraction(10), 1)
assert.strictEqual(meterFraction(-45), 0.5)
assert.strictEqual(meterFraction(-60, -60, 0), 0)
assert.strictEqual(meterFraction(NaN), 0)
assert.strictEqual(KEEPALIVE_MS, 5000)
""")


def test_page_has_no_browser_audio():
    page = PAGE.read_text()
    for banned in ("getUserMedia", "AudioWorklet", "rate=", "AudioContext"):
        assert banned not in page, banned
    assert "KEEPALIVE_MS" in page
    assert "'k'" in page or '"k"' in page


def test_generated_header_names(tmp_path):
    out = LAYERED / "monitor_page.h"
    portal = ROOT / "Arduino" / "music_portal" / "portal_page.h"
    r = subprocess.run([sys.executable, str(LAYERED / "gen_page.py")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    text = out.read_text()
    assert "kMonitorPageGz[]" in text and "kMonitorPageGzLen" in text
    assert "kPortalPage" not in text and "monitor.html" in text and "portal.html" not in text
    status = subprocess.run(["git", "status", "--porcelain", "--", "Arduino"], cwd=ROOT, capture_output=True,
                            text=True).stdout
    assert "monitor_page.h" not in status and "portal_page.h" not in status, status  # generated files are ignored
