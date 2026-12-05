"""music_portal page: the `<script id="stream-logic">` block of portal.html (pure functions, no DOM) is
extracted and run by node with a per-case test snippet; assertions are in JS."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "Arduino" / "music_portal" / "portal.html"

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs node")

PRELUDE = """
const assert = require('assert')
function q16(x) {  // independent oracle: round half to even via the tie test, then clamp
  const v = x * 32768, r = Math.round(v)
  const e = Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r
  return Math.max(-32768, Math.min(32767, e))
}
function drain(s, out, buffered = 0) {
  for (let f; (f = s.next(buffered)); ) out.push(f)
}
"""


def run_js(snippet: str) -> None:
    m = re.search(r'<script id="stream-logic">(.*?)</script>', PAGE.read_text(), re.S)
    assert m, "portal.html has no <script id=\"stream-logic\"> block"
    r = subprocess.run(["node", "-"], input=m.group(1) + PRELUDE + snippet, capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr


def test_frames_never_exceed_2048_and_positions_are_contiguous():
    run_js("""
const s = new Sender(), input = new Float32Array(44100), frames = []
for (let i = 0; i < input.length; i++) input[i] = Math.sin(i * 0.01) * 0.9
for (let i = 0; i < input.length; i += 128) {
  s.push(input.subarray(i, i + 128), i, i / 44.1)
  if ((i / 128) % 7 === 6) drain(s, frames)
}
drain(s, frames)
let pos = 0
const got = []
for (const f of frames) {
  assert(f.data.length >= 1 && f.data.length <= 2048, 'frame length ' + f.data.length)
  assert.strictEqual(f.first, pos)
  pos += f.data.length
  got.push(...f.data)
}
assert.strictEqual(got.length, input.length)
for (let i = 0; i < input.length; i++) assert.strictEqual(got[i], q16(input[i]), 'sample ' + i)
assert.strictEqual(s.shed, 0)
assert.strictEqual(s.position, input.length)
""")


def test_quantisation_matches_round_half_even_and_clamps():
    run_js("""
const s = new Sender(), frames = []
s.push(Float32Array.of(1.0, -1.0, 0.5 / 32768, 1.5 / 32768, 2.5 / 32768, -0.5 / 32768, -1.5 / 32768, 2.0), 0, 0)
drain(s, frames)
assert.deepStrictEqual(Array.from(frames[0].data), [32767, -32768, 0, 2, 2, 0, -2, 32767])
""")


def test_sender_sheds_oldest_above_250ms():
    run_js("""
const s = new Sender(), frames = []
s.push(new Float32Array(1000).fill(0.1), 0, 0)
drain(s, frames)                       // 1000 sent, position 1000
s.push(new Float32Array(1000).fill(0.2), 1000, 1000 / 44.1)
assert.strictEqual(s.next(30000), null)  // 15000 buffered samples: everything queued is dropped
assert.strictEqual(s.shed, 1000)
assert.strictEqual(s.position, 2000)
s.push(new Float32Array(100).fill(0.3), 2000, 2000 / 44.1)
const f = s.next(0)
assert.strictEqual(f.first, 2000)
assert.strictEqual(f.data[0], q16(0.3))
// partial: 8000 buffered samples leave room for 3025 queued
const t = new Sender()
t.push(new Float32Array(5000).fill(0.1), 0, 0)
const g = t.next(16000)
assert.strictEqual(t.shed, 5000 - 3025)
assert.strictEqual(g.first, 5000 - 3025)
assert.strictEqual(g.data.length, 2048)
""")


def test_sender_advances_after_capture_stall():
    run_js("""
const s = new Sender(), frames = []
const ms = n => n / 44.1
let i = 0
for (; i < 44100; i += 128) {
  s.push(new Float32Array(128).fill(0.1), i, ms(i))
  if ((i / 128) % 10 === 9) drain(s, frames)
}
// whatever is still queued is what the stall will shed
const queued = s.end - s.position
assert(queued > 0, 'nothing left queued')
const sentEnd = s.position
// 1 s of wall clock passes, the capture clock does not: the next chunk arrives on the context's next frame
s.push(new Float32Array(128).fill(0.7), i, ms(i) + 1000)
assert.strictEqual(s.shed, queued)
const f = s.next(0)
assert(Math.abs(f.first - (sentEnd + queued + 44100)) <= 1, f.first + ' vs ' + (sentEnd + queued + 44100))
assert.strictEqual(f.data.length, 128)
assert.strictEqual(f.data[0], q16(0.7))
// a further on-time push does not advance again
i += 128
const before = s.end
s.push(new Float32Array(128).fill(0.7), i, ms(i) + 1000)
assert.strictEqual(s.end, before + 128)
assert.strictEqual(s.shed, queued)
""")


def test_encode_frame_layout():
    run_js("""
const buf = encodeFrame(0x01020304, Int16Array.of(1, -2, 0x0304))
assert(buf instanceof ArrayBuffer)
assert.deepStrictEqual(Array.from(new Uint8Array(buf)), [4, 3, 2, 1, 1, 0, 0xfe, 0xff, 4, 3])
""")


def test_secure_context_help_names_flag_and_origin():
    run_js("""
const h = secureContextHelp(false, false, false, 'http://192.168.1.50')
assert(typeof h === 'string')
assert(h.includes('chrome://flags/#unsafely-treat-insecure-origin-as-secure'), h)
assert(h.includes('http://192.168.1.50'), h)
assert.strictEqual(secureContextHelp(true, true, true, 'x'), null)
assert(typeof secureContextHelp(true, false, true, 'x') === 'string')
assert(typeof secureContextHelp(true, true, false, 'x') === 'string')
""")


def test_rate_ok_only_44100():
    run_js("""
assert.strictEqual(rateOk(44100), true)
for (const r of [48000, 16000, 22050, 44101, undefined]) assert.strictEqual(rateOk(r), false)
""")


def test_reconnect_policy_takeover_waits_for_start():
    run_js("""
assert.strictEqual(reconnectPolicy(4001, 0).retry, false)
assert.strictEqual(reconnectPolicy(4001, 5).retry, false)
for (const c of [4002, 4003, 1006]) assert.strictEqual(reconnectPolicy(c, 0).retry, true)
assert.deepStrictEqual(reconnectPolicy(1006, 3), { retry: true, delayMs: 8000 })
assert.strictEqual(reconnectPolicy(1006, 0).delayMs, 1000)
assert.strictEqual(reconnectPolicy(1006, 10).delayMs, 30000)
""")
