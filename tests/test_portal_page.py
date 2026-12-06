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


def test_frames_never_exceed_1024_and_positions_are_contiguous():
    run_js("""
const s = new Sender(), input = new Float32Array(RATE), frames = []
for (let i = 0; i < input.length; i++) input[i] = Math.sin(i * 0.01) * 0.9
for (let i = 0; i < input.length; i += 128) {
  s.push(input.subarray(i, i + 128), i / RATE, i / (RATE / 1000))
  if ((i / 128) % 7 === 6) drain(s, frames)
}
drain(s, frames)
let pos = 0
const got = []
for (const f of frames) {
  assert(f.data.length >= 1 && f.data.length <= 1024, 'frame length ' + f.data.length)  // the board's limit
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
s.push(new Float32Array(1000).fill(0.2), 1000 / RATE, 1000 / (RATE / 1000))
assert.strictEqual(s.next(30000), null)  // 15000 buffered samples: everything queued is dropped
assert.strictEqual(s.shed, 1000)
assert.strictEqual(s.position, 2000)
s.push(new Float32Array(100).fill(0.3), 2000 / RATE, 2000 / (RATE / 1000))
const f = s.next(0)
assert.strictEqual(f.first, 2000)
assert.strictEqual(f.data[0], q16(0.3))
// partial: 4000 buffered samples leave room for 1500 queued (5500 = 250 ms)
const t = new Sender()
t.push(new Float32Array(5000).fill(0.1), 0, 0)
const g = t.next(8000)
assert.strictEqual(t.shed, 5000 - 1500)
assert.strictEqual(g.first, 5000 - 1500)
assert.strictEqual(g.data.length, 1024)  // the frame cap
""")


def test_sender_advances_after_capture_stall():
    run_js("""
const s = new Sender(), frames = []
const ms = n => n / (RATE / 1000)
let i = 0
for (; i < RATE; i += 128) {
  s.push(new Float32Array(128).fill(0.1), i / RATE, ms(i))
  if ((i / 128) % 10 === 9) drain(s, frames)
}
// whatever is still queued is what the stall will shed
const queued = s.end - s.position
assert(queued > 0, 'nothing left queued')
const sentEnd = s.position
// 1 s of wall clock passes, the context clock does not: the next output timestamp is 1 s further on the wall
s.push(new Float32Array(128).fill(0.7), i / RATE, ms(i) + 1000)
assert.strictEqual(s.shed, queued)
const f = s.next(0)
assert(Math.abs(f.first - (sentEnd + queued + RATE)) <= 1, f.first + ' vs ' + (sentEnd + queued + RATE))
assert.strictEqual(f.data.length, 128)
assert.strictEqual(f.data[0], q16(0.7))
// a further on-time push does not advance again
i += 128
const before = s.end
s.push(new Float32Array(128).fill(0.7), i / RATE, ms(i) + 1000)
assert.strictEqual(s.end, before + 128)
assert.strictEqual(s.shed, queued)
""")


CLOCKS = """
// A 128-sample chunk per render quantum; push() gets the output timestamp the page samples when it handles the
// chunk's message (contextTime in s and performanceTime in ms, sampled together), here with an output latency.
const Q = 128, LAT = 23, chunk = v => new Float32Array(Q).fill(v)
function contiguous(frames, from) {
  let p = from
  for (const f of frames) { assert.strictEqual(f.first, p, 'gap at ' + p); p += f.data.length }
  return p
}
"""


def test_late_but_contiguous_chunks_give_no_jump():
    run_js(CLOCKS + """
// The AudioContext never stops (context time = wall time); the main thread stalls 300 ms, then handles the
// late chunks in one burst: every message then reads the same, current, output timestamp.
const s = new Sender(), frames = []
let k = 0
for (; k < Math.round(RATE / Q); k++) {  // 1 s on time
  const wall = k * Q / (RATE / 1000)
  s.push(chunk(0.1), wall / 1000, wall + LAT)
  if (k % 8 === 7) drain(s, frames)
}
const late = Math.ceil(300 * (RATE / 1000) / Q), handled = (k + late) * Q / (RATE / 1000)
for (let j = 0; j < late; j++, k++) {  // the send timer runs between the messages (no backlog shedding here)
  s.push(chunk(0.2), handled / 1000, handled + LAT)
  if (j % 8 === 7) drain(s, frames)
}
drain(s, frames)
assert.strictEqual(s.shed, 0)
assert.strictEqual(contiguous(frames, 0), k * Q)
assert.strictEqual(s.end, k * Q)
""")


def test_later_real_suspension_is_still_detected():
    run_js(CLOCKS + """
// After a 300 ms main-thread stall (no jump), the context itself stops 400 ms while the wall clock runs:
// the position must jump by 400 ms and the audio queued before the stop is shed.
const s = new Sender(), frames = []
let k = 0, off = 0  // off: wall ms the context clock lost
const ts = (kk, extra = 0) => { const ctx = kk * Q / RATE; return [ctx, ctx * 1000 + off + extra + LAT] }
for (; k < Math.round(RATE / Q); k++) { s.push(chunk(0.1), ...ts(k)); if (k % 8 === 7) drain(s, frames) }
const late = Math.ceil(300 * (RATE / 1000) / Q)
for (let j = 0; j < late; j++, k++) {  // handled late, each with a fresh timestamp
  s.push(chunk(0.2), ...ts(k + late - j))
  if (j % 8 === 7) drain(s, frames)
}
for (let j = 0; j < Math.round(RATE / Q / 2); j++, k++) { s.push(chunk(0.3), ...ts(k)); if (j % 8 === 7) drain(s, frames) }
assert.strictEqual(s.shed, 0)
s.push(chunk(0.3), ...ts(k)); k++  // queued, not sent: lost in the stop below
const sentEnd = contiguous(frames, 0), queued = s.end - s.position
assert.strictEqual(sentEnd, s.position)
off += 400  // the context stops for 400 ms
s.push(chunk(0.9), ...ts(k)); k++
assert.strictEqual(s.shed, queued)
const f = s.next(0)
assert(Math.abs(f.first - (sentEnd + queued + 0.4 * RATE)) <= 1, f.first + ' vs ' + (sentEnd + queued + 0.4 * RATE))
assert.strictEqual(f.data[0], q16(0.9))
""")


def test_stall_reference_follows_the_smallest_offset():
    run_js(CLOCKS + """
// The first timestamp reads 100 ms late (wall ahead of the context); later ones are exact. The reference
// re-bases on the negative deficit, so a later 300 ms stop is measured as 300 ms, not 200 ms (and missed).
const s = new Sender(), frames = []
s.push(chunk(0.1), 0, 100 + LAT)
let k = 1
for (; k < Math.round(RATE / Q); k++) { s.push(chunk(0.1), k * Q / RATE, k * Q / (RATE / 1000) + LAT); if (k % 8 === 7) drain(s, frames) }
drain(s, frames)
assert.strictEqual(s.shed, 0)
const end = s.end
s.push(chunk(0.5), k * Q / RATE, k * Q / (RATE / 1000) + 300 + LAT)
const f = s.next(0)
assert(Math.abs(f.first - (end + 0.3 * RATE)) <= 1, f.first + ' vs ' + (end + 0.3 * RATE))
// no timestamp (null wall time): no stall check, the audio is queued as is
const t = new Sender()
t.push(chunk(0.1), 0, null); t.push(chunk(0.1), 5, null)
assert.strictEqual(t.end, 2 * Q)
""")


def test_reconnect_backoff_resets_only_after_stats():
    run_js("""
// A board that accepts the socket and then closes it (4002/4003 loops, or a lost 4001 seen as 1006) must back
// off: opening the socket is not success, the first stats message is.
const r = new Reconnect()
assert.deepStrictEqual([4002, 4003, 1006, 4002].map(c => r.closed(c).delayMs), [1000, 2000, 4000, 8000])
r.live()
assert.deepStrictEqual(r.closed(1006), { retry: true, delayMs: 1000 })
assert.strictEqual(r.closed(1006).delayMs, 2000)
r.live()
assert.strictEqual(r.closed(4001).retry, false)
assert.strictEqual(r.closed(1006).delayMs, 1000)  // a takeover is no failed attempt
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


def test_rate_ok_only_22000():
    run_js("""
assert.strictEqual(RATE, 22000)
assert.strictEqual(rateOk(22000), true)
for (const r of [44100, 48000, 16000, 22050, 22001, undefined]) assert.strictEqual(rateOk(r), false)
assert(rateRefusal(44100).includes('22000 Hz') && rateRefusal(44100).includes('44100 Hz'), rateRefusal(44100))
""")


def test_sender_defaults_follow_the_rate():
    run_js("""
const s = new Sender()
assert.strictEqual(s.rate, 22000)
assert.strictEqual(s.maxFrame, 1024)      // the board's kMaxFrameSamples
assert.strictEqual(s.shedSamples, 5500)   // 250 ms
""")


def test_socket_url_carries_the_rate():
    run_js("""
assert.strictEqual(wsUrl('http:', '192.168.1.8'), 'ws://192.168.1.8/ws?rate=22000')
assert.strictEqual(wsUrl('https:', 'tree.local:8443'), 'wss://tree.local:8443/ws?rate=22000')
""")


def test_wrong_rate_close_says_reload_and_does_not_retry():
    run_js("""
assert.strictEqual(reconnectPolicy(4004, 0).retry, false)
assert(closeMessage(4004).includes('reload the page'), closeMessage(4004))
assert(closeMessage(4001).includes('another browser took over'), closeMessage(4001))
const r = new Reconnect()
assert.strictEqual(r.closed(4004).retry, false)
""")


def test_spectrum_top_and_backlog_follow_the_rate():
    run_js("""
assert.strictEqual(specTop(22000), 11000)
assert.strictEqual(specTop(44100), 16000)
assert.strictEqual(backlogMs(5500), 250)
assert.strictEqual(backlogMs(220), 10)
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
