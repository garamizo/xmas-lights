#!/usr/bin/env python3
"""Board protocol smoke test for the music_portal firmware (stdlib only; run by hand, not collected by pytest).

    python tests/portal_smoke.py http://<board-ip>/     # against a flashed board on the LAN
    python tests/portal_smoke.py --self-test            # the WebSocket codec against RFC 6455's examples

Each check prints `ok <name>` or `FAIL <name>: <why>`; the exit status is 1 if any check failed.
Checks: page, data, plain_get_ws, stream, text_frame, fragment, oversize, backwards, wrong_rate, takeover, reconnect.
"""
import base64
import gzip
import hashlib
import http.client
import json
import math
import os
import re
import socket
import struct
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
RATE = 22000  # the board's tracker rate (music::kRate)
FRAME = 440  # 20 ms of samples per binary frame
WS_PATH = f"/ws?rate={RATE}"
OP_CONT, OP_TEXT, OP_BIN, OP_CLOSE, OP_PING, OP_PONG = 0x0, 0x1, 0x2, 0x8, 0x9, 0xA


# --- codec (pure functions, covered by --self-test) ---

def accept_key(key: str) -> str:
    return base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()


def encode_frame(opcode: int, payload: bytes, fin: bool = True, mask: bytes | None = None) -> bytes:
    """One frame; `mask` (4 bytes) masks it, as a client must; None leaves it unmasked."""
    head = bytes([(0x80 if fin else 0) | opcode])
    m = 0x80 if mask is not None else 0
    n = len(payload)
    if n < 126:
        head += bytes([m | n])
    elif n < 1 << 16:
        head += bytes([m | 126]) + struct.pack(">H", n)
    else:
        head += bytes([m | 127]) + struct.pack(">Q", n)
    if mask is None:
        return head + payload
    return head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload))


def decode_frame(read) -> tuple[bool, int, bytes]:
    """read(n) -> exactly n bytes. Returns (fin, opcode, unmasked payload)."""
    b0, b1 = read(2)
    n = b1 & 0x7F
    if n == 126:
        n = struct.unpack(">H", read(2))[0]
    elif n == 127:
        n = struct.unpack(">Q", read(8))[0]
    mask = read(4) if b1 & 0x80 else None
    payload = read(n) if n else b""
    if mask:
        payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    return bool(b0 & 0x80), b0 & 0x0F, payload


def parse_close(payload: bytes) -> tuple[int | None, str]:
    if len(payload) < 2:
        return None, ""
    return struct.unpack(">H", payload[:2])[0], payload[2:].decode("utf-8", "replace")


def quantise(x: float) -> int:
    """clamp(round_half_even(x * 32768), -32768, 32767), as the page (Python's round is half-even)."""
    return max(-32768, min(32767, round(x * 32768)))


def audio_frame(first_sample: int, samples) -> bytes:
    return struct.pack("<I", first_sample & 0xFFFFFFFF) + struct.pack(f"<{len(samples)}h", *samples)


def click_track(seconds: float, bpm: float = 128.0) -> list[int]:
    """A kick (60 Hz, 80 ms decay) plus a click (2 kHz, 10 ms) on every beat, accented on each downbeat."""
    n = int(seconds * RATE)
    out = [0.0] * n
    period = 60.0 / bpm
    k = 0
    while k * period * RATE < n:
        start = int(k * period * RATE)
        accent = 1.0 if k % 4 == 0 else 0.6
        for i in range(min(int(0.15 * RATE), n - start)):
            t = i / RATE
            out[start + i] += accent * (0.6 * math.exp(-t / 0.08) * math.sin(2 * math.pi * 60 * t)
                                        + 0.3 * math.exp(-t / 0.01) * math.sin(2 * math.pi * 2000 * t))
        k += 1
    return [quantise(v) for v in out]


# --- client ---

class WS:
    """A minimal WebSocket client; a reader thread collects the JSON stats and the close frame."""

    def __init__(self, url: str, timeout: float = 5.0, path: str = WS_PATH):
        u = urlparse(url)
        self.sock = socket.create_connection((u.hostname, u.port or 80), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        host = u.hostname + (f":{u.port}" if u.port else "")
        self.sock.sendall((f"GET {path} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                           f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = self.sock.recv(1)
            if not chunk:
                raise ConnectionError("closed during the handshake")
            head += chunk
        text = head.decode("latin-1")
        if " 101 " not in text.split("\r\n")[0]:
            raise ConnectionError(f"handshake refused: {text.splitlines()[0]}")
        m = re.search(r"(?im)^sec-websocket-accept:\s*(\S+)", text)
        if not m or m.group(1) != accept_key(key):
            raise ConnectionError("bad Sec-WebSocket-Accept")
        self.sock.settimeout(None)
        self.stats = []  # (monotonic time, dict)
        self.close_info = None  # (code, reason) of the server's close frame
        self.closed = threading.Event()
        self.lock = threading.Lock()
        threading.Thread(target=self._reader, daemon=True).start()

    def _read(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("eof")
            buf += chunk
        return buf

    def _reader(self):
        try:
            while True:
                fin, op, payload = decode_frame(self._read)
                if op == OP_TEXT:
                    with self.lock:
                        self.stats.append((time.monotonic(), json.loads(payload)))
                elif op == OP_CLOSE:
                    self.close_info = parse_close(payload)
                    break
                elif op == OP_PING:
                    self.send(OP_PONG, payload)
        except (OSError, ConnectionError, ValueError):
            pass
        self.closed.set()

    def send(self, opcode: int, payload: bytes, fin: bool = True):
        self.sock.sendall(encode_frame(opcode, payload, fin, os.urandom(4)))

    def stream(self, samples, first: int = 0, seconds: float | None = None) -> int:
        """Sends `samples` in 20 ms frames, paced in real time from stream position `first`. Returns the end
        position. Stops early if the server closed."""
        t0 = time.monotonic()
        n_frames = len(samples) // FRAME if seconds is None else int(seconds * RATE / FRAME)
        pos = first
        for k in range(n_frames):
            if self.closed.is_set():
                break
            delay = t0 + k * FRAME / RATE - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            i = (pos - first) % (len(samples) - FRAME)
            try:
                self.send(OP_BIN, audio_frame(pos, samples[i:i + FRAME]))
            except OSError:
                break
            pos += FRAME
        return pos

    def wait_close(self, timeout: float = 3.0):
        self.closed.wait(timeout)
        return self.close_info

    def snapshot(self):
        with self.lock:
            return list(self.stats)

    def close(self):
        try:
            self.send(OP_CLOSE, struct.pack(">H", 1000))
        except OSError:
            pass
        self.closed.wait(1.0)
        self.sock.close()


# --- checks ---

def num_leds() -> int:
    h = Path(__file__).resolve().parents[1] / "Arduino" / "patterns_3d" / "coordinates.h"
    m = re.search(r"#define\s+NUM_LEDS\s+(\d+)", h.read_text())
    return int(m.group(1))


def check_page(url):
    u = urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=5)
    c.request("GET", "/", headers={"Accept-Encoding": "gzip"})
    r = c.getresponse()
    body = r.read()
    assert r.status == 200, f"status {r.status}"
    assert r.getheader("Content-Encoding") == "gzip", f"Content-Encoding {r.getheader('Content-Encoding')}"
    assert (r.getheader("Content-Type") or "").startswith("text/html"), f"Content-Type {r.getheader('Content-Type')}"
    assert gzip.decompress(body), "empty page"


def check_data(url):
    u = urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=5)
    c.request("GET", "/data")
    r = c.getresponse()
    d = json.loads(r.read())
    assert len(d["bulbs"]) == num_leds(), f"{len(d['bulbs'])} bulbs, expected {num_leds()}"
    assert all(len(b) == 3 for b in d["bulbs"]), "a bulb is not [x, y, z]"
    assert d["xmas_hues"] == [0.0, 0.33, 0.12, 0.58], f"xmas_hues {d['xmas_hues']}"


def check_plain_get_ws(url, track):
    """A plain GET /ws (no Upgrade) is answered 400 and does not end the live session."""
    a = WS(url)
    t = threading.Thread(target=a.stream, args=(track,), kwargs={"seconds": 2.0}, daemon=True)
    t.start()
    time.sleep(0.5)
    u = urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=5)
    c.request("GET", "/ws")
    r = c.getresponse()
    r.read()
    c.close()
    t.join(3.0)
    ended, info = a.closed.is_set(), a.close_info
    a.close()
    assert r.status == 400, f"status {r.status}"
    assert not ended, f"the live session ended: {info}"


def check_stream(url, track):
    ws = WS(url)
    t0 = time.monotonic()
    ws.stream(track, seconds=10.0)
    t1 = time.monotonic()
    time.sleep(0.3)
    stats = ws.snapshot()
    ws.close()
    # our close echoed with code 1000, or with an empty payload (None, ""): both are a normal close
    assert ws.close_info is None or ws.close_info[0] in (None, 1000), f"closed by the board: {ws.close_info}"
    inside = [s for t, s in stats if t0 + 1.0 <= t <= t1]
    rate = len(inside) / (t1 - t0 - 1.0)
    assert 8 <= rate <= 12, f"stats at {rate:.1f} Hz"
    gens = {s["gen"] for _, s in stats}
    assert len(gens) == 1, f"gen changed: {sorted(gens)}"
    processed = [s["processed"] for _, s in stats]
    assert processed and processed[-1] > processed[0], f"processed did not advance: {processed[:3]}..."
    beats = sum(len(s["events"]) for _, s in stats)
    assert beats > 0, "no beats"
    return f"{rate:.1f} Hz, gen {gens.pop()}, processed {processed[-1]}, {beats} beats"


def expect_close(ws, code, reason=None):
    info = ws.wait_close(3.0)
    ws.sock.close()
    assert info is not None, "no close frame"
    assert info[0] == code, f"close {info}, expected {code}"
    assert reason is None or info[1] == reason, f"close reason {info[1]!r}, expected {reason!r}"


def check_text_frame(url, track):
    ws = WS(url)
    ws.send(OP_TEXT, audio_frame(0, track[:100]))
    expect_close(ws, 4002, "bad frame")


def check_fragment(url, track):
    ws = WS(url)
    ws.send(OP_BIN, audio_frame(0, track[:100]), fin=False)
    expect_close(ws, 4002, "bad frame")


def check_oversize(url, track):
    ws = WS(url)
    ws.send(OP_BIN, audio_frame(0, track[:1025]))  # one sample over the 1024-sample limit
    assert len(audio_frame(0, track[:1025])) == 2054
    expect_close(ws, 4002, "bad frame")


def check_backwards(url, track):
    ws = WS(url)
    ws.send(OP_BIN, audio_frame(FRAME, track[:FRAME]))
    ws.send(OP_BIN, audio_frame(0, track[:FRAME]))
    expect_close(ws, 4002, "bad frame")


def check_wrong_rate(url, track):
    """While a session streams, a socket that names no rate (a page from before a reflash) or another rate is
    closed with 4004 and does not take over: the first session keeps its generation and its stats."""
    a = WS(url)
    end_a = a.stream(track, seconds=1.0)
    gen_a = max((s["gen"] for _, s in a.snapshot()), default=None)
    t = threading.Thread(target=a.stream, args=(track,), kwargs={"first": end_a, "seconds": 3.0}, daemon=True)
    t.start()
    time.sleep(0.3)
    for path in ("/ws", "/ws?rate=44100"):
        b = WS(url, path=path)
        info = b.wait_close(3.0)
        b.sock.close()
        assert info == (4004, "wrong sample rate: reload the page"), f"{path}: got {info}"
    n_before = len(a.snapshot())
    t.join(4.0)
    stats, closed = a.snapshot(), a.close_info
    a.close()
    assert closed is None, f"first client was closed: {closed}"
    assert len(stats) > n_before, "first client stopped receiving stats"
    assert {s["gen"] for _, s in stats} == {gen_a}, "the refused sockets changed the generation"


def check_takeover(url, track):
    a = WS(url)
    end_a = a.stream(track, seconds=1.0)
    gen_a = max((s["gen"] for _, s in a.snapshot()), default=None)
    # A keeps streaming, as a phone does, while B connects: A must still get the close frame (not a reset)
    t = threading.Thread(target=a.stream, args=(track,), kwargs={"first": end_a, "seconds": 4.0}, daemon=True)
    t.start()
    time.sleep(0.3)
    b = WS(url)
    info = a.wait_close(3.0)
    t.join(4.0)
    a.sock.close()
    assert info == (4001, "taken over"), f"first client got {info}"
    b.stream(track, seconds=2.0)
    stats = b.snapshot()
    b.close()
    assert stats, "second client got no stats"
    gens = {s["gen"] for _, s in stats}
    assert gen_a is None or min(gens) > gen_a, f"second gen {sorted(gens)} not after {gen_a}"
    assert stats[-1][1]["processed"] > 0, "second client: nothing processed"


def check_reconnect(url, track):
    skipped = []
    for k in range(5):
        ws = WS(url)
        ws.stream(track, seconds=1.5)
        stats = ws.snapshot()
        ws.close()
        assert stats, f"session {k}: no stats"
        assert stats[-1][1]["processed"] > 0, f"session {k}: nothing processed"
        skipped.append(stats[-1][1]["board"]["sends_skipped"])
    rises = [b - a for a, b in zip(skipped, skipped[1:])]
    assert not all(r > 0 for r in rises), f"sends_skipped keeps rising: {skipped}"
    return f"sends_skipped {skipped}"


def run(url) -> int:
    track = click_track(10.0)
    checks = [("page", lambda: check_page(url)), ("data", lambda: check_data(url)),
              ("plain_get_ws", lambda: check_plain_get_ws(url, track)),
              ("stream", lambda: check_stream(url, track)), ("text_frame", lambda: check_text_frame(url, track)),
              ("fragment", lambda: check_fragment(url, track)), ("oversize", lambda: check_oversize(url, track)),
              ("backwards", lambda: check_backwards(url, track)),
              ("wrong_rate", lambda: check_wrong_rate(url, track)), ("takeover", lambda: check_takeover(url, track)),
              ("reconnect", lambda: check_reconnect(url, track))]
    failed = 0
    for name, fn in checks:
        try:
            note = fn()
            print(f"ok {name}" + (f" ({note})" if note else ""))
        except Exception as e:  # noqa: BLE001 -- every failure is reported, the run goes on
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
        time.sleep(0.5)
    return 1 if failed else 0


def self_test() -> int:
    """The codec against RFC 6455's examples (sections 1.3 and 5.7)."""
    def reader(data):
        buf = memoryview(data)
        pos = [0]

        def read(n):
            out = bytes(buf[pos[0]:pos[0] + n])
            pos[0] += n
            return out
        return read

    hello = b"Hello"
    mask = bytes([0x37, 0xFA, 0x21, 0x3D])
    unmasked = bytes([0x81, 0x05, 0x48, 0x65, 0x6C, 0x6C, 0x6F])
    masked = bytes([0x81, 0x85, 0x37, 0xFA, 0x21, 0x3D, 0x7F, 0x9F, 0x4D, 0x51, 0x58])
    cases = [
        ("accept key", accept_key("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="),
        ("encode unmasked", encode_frame(OP_TEXT, hello) == unmasked),
        ("encode masked", encode_frame(OP_TEXT, hello, mask=mask) == masked),
        ("decode unmasked", decode_frame(reader(unmasked)) == (True, OP_TEXT, hello)),
        ("decode masked", decode_frame(reader(masked)) == (True, OP_TEXT, hello)),
        ("fragments", decode_frame(reader(bytes([0x01, 0x03]) + b"Hel")) == (False, OP_TEXT, b"Hel")
         and decode_frame(reader(bytes([0x80, 0x02]) + b"lo")) == (True, OP_CONT, b"lo")),
        ("ping", encode_frame(OP_PING, hello) == bytes([0x89, 0x05]) + hello),
        ("256 bytes", encode_frame(OP_BIN, bytes(256))[:4] == bytes([0x82, 0x7E, 0x01, 0x00])),
        ("64 KiB", encode_frame(OP_BIN, bytes(65536))[:10] == bytes([0x82, 0x7F, 0, 0, 0, 0, 0, 1, 0, 0])),
        ("64 KiB roundtrip", decode_frame(reader(encode_frame(OP_BIN, bytes(range(256)) * 256, mask=mask)))
         == (True, OP_BIN, bytes(range(256)) * 256)),
        ("close", parse_close(struct.pack(">H", 4002) + b"bad frame") == (4002, "bad frame")),
        ("close empty", parse_close(b"") == (None, "")),
        ("audio frame", audio_frame(441, [1, -1, 32767]) == bytes([0xB9, 0x01, 0, 0, 1, 0, 0xFF, 0xFF, 0xFF, 0x7F])),
        ("quantise", [quantise(v) for v in (0.5 / 32768, 1.5 / 32768, -1.5, 1.0)] == [0, 2, -32768, 32767]),
        ("oversize frame", len(audio_frame(0, [0] * 1025)) == 2054),
        ("ws path", WS_PATH == "/ws?rate=22000" and FRAME * 50 == RATE),
    ]
    bad = [name for name, ok in cases if not ok]
    for name in bad:
        print(f"FAIL self-test {name}")
    if not bad:
        print("ok")
    return 1 if bad else 0


def main(argv) -> int:
    if argv[1:] == ["--self-test"]:
        return self_test()
    if len(argv) != 2 or argv[1].startswith("-"):
        print(__doc__)
        return 2
    return run(argv[1])


if __name__ == "__main__":
    sys.exit(main(sys.argv))
