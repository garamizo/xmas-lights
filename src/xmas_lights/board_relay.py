"""Board relay: receives music_layered's UDP telemetry lines and writes them, dated, to two text files.

The board has no clock, so every line carries its boot id (`id`, hex), uptime (`up`, ms) and line number
(`n`). Status lines (`s ...`) are built when they are sent, so `arrival - up` is the boot's clock offset plus
the network delay; the smallest seen is the best offset. Events (`e ...`) may have waited in the board's queue
(WiFi down), so they never set the offset: they are dated `offset + up`, and held (at most 15 s) until their
boot has a status line. Held lines that never get one are written dated by arrival, marked `~`. The offset may
creep up by CREEP (100 ppm) of the time between status lines, so a board whose crystal runs slow does not leave
every later line dated early; a status line that would date its boot before 2020 or in the future is bad.

Files, in --dir (default ~/.local/share/xmas-lights/board-log): `status.txt` (status lines) and `events.txt`
(event lines and the relay's own `relay ...` lines: start, silent after 30 s without lines, heard, hourly
alive). Each line: local `YYYY-MM-DD HH:MM:SS.mmm`, `~` if approximate, a space, the board's text.

Spec: docs/superpowers/specs/2026-12-06-tree-telemetry-design.md. `xmas-board-relay [--port 5140] [--dir D]`.
"""
from __future__ import annotations

import argparse
import re
import socket
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

PORT = 5140
LOG_DIR = Path.home() / ".local/share/xmas-lights/board-log"
HOLD_S = 15.0
SILENT_S = 30.0
ALIVE_S = 3600.0
MAX_DATAGRAM = 512
MAX_UP_MS = 2**53
MAX_N = 2**32 - 1
SEEN_KEEP = 4096  # line numbers remembered per boot, for duplicates
CREEP = 100e-6    # the offset's allowed rise per second between status lines (ESP32 crystals: tens of ppm)
MIN_OFFSET = datetime(2020, 1, 1).timestamp()

_HEX = re.compile(r"[0-9a-f]{1,8}")
_DEC = re.compile(r"[0-9]{1,16}")


def stamp(t: float) -> str:
    return datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


@dataclass
class _Line:
    kind: str   # "s" or "e"
    bid: str
    up_ms: int
    n: int
    text: str


def parse(data: bytes) -> _Line:
    """Raises ValueError on anything that is not a well-formed line."""
    if len(data) > MAX_DATAGRAM:
        raise ValueError("too long")
    text = data.decode("utf-8").strip()
    kind, *tokens = text.split(" ")
    if kind not in ("s", "e"):
        raise ValueError("kind")
    kv = dict(t.split("=", 1) for t in tokens if "=" in t)
    bid, up, n = kv.get("id", ""), kv.get("up", ""), kv.get("n", "")
    if not (_HEX.fullmatch(bid) and _DEC.fullmatch(up) and _DEC.fullmatch(n)):
        raise ValueError("id/up/n")
    up_ms, n_ = int(up), int(n)
    if up_ms > MAX_UP_MS or n_ > MAX_N:
        raise ValueError("range")
    return _Line(kind, bid, up_ms, n_, text)


@dataclass
class _Boot:
    offset: float | None = None     # wall time of up = 0 (s)
    offset_at: float = 0.0          # arrival of the status line the offset was last updated at
    held: list[tuple[float, _Line]] = field(default_factory=list)  # (arrival, line) before the first status
    seen: set[int] = field(default_factory=set)
    order: deque = field(default_factory=deque)


class Relay:
    def __init__(self, log_dir: Path, *, now: Callable[[], float] = time.time):
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.now = now
        self.boots: dict[str, _Boot] = {}
        self.bad = 0
        self.lines = 0
        self.started = now()
        self.last_rx: float | None = None
        self.last_id: str | None = None
        self.silent = False
        self.next_alive = now() + ALIVE_S

    def _write(self, name: str, t: float, text: str, approx: bool = False) -> None:
        with open(self.dir / name, "a", encoding="utf-8") as f:
            f.write(f"{stamp(t)}{'~' if approx else ''} {text}\n")

    def note(self, t: float, text: str) -> None:
        """A line of the relay's own in events.txt."""
        self._write("events.txt", t, f"relay {text}")

    def feed(self, data: bytes, arrival: float) -> None:
        try:
            self._feed(data, arrival)
        except (ValueError, OverflowError, OSError, UnicodeDecodeError):  # never let one datagram stop the relay
            self.bad += 1

    def _feed(self, data: bytes, arrival: float) -> None:
        line = parse(data)
        if line.kind == "s" and not MIN_OFFSET <= arrival - line.up_ms / 1000.0 <= arrival:
            raise ValueError("status dates its boot before 2020")
        if self.silent:
            gap = arrival - (self.last_rx if self.last_rx is not None else self.started)
            self.note(arrival, f"heard gap={gap:.1f}s boot={'same' if line.bid == self.last_id else 'new'}")
            self.silent = False
        self.last_rx, self.last_id = arrival, line.bid
        boot = self.boots.setdefault(line.bid, _Boot())
        if line.n in boot.seen:
            return
        boot.seen.add(line.n)
        boot.order.append(line.n)
        if len(boot.order) > SEEN_KEEP:
            boot.seen.discard(boot.order.popleft())
        self.lines += 1
        if line.kind == "s":
            off = arrival - line.up_ms / 1000.0
            if boot.offset is not None:
                off = min(off, boot.offset + CREEP * max(0.0, arrival - boot.offset_at))
            boot.offset, boot.offset_at = off, arrival
            self._release(boot)
            self._write("status.txt", boot.offset + line.up_ms / 1000.0, line.text)
        elif boot.offset is None:
            boot.held.append((arrival, line))
        else:
            self._write("events.txt", boot.offset + line.up_ms / 1000.0, line.text)

    def _release(self, boot: _Boot, approx: bool = False) -> None:
        for arrival, line in sorted(boot.held, key=lambda h: h[1].n):
            t = arrival if approx else boot.offset + line.up_ms / 1000.0
            self._write("events.txt" if line.kind == "e" else "status.txt", t, line.text, approx)
        boot.held.clear()

    def tick(self, now: float) -> None:
        for boot in self.boots.values():
            if boot.held and boot.offset is None and now - boot.held[0][0] >= HOLD_S:
                self._release(boot, approx=True)
        last = self.last_rx if self.last_rx is not None else self.started
        if not self.silent and now - last >= SILENT_S:
            heard = self.last_rx is not None
            self.note(now, f"silent last={stamp(self.last_rx) if heard else '-'} id={self.last_id or '-'}")
            self.silent = True
        if now >= self.next_alive:
            self.note(now, f"alive lines={self.lines} bad={self.bad}")
            self.next_alive = now + ALIVE_S


def serve(sock: socket.socket, relay: Relay, stop: threading.Event | None = None) -> None:
    sock.settimeout(1.0)
    while stop is None or not stop.is_set():
        try:
            data, _ = sock.recvfrom(4096)
            relay.feed(data, time.time())
        except socket.timeout:
            pass
        relay.tick(time.time())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Relay music_layered's UDP telemetry into events.txt and status.txt.")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--dir", type=Path, default=LOG_DIR)
    args = ap.parse_args(argv)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", args.port))
    relay = Relay(args.dir)
    relay.note(time.time(), f"start port={args.port}")
    print(f"board relay: UDP {args.port} -> {args.dir}", file=sys.stderr, flush=True)
    serve(sock, relay)
    return 0


if __name__ == "__main__":
    sys.exit(main())
