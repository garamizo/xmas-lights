"""The board relay (src/xmas_lights/board_relay.py): dates music_layered's UDP telemetry lines into events.txt
and status.txt on the home PC."""
import socket
import threading
import time
from datetime import datetime

from xmas_lights.board_relay import Relay, serve

T0 = 1_796_000_000.0  # an arbitrary wall time (s)


def fmt(t):
    return datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def read(d, name):
    p = d / name
    return p.read_text().splitlines() if p.exists() else []


def status(up_ms, n, bid="0000abcd"):
    return f"s id={bid} b=7 up={up_ms} n={n} rssi=-60".encode()


def event(up_ms, n, what="ev=music on=1", bid="0000abcd"):
    return f"e id={bid} b=7 up={up_ms} n={n} {what}".encode()


def test_status_dates_events_sent_late(tmp_path):
    r = Relay(tmp_path, now=lambda: T0)
    r.feed(status(50_000, 1), T0)           # offset = T0 - 50 s
    r.feed(event(20_000, 2), T0 + 1.0)      # queued while WiFi was down: dated by its up, not its arrival
    ev = read(tmp_path, "events.txt")
    assert ev == [f"{fmt(T0 - 30.0)} e id=0000abcd b=7 up=20000 n=2 ev=music on=1"]
    assert read(tmp_path, "status.txt") == [f"{fmt(T0)} s id=0000abcd b=7 up=50000 n=1 rssi=-60"]


def test_old_event_first_is_held_until_status(tmp_path):
    r = Relay(tmp_path, now=lambda: T0)
    r.feed(event(0, 0, "ev=boot rr=power_on prev_stage=- prev_up=-"), T0 + 100.0)  # after 60 s offline
    assert read(tmp_path, "events.txt") == []
    r.feed(status(60_500, 5), T0 + 100.5)
    assert read(tmp_path, "events.txt")[0].startswith(f"{fmt(T0 + 40.0)} e id=0000abcd b=7 up=0 n=0 ev=boot")


def test_held_lines_without_status_written_approximate(tmp_path):
    r = Relay(tmp_path, now=lambda: T0)
    r.feed(event(1_000, 0), T0)
    r.tick(T0 + 14.0)
    assert read(tmp_path, "events.txt") == []
    r.tick(T0 + 16.0)
    assert read(tmp_path, "events.txt") == [f"{fmt(T0)}~ e id=0000abcd b=7 up=1000 n=0 ev=music on=1"]


def test_reordered_and_duplicate_lines(tmp_path):
    r = Relay(tmp_path, now=lambda: T0)
    r.feed(status(10_000, 1), T0)
    r.feed(event(10_300, 3, "ev=music on=0"), T0 + 0.3)
    r.feed(event(10_200, 2), T0 + 0.31)        # reordered: same boot, earlier up
    r.feed(event(10_200, 2), T0 + 0.32)        # duplicate
    r.feed(status(20_000, 4), T0 + 10.0)
    ev = read(tmp_path, "events.txt")
    assert len(ev) == 2 and ev[1].startswith(fmt(T0 + 0.2))
    assert len(read(tmp_path, "status.txt")) == 2


def test_new_boot_id_new_offset(tmp_path):
    r = Relay(tmp_path, now=lambda: T0)
    r.feed(status(500_000, 9), T0)
    r.feed(status(2_000, 1, bid="0000beef"), T0 + 30.0)   # rebooted: up restarts
    r.feed(event(1_000, 0, bid="0000beef"), T0 + 30.1)
    assert read(tmp_path, "events.txt") == [f"{fmt(T0 + 29.0)} e id=0000beef b=7 up=1000 n=0 ev=music on=1"]


def test_silent_then_heard(tmp_path):
    r = Relay(tmp_path, now=lambda: T0)
    r.feed(status(10_000, 1), T0)
    r.tick(T0 + 29.0)
    assert read(tmp_path, "events.txt") == []
    r.tick(T0 + 31.0)
    r.tick(T0 + 60.0)  # once
    r.feed(status(2_000, 1, bid="0000beef"), T0 + 90.0)
    ev = read(tmp_path, "events.txt")
    assert len(ev) == 2
    assert ev[0] == f"{fmt(T0 + 31.0)} relay silent last={fmt(T0)} id=0000abcd"
    assert ev[1] == f"{fmt(T0 + 90.0)} relay heard gap=90.0s boot=new"


def test_bad_datagrams_counted_and_relay_goes_on(tmp_path):
    r = Relay(tmp_path, now=lambda: T0)
    for bad in (b"garbage", b"s up=x", b"s id=1 up=99999999999999999999999 n=1", b"\xff\xfe", b"x id=1 up=1 n=1",
                b"s id=zz up=1 n=1", b"s id=1 up=1 n=" + b"9" * 20, b"s id=1 up=1 n=1 " + b"a" * 600):
        r.feed(bad, T0)
    r.feed(status(1_000, 1), T0)
    assert r.bad == 8 and len(read(tmp_path, "status.txt")) == 1


def test_uptime_beyond_49_days(tmp_path):
    r = Relay(tmp_path, now=lambda: T0)
    r.feed(status(4_320_000_000, 1), T0)
    r.feed(event(4_320_000_000 - 5_000, 2), T0 + 0.1)
    assert read(tmp_path, "events.txt")[0].startswith(fmt(T0 - 5.0))


def test_relay_restart_mid_boot(tmp_path):
    Relay(tmp_path, now=lambda: T0).feed(status(10_000, 1), T0)
    r = Relay(tmp_path, now=lambda: T0 + 50)          # restarted; the board keeps its boot
    r.feed(event(55_000, 7), T0 + 50.0)               # backlog line first: held
    r.feed(status(60_000, 8), T0 + 50.0)
    assert read(tmp_path, "events.txt")[-1].startswith(fmt(T0 + 45.0))


def test_udp_end_to_end(tmp_path):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    stop = threading.Event()
    th = threading.Thread(target=serve, args=(sock, Relay(tmp_path), stop), daemon=True)
    th.start()
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    out.sendto(status(1_000, 1), sock.getsockname())
    for _ in range(50):
        if read(tmp_path, "status.txt"):
            break
        time.sleep(0.05)
    stop.set()
    th.join(timeout=3)
    assert read(tmp_path, "status.txt")[0].endswith("s id=0000abcd b=7 up=1000 n=1 rssi=-60")


def test_status_with_absurd_uptime_is_bad_and_relay_goes_on(tmp_path):
    r = Relay(tmp_path, now=lambda: T0)
    r.feed(b"s id=00000001 b=7 up=100000000000000 n=0", T0)   # would date the boot ~3000 years ago
    r.feed(b"e id=00000001 b=7 up=0 n=1 ev=music on=1", T0)    # held: the boot has no offset
    r.tick(T0 + 16.0)                                          # released approximate, not crashing
    r.feed(status(1_000, 1), T0 + 17.0)
    assert r.bad == 1 and len(read(tmp_path, "status.txt")) == 1


def test_silent_reported_when_nothing_ever_arrives(tmp_path):
    r = Relay(tmp_path, now=lambda: T0)
    r.tick(T0 + 29.0)
    assert read(tmp_path, "events.txt") == []
    r.tick(T0 + 31.0)
    r.feed(status(1_000, 1), T0 + 40.0)
    assert read(tmp_path, "events.txt") == [f"{fmt(T0 + 31.0)} relay silent last=- id=-",
                                            f"{fmt(T0 + 40.0)} relay heard gap=40.0s boot=new"]


def test_offset_follows_a_slow_board_clock(tmp_path):
    """A board crystal 20 ppm slow: its uptime falls behind the PC's clock by ~3.5 s over two days."""
    r = Relay(tmp_path, now=lambda: T0)
    up_ms, n = 0, 0
    for k in range(17_280):  # a status line every 10 s for two days
        arrival = T0 + k * 10.0
        up_ms = int(k * 10_000 * (1 - 20e-6))
        r.feed(status(up_ms, n), arrival)
        n += 1
    r.feed(event(up_ms, n), arrival + 0.05)
    dated = datetime.strptime(read(tmp_path, "events.txt")[-1][:23], "%Y-%m-%d %H:%M:%S.%f").timestamp()
    assert abs(dated - arrival) < 0.5
