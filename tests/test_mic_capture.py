"""Host tests of the I2S capture state machine (`Arduino/music_3d/mic_capture_core.h`) through
tests/mic_capture_host.cpp: a scripted driver over a fake clock (script on stdin, one line per event out)."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(not shutil.which("c++"), reason="needs a host C++ compiler")

KHOP = 220
INIT = "step\n"  # the first step at t=0 starts the channel


def gap_lost_samples(prev_end, end, counted):  # sample_clock.h's, for the expected values
    return max((end - prev_end) * 22000 // 1_000_000 - KHOP, counted)


@pytest.fixture(scope="module")
def cap(tmp_path_factory):
    exe = tmp_path_factory.mktemp("mic_capture") / "mic_capture_host"
    subprocess.run(
        ["c++", "-std=c++17", "-Wall", "-Werror", "-I", str(ROOT / "Arduino/music_3d"),
         str(ROOT / "tests/mic_capture_host.cpp"), "-o", str(exe)],
        check=True, cwd=ROOT)

    def run(script, fake=0):
        r = subprocess.run([str(exe), str(fake)], input=script, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        out = []
        for line in r.stdout.splitlines():
            kind, *rest = line.split()
            d = {"kind": kind}
            for kv in rest:
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    d[k] = int(v) if v.lstrip("-").isdigit() else v
                else:
                    d["arg"] = kv
            out.append(d)
        return out
    return run


def steps(out, kind=None):
    return [d for d in out if d["kind"] not in ("sleep", "start", "stop") and (kind is None or d["kind"] == kind)]


def hop(k, t_dma, elapsed=1000):  # one DMA buffer stamped at t_dma, then a full read of it
    return f"dma {KHOP} {t_dma}\nread {KHOP} ok {elapsed}\nstep\n"


def test_hop_from_partial_reads(cap):
    out = cap(INIT + "dma 220 10000\nread 100 ok 1000\nstep\nread 120 ok 1000\nstep\n")
    s = steps(out)
    assert [d["kind"] for d in s] == ["init_ok", "idle", "hop"]
    h = s[2]
    assert (h["t_end"], h["gap"], h["lost"], h["first"], h["last"]) == (10000, 0, 0, 0, 219)


def test_timeout_discards_partial_and_marks_gap(cap):
    out = cap(INIT + hop(1, 10000) + "dma 220 20000\nread 100 ok 1000\nstep\nread 0 timeout 50000\nstep\n"
              + hop(2, 30000))
    s = steps(out)
    assert [d["kind"] for d in s] == ["init_ok", "hop", "idle", "idle", "hop"]
    assert s[3]["read_errors"] == 1
    assert not any(d["kind"] == "sleep" for d in out)  # a timeout already blocked 50 ms: no extra tick
    h = s[4]
    # the 100 discarded samples sit between the hops: index 540 of 660 received at 30000 -> 30000 - 120 samples
    assert (h["gap"], h["lost"], h["t_end"], h["first"], h["last"]) == (1, 100, 24545, 320, 539)
    assert h["gap_lost"] == 100


def test_immediate_error_sleeps_a_tick(cap):
    out = cap(INIT + "read 0 error 10\nstep\n")
    kinds = [d["kind"] for d in out]
    assert kinds == ["start", "init_ok", "sleep", "idle"]
    assert out[2]["arg"] == "tick"
    assert out[3]["read_errors"] == 1 and out[3]["yields"] == 0


def test_counted_drop_is_a_gap_and_a_yield(cap):
    out = cap(INIT + hop(1, 10000) + "dma 220 20000\nread 100 ok 1000\nstep\n"
              + "drop 220\ndma 220 30000\nread 120 ok 1000\nstep\n" + hop(2, 40000))
    kinds = [d["kind"] for d in out]
    assert kinds == ["start", "init_ok", "hop", "idle", "sleep", "idle", "hop"]
    assert out[5]["yields"] == 1
    h = out[6]
    # the drop (220) and the discarded partial (100 + 120): 440; consumed 660 + dropped 220 = 880 received
    assert (h["gap"], h["lost"], h["yields"], h["t_end"]) == (1, 440, 1, 40000)
    assert h["gap_lost"] == 440


def test_unavailable_once_after_500ms(cap):
    # the hop 300 ms after the init (the 500 ms count from the hop); then the empty script: 50 ms timeouts
    out = cap(INIT + "advance 300000\n" + hop(1, 10000) + "steps 14\n")
    s = steps(out)
    assert s[1]["kind"] == "hop" and s[1]["cap"] == 1
    assert [d["kind"] for d in s].count("unavailable") == 1
    assert not steps(out, "restart")
    u = steps(out, "unavailable")[0]
    assert u["t"] == 801000 and u["cap"] == 0  # the hop ended its read at 301000


def test_restart_after_2s_and_retry_spacing(cap):
    out = cap(INIT + hop(1, 10000) + "steps 110\n")
    r = steps(out, "restart")
    assert len(r) == 1 and r[0]["t"] == 2001000 and r[0]["restarts"] == 1
    assert [d["t"] for d in out if d["kind"] == "stop"] == [2001000]
    # the first attempt was at 0: the re-init waits for 5 s (idle steps sleep 50 ms)
    assert [d["t"] for d in out if d["kind"] == "start"] == [0, 5001000]
    i_restart = out.index(r[0])
    i_start = next(i for i, d in enumerate(out) if d["kind"] == "start" and i > i_restart)
    assert {d["kind"] for d in out[i_restart + 1:i_start]} == {"sleep", "idle"}
    assert len(steps(out, "init_ok")) == 2


def test_failed_reinit_retries_every_5s_then_recovers(cap):
    script = ("init ok\ninit fail\ninit fail\ninit ok\n" + INIT + hop(1, 10000)
              + "step\n"                          # a timeout: the hop's wall time is 1000, t = 51000
              + "advance 2050000\nstep\nstep\n"   # unavailable, restart at 2101000
              + "step\n"                          # idle: no attempt before 5 s after the one at 0
              + "advance 2900000\nstep\n"         # 5051000: fails
              + "advance 4900000\nstep\n"         # 9951000: too early (sleeps 50 ms)
              + "advance 50000\nstep\n"           # 10051000: fails
              + "advance 5000000\nstep\n"         # 15051000: ok
              + hop(2, 15100000))
    out = cap(script)
    assert [d["t"] for d in out if d["kind"] == "start"] == [0, 5051000, 10051000, 15051000]
    s = steps(out)
    assert [d["kind"] for d in s] == ["init_ok", "hop", "idle", "unavailable", "restart", "idle", "init_failed",
                                      "idle", "init_failed", "init_ok", "hop"]
    assert s[6]["init"] == "enable" and s[8]["init_fail"] == 2
    assert s[9]["cap"] == 0 and s[10]["cap"] == 1  # capturing: a hop within 500 ms, not a re-init
    h = s[10]
    assert (h["gap"], h["lost"], h["t_end"]) == (1, 0, 15100000)
    assert h["gap_lost"] == gap_lost_samples(10000, 15100000, 0)


def test_recovery_after_hops_and_a_drop_dates_exactly(cap):
    script = INIT + "".join(hop(k, k * 10000) for k in range(1, 6))
    script += "dma 220 60000\nread 100 ok 1000\nstep\n"       # partial 100
    script += "drop 220\nread 50 ok 1000\nstep\n"             # drop: 220 + the partial 150 discarded
    script += "read 80 ok 1000\nstep\n"                       # partial 80, then 2 s of silence
    script += "advance 2100000\nstep\nstep\n"                 # unavailable, restart (the 80 discarded)
    script += "advance 2900000\nstep\n"                       # re-init at 5009000: the clock restarts
    script += "dma 220 5100000\nread 220 ok 1000\nstep\n"     # the new clock's first stamp
    out = cap(script)
    s = steps(out)
    assert [d["kind"] for d in s] == ["init_ok"] + ["hop"] * 5 + ["idle"] * 3 + ["unavailable", "restart",
                                                                                 "init_ok", "hop"]
    assert [d["t_end"] for d in s[1:6]] == [10000, 20000, 30000, 40000, 50000]
    h = s[-1]
    assert h["t_end"] == 5100000  # not in the future: the assembler restarted with the clock
    assert (h["gap"], h["lost"]) == (1, 220 + 150 + 80)
    assert h["gap_lost"] == gap_lost_samples(50000, 5100000, 450) == 110880


def test_fake_failures_fail_without_calling_start(cap):
    out = cap("step\nstep\nadvance 5000000\nstep\nadvance 5000000\nstep\n", fake=2)
    s = steps(out)
    assert [d["kind"] for d in s] == ["init_failed", "idle", "init_failed", "init_ok"]
    assert s[0]["init"] == "fake" and s[2]["init"] == "fake" and s[3]["init_fail"] == 2
    assert [d["t"] for d in out if d["kind"] == "start"] == [10050000]


def test_four_unblocked_hops_yield(cap):
    out = cap(INIT + "".join(hop(k, k * 10000, 100) for k in range(1, 5))
              + hop(5, 50000, 100))                     # the yield runs before the next pass
    kinds = [d["kind"] for d in out]
    assert kinds == ["start", "init_ok"] + ["hop"] * 4 + ["sleep", "hop"]
    assert out[5]["yields"] == 0 and out[7]["yields"] == 1
    # 5 is one in a row; 6, 7 unblocked, 8 blocked (resets), 9..11 unblocked: three in a row, no yield
    out = cap(INIT + "".join(hop(k, k * 10000, 100) for k in range(1, 5)) + hop(5, 50000, 100)
              + hop(6, 60000, 100) + hop(7, 70000, 100) + hop(8, 80000, 1000)
              + "".join(hop(k, k * 10000, 100) for k in range(9, 12)) + "step\n")
    assert [d["arg"] for d in out if d["kind"] == "sleep"] == ["tick"]
    assert steps(out)[-1]["yields"] == 1


def test_first_hop_after_boot_has_no_gap(cap):
    out = cap(INIT + "read 100 ok 1000\nstep\nread 0 timeout 50000\nstep\n"
              + "drop 220\ndma 220 10000\ndma 220 20000\ndma 220 30000\nread 220 ok 1000\nstep\n"
              + "read 220 ok 1000\nstep\n")
    s = steps(out)
    assert [d["kind"] for d in s] == ["init_ok", "idle", "idle", "idle", "hop"]
    assert (s[-1]["gap"], s[-1]["lost"]) == (0, 0)


def test_hop_wall_time_is_taken_after_the_caller_used_the_hop(cap):
    # the caller takes 600 ms with the hop (music_layered's front task blocked on its frame queue): the
    # 500 ms / 2 s timers count from the next step's start, as the loop's t1 after push_hop
    out = cap(INIT + hop(1, 10000) + "advance 600000\nsteps 12\n")
    s = steps(out)
    assert [d["kind"] for d in s[:3]] == ["init_ok", "hop", "idle"]
    u = steps(out, "unavailable")
    assert len(u) == 1 and u[0]["t"] == 601000 + 500000  # the next step started at 601000
    assert not steps(out, "restart")


def test_capture_code_lives_in_mic_capture():
    src = (ROOT / "Arduino/music_3d/audio_task.cpp").read_text()
    cap = (ROOT / "Arduino/music_3d/mic_capture.cpp").read_text()
    for s in ("i2s_new_channel", "i2s_channel_read", "IRAM_ATTR", "gpio_pulldown_en"):
        assert s not in src and s in cap, s
    assert "MicCapture" in src and '#include "../common/mic_pins.h"' in (ROOT / "Arduino/music_3d/mic_capture.h").read_text()
