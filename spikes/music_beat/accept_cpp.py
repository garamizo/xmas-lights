"""Task 9 / spec tests 8 and 12: the firmware's C++ tracker (host build) on the spike's clips.

    .env/bin/python spikes/music_beat/accept_cpp.py

Test 8: beat F / downbeat F of madmom_lite (the spike's baseline) and madmom_cpp (beatlab.madmom_cpp: the C++
through the host driver, board defaults) on the five songs and two mixes; test 12: calm fraction after 8 s on all
eight clips against the portal's table, stop latency of three cut songs, and no stop before a song's last 3 s.
Not CI: needs madmom and the music clips. Prints per-hop host compute for reference (not a board number).
"""
import os, subprocess, sys, tempfile, time
import numpy as np
import beatlab as B
sys.path.insert(0, os.path.join(B.REPO, "src"))
from xmas_lights import music

MUSIC7 = [s for s in B.SONGS if s != "talk"]
PORTAL_CALM = {"choice": 0.00, "vibeace": 0.09, "fishin": 0.00, "nutcracker": 0.25, "sweetwaltz": 0.00,
               "vibeace_talk": 0.70, "nutcracker_talk": 0.60, "talk": 1.00}
CUT = ["choice", "vibeace", "nutcracker"]
SR = music.SR  # the firmware tracker's input rate
fails = []


def check(ok, msg):
    print(("ok    " if ok else "MISS  ") + msg)
    if not ok:
        fails.append(msg)


def timing(exe_dir, x):
    """Mean / max microseconds per push_hop of the host build (board defaults), one pass over x."""
    src = os.path.join(exe_dir, "timing.cpp")
    open(src, "w").write('''#include <chrono>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include "beat_tracker.h"
int main(int, char** argv) {
  FILE* f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  std::vector<float> x(n / 4); if (fread(x.data(), 4, x.size(), f) != x.size()) return 1;
  static music::BeatTracker trk{music::TrackerConfig{}};
  double sum = 0, mx = 0; size_t T = x.size() / music::kHop;
  for (size_t i = 0; i < T; i++) {
    music::BeatEvent ev; auto a = std::chrono::steady_clock::now();
    trk.push_hop(&x[i * music::kHop], (int64_t)(i + 1) * 10000, &ev);
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count();
    sum += us; if (us > mx) mx = us;
  }
  printf("%f %f\\n", sum / T, mx); return 0; }
''')
    exe = os.path.join(exe_dir, "timing")
    fw = os.path.join(B.REPO, "Arduino", "music_layered")
    subprocess.run(["c++", "-std=c++17", "-O2", "-I", fw, src, os.path.join(fw, "beat_tracker.cpp"), "-o", exe], check=True)
    raw = os.path.join(exe_dir, "x.f32")
    x[:len(x) // music.HOP * music.HOP].astype("<f4").tofile(raw)
    a, b = subprocess.check_output([exe, raw]).split()
    return float(a), float(b)


def main():
    work = tempfile.mkdtemp(prefix="accept_cpp_")
    host = music.build_host(work)
    B._HOST = host
    # ---- test 8
    print("== test 8: beat F / downbeat F (first 5 s skipped, +-70 ms)")
    print(f"{'clip':16s}{'lite beatF':>11s}{'lite downF':>11s}{'cpp beatF':>11s}{'cpp downF':>11s}{'cpp beats':>10s}{'cpp downs':>10s}")
    rows = {}
    for s in MUSIC7:
        ref = B.run("reference", s)
        sc = {k: B.score(ref, B.run(k, s), dur=B.dur(s)) for k in ("madmom_lite", "madmom_cpp")}
        ev = B.run("madmom_cpp", s)
        rows[s] = sc
        print(f"{s:16s}{sc['madmom_lite']['beat_f']:11.3f}{sc['madmom_lite']['down_f']:11.3f}"
              f"{sc['madmom_cpp']['beat_f']:11.3f}{sc['madmom_cpp']['down_f']:11.3f}{len(ev.t):10d}{int(ev.down.sum()):10d}")
    m = lambda k, f: float(np.mean([rows[s][k][f] for s in MUSIC7]))
    bl, bc, dl, dc = m("madmom_lite", "beat_f"), m("madmom_cpp", "beat_f"), m("madmom_lite", "down_f"), m("madmom_cpp", "down_f")
    print(f"{'mean (7)':16s}{bl:11.3f}{dl:11.3f}{bc:11.3f}{dc:11.3f}")
    print("sweetwaltz (waltz):", {k: {f: round(v[f], 3) for f in ("beat_f", "down_f")} for k, v in rows["sweetwaltz"].items()})
    check(all(np.isfinite(rows[s]["madmom_cpp"][f]) for s in MUSIC7 for f in ("beat_f", "down_f")), "all 7 beat F and down F finite")
    check(abs(bc - 0.88) <= 0.02, f"mean beat F {bc:.3f} within 0.02 of 0.88 (lite {bl:.3f})")
    check(dc >= 0.33, f"mean downbeat F {dc:.3f} >= 0.33 (lite {dl:.3f})")
    # ---- test 12
    print("\n== test 12: calm after 8 s, stop gate (conf mode, board defaults)")
    print(f"{'clip':16s}{'cpp calm':>9s}{'portal':>8s}{'diff':>7s}{'first stop (s)':>16s}{'clip end-3 s':>14s}")
    tot_us, tot_hops, max_us = 0.0, 0, 0.0
    for s in B.SONGS:
        x = B.load(s, SR)
        d = music.run_conf(host, x)
        t = d["t_us"] / 1e6
        calm = float(d["calm"][t > 8].mean())
        st = np.flatnonzero(d["stopped"] > 0.5)
        first = t[st[0]] if len(st) else float("nan")
        end3 = len(x) / SR - 3
        print(f"{s:16s}{calm:9.2f}{PORTAL_CALM[s]:8.2f}{calm - PORTAL_CALM[s]:+7.2f}{first:16.2f}{end3:14.2f}")
        check(abs(calm - PORTAL_CALM[s]) <= 0.10, f"{s}: calm {calm:.2f} vs portal {PORTAL_CALM[s]:.2f}")
        if s == "talk":  # speech, not a song: its pauses stop it, as in the portal (Session: first stop 15.76 s too)
            print(f"      (talk is not a song: first stop {first:.2f} s is informational; the portal's Session stops at 15.76 s)")
        else:
            check(not len(st) or first >= end3, f"{s}: no stop before its last 3 s (first {first:.2f}, bound {end3:.2f})")
        a, b = timing(work, x)
        tot_us += a * (len(x) // music.HOP); tot_hops += len(x) // music.HOP; max_us = max(max_us, b)
    noise = (np.random.default_rng(0).normal(0.0, 1.0, 6 * SR) * 10 ** (-50 / 20)).astype(np.float32)
    for s in CUT:
        x = np.concatenate([B.load(s, SR)[:15 * SR], noise])
        d = music.run_conf(host, x)
        t = d["t_us"] / 1e6
        st = np.flatnonzero((d["stopped"] > 0.5) & (t > 15))
        lat = t[st[0]] - 15 if len(st) else float("inf")
        pre = np.flatnonzero(d["stopped"][t <= 15] > 0.5)
        print(f"{s:16s}cut at 15 s: stop latency {lat:.2f} s; stopped before the cut: {len(pre)} hops")
        check(lat <= 1.2, f"{s}: stopped {lat:.2f} s after the cut (<= 1.2 s)")
    print(f"\nhost compute (x86, -O2, not a board number): mean {tot_us / tot_hops:.0f} us/hop over {tot_hops} hops, max {max_us:.0f} us")
    print("\nRESULT:", "all checks pass" if not fails else f"{len(fails)} miss(es): " + "; ".join(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
