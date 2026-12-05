"""Run every tracker on every song (default parameters, cached in cache/) and print the score table."""
import sys, time
import numpy as np
import beatlab as B

songs = sys.argv[1:] or B.SONGS
rows = []
for s in songs:
    ref = B.run("reference", s)
    for k, (label, _, esp) in B.TRACKERS.items():
        t0 = time.time()
        ev = B.run(k, s)
        sc = B.score(ref, ev, dur=B.dur(s))
        rows.append((s, k, sc))
        print(f"{s:11s} {k:14s} beats {len(ev.t):4d}  F {sc['beat_f']:.2f}  downbeat F {sc['down_f']:.2f}  "
              f"offset {sc['offset_ms']:+6.0f} ms  {sc['per_min']:5.0f}/min  ({time.time() - t0:.1f} s)", flush=True)
print("\nmean over songs")
for k in B.TRACKERS:
    r = [sc for s, kk, sc in rows if kk == k]
    print(f"{k:14s} F {np.nanmean([x['beat_f'] for x in r]):.2f}  downbeat F {np.nanmean([x['down_f'] for x in r]):.2f}  "
          f"offset {np.nanmedian([x['offset_ms'] for x in r]):+.0f} ms")
