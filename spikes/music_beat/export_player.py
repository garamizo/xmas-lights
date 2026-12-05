"""Export the live player: out/player.html, out/player/data.json (bulbs + every tracker's events per clip) and
out/player/<clip>.m4a (AAC, plays in every browser). Usage: python export_player.py"""
import json, os, shutil, subprocess
import numpy as np
import beatlab as B

OUT = os.path.join(B.HERE, "out", "player")


def r(a, nd=3):
    return [round(float(x), nd) for x in np.asarray(a, float)]


def main():
    os.makedirs(OUT, exist_ok=True)
    data = dict(bulbs=B.bulbs().astype(int).tolist(), xmas_hues=B.XMAS_HUES,
                trackers={k: dict(label=v[0], esp32=v[2]) for k, v in B.TRACKERS.items()}, songs={})
    for s in B.SONGS:
        evs = {}
        for k in B.TRACKERS:
            ev = B.run(k, s)
            evs[k] = dict(t=r(ev.t), down=[int(x) for x in ev.down], s=r(ev.strength, 2), off_t=r(ev.off_t),
                          off_s=r(ev.off_s, 2), bpm_t=r(ev.bpm_t, 2), bpm=r(ev.bpm, 1))
        ref = B.run("reference", s)
        sc = {k: B.score(ref, B.run(k, s), dur=B.dur(s)) for k in B.TRACKERS}
        data["songs"][s] = dict(audio=f"player/{s}.m4a", dur=round(B.dur(s), 2), events=evs,
                                scores={k: {m: (None if not np.isfinite(v) else round(v, 2)) for m, v in d.items()} for k, d in sc.items()})
        m4a = os.path.join(OUT, f"{s}.m4a")
        if not os.path.exists(m4a):
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", B.song_path(s), "-vn", "-c:a", "aac", "-b:a", "160k", m4a], check=True)
    json.dump(data, open(os.path.join(OUT, "data.json"), "w"), separators=(",", ":"))
    shutil.copy(os.path.join(B.HERE, "player.html"), os.path.join(B.HERE, "out", "player.html"))
    print("wrote", OUT, f"{os.path.getsize(os.path.join(OUT, 'data.json')) / 1e3:.0f} kB data")


if __name__ == "__main__":
    main()
