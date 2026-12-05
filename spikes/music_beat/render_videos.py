"""Render mp4s with the music: out/<song>_grid[_<style>].mp4 (all trackers side by side) and
out/<song>_show[_<style>].mp4 (one big tree, madmom online). Fireworks files have no suffix.
Usage: python render_videos.py [--style ticktock|fireworks|pulse|sweep] [song ...]"""
import os, subprocess, sys
from multiprocessing import Pool
import cv2
import numpy as np
import beatlab as B

FPS = 30
OUT = os.path.join(B.HERE, "out")
SHOW_TRACKER = "madmom_online"
STYLE = sys.argv[sys.argv.index("--style") + 1] if "--style" in sys.argv else "fireworks"
SUFFIX = "" if STYLE == "fireworks" else "_" + STYLE


def strip(ev, ref, t, W, h=28, past=2.0, ahead=1.0):
    """Scrolling beat strip: reference ticks grey (downbeats red outline), the tracker's fired beats white
    (downbeats red); the 'now' line at 2/3 width. Future reference ticks show what is coming."""
    img = np.full((h, W, 3), 18, np.uint8)
    x = lambda tt: int((tt - t + past) / (past + ahead) * W)
    for tt, dn in zip(ref.t, ref.down):
        if t - past < tt < t + ahead:
            cv2.line(img, (x(tt), 2), (x(tt), h // 2 - 2), (80, 80, 230) if dn else (110, 110, 110), 2)
    for tt, dn in zip(ev.t, ev.down):
        if t - past < tt <= t:
            cv2.line(img, (x(tt), h // 2 + 2), (x(tt), h - 2), (60, 60, 255) if dn else (240, 240, 240), 2)
    for tt in ref.off_t:  # off-beats: short ticks
        if t - past < tt < t + ahead:
            cv2.line(img, (x(tt), h // 4), (x(tt), h // 2 - 2), (110, 110, 110), 1)
    for tt, g in zip(ev.off_t, ev.off_s):
        if t - past < tt <= t:
            cv2.line(img, (x(tt), h // 2 + 2), (x(tt), h // 2 + 2 + int(3 + 6 * g)), (243, 159, 255), 2)
    cv2.line(img, (x(t), 0), (x(t), h), (0, 200, 255), 1)
    return img


def label(text, W, h=34, sub=""):
    img = np.full((h, W, 3), 12, np.uint8)
    cv2.putText(img, text, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(img, sub, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 200, 160), 1, cv2.LINE_AA)
    return img


def encode(song, path, W, H, frames):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-i", B.song_path(song), "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "23", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()


def grid(song):
    P, ref = B.bulbs(), B.run("reference", song)
    keys = list(B.TRACKERS)
    evs = {k: B.run(k, song) for k in keys}
    sc = {k: B.score(ref, evs[k], dur=B.dur(song)) for k in keys}
    pw, ph = 360, 480
    n = int(len(B.load(song)) / B.SR * FPS)

    def frames():
        for i in range(n):
            t = i / FPS
            tiles = []
            for k in keys:
                lab, _, esp = B.TRACKERS[k]
                s = sc[k]
                sub = (f"speech only: fires {s['per_min']:.0f}/min (should be 0)" if song == "talk" else
                       f"beat F {s['beat_f']:.2f}" + (f"  down {s['down_f']:.2f}" if np.isfinite(s['down_f']) else "  (no downbeats)")
                       + (f"  off {s['off_f']:.2f}" if np.isfinite(s['off_f']) else ""))
                tiles.append(np.vstack([label(("[ESP32] " if esp else "[PC] ") + lab, pw, sub=sub),
                                        B.draw_tree(P, B.colors(P, evs[k], t, STYLE), pw, ph, angle=B.view_angle(STYLE, t)),
                                        strip(evs[k], ref, t, pw)]))
            cols = (len(tiles) + 1) // 2
            tiles += [np.zeros_like(tiles[0])] * (2 * cols - len(tiles))
            yield np.vstack([np.hstack(tiles[:cols]), np.hstack(tiles[cols:])])

    h = 2 * (34 + ph + 28)
    encode(song, os.path.join(OUT, f"{song}_grid{SUFFIX}.mp4"), (len(keys) + 1) // 2 * pw, h, frames())
    return song + "_grid"


def show(song):
    P, ev = B.bulbs(), B.run(SHOW_TRACKER, song)
    W, H = 720, 960
    n = int(len(B.load(song)) / B.SR * FPS)
    frames = (B.draw_tree(P, B.colors(P, ev, i / FPS, STYLE), W, H, angle=B.view_angle(STYLE, i / FPS)) for i in range(n))
    encode(song, os.path.join(OUT, f"{song}_show{SUFFIX}.mp4"), W, H, frames)
    return song + "_show"


def job(a):
    kind, song = a
    return (grid if kind == "grid" else show)(song)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    songs = [a for a in sys.argv[1:] if a not in ("--style", STYLE)] or B.SONGS
    with Pool(min(10, os.cpu_count())) as pool:
        for r in pool.imap_unordered(job, [(k, s) for s in songs for k in ("grid", "show")]):
            print("done", r, flush=True)
