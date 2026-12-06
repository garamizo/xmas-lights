"""22 kHz acceptance (spec 2026-12-05-sample-rate-22k, Acceptance 2): the beat tracker as shipped on master
(44.1 kHz) against this checkout's (22 kHz input stage), each fed its own rate's ffmpeg decode of the same
tracks, through the host driver's `track` mode (the whole tracker: front end, network, DBN, gates).

Usage: compare_rates.py --music DIR [--ref REV]
DIR holds the spike tracks (`beatlab.SONGS`; in the main checkout's spikes/music_beat/music/). REV (default
master) is the 44.1 kHz reference revision. Exit 0: mean F >= 0.98, every track >= 0.95, tempo within 2 BPM;
1: a criterion missed (or a track gave fewer than 3 beats); 2: a track is missing or does not decode."""
import argparse
import subprocess
import sys
import tarfile
import tempfile
from io import BytesIO
from pathlib import Path

import numpy as np

from xmas_lights import music

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beatlab import SONGS  # noqa: E402

ROOT = Path(music.__file__).resolve().parents[2]
TOL = 7  # frames at 100 fps: +-70 ms
MEAN_F, MIN_F, MAX_DBPM = 0.98, 0.95, 2.0


def decode(path, sr):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, "<f4")


def build_ref(rev, out):
    """music_host of `rev` (its tracker, its model_data.h, its driver) in `out`."""
    tar = subprocess.run(["git", "-C", str(ROOT), "archive", rev, "Arduino/music_3d", "tests/music_host.cpp"],
                         capture_output=True, check=True).stdout
    with tarfile.open(fileobj=BytesIO(tar)) as t:
        t.extractall(out, filter="data")
    fw, exe = out / "Arduino" / "music_3d", out / "music_host_ref"
    subprocess.run(["c++", "-std=c++17", "-O2", "-I", str(fw), str(out / "tests" / "music_host.cpp"),
                    str(fw / "beat_tracker.cpp"), "-o", str(exe)], check=True)
    return exe


def fmeasure(ref, est, tol=TOL):
    if len(ref) == 0 or len(est) == 0:
        return 0.0
    used = np.zeros(len(est), bool)
    hit = 0
    for r in ref:
        d = np.abs(est - r).astype(float)
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= tol:
            used[j] = True
            hit += 1
    p, r = hit / len(est), hit / len(ref)
    return 2 * p * r / (p + r) if p + r else 0.0


def bpm(frames):
    return 6000.0 / float(np.median(np.diff(frames)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--music", required=True, type=Path)
    ap.add_argument("--ref", default="master")
    a = ap.parse_args(argv)

    # preflight: every track present and decodable at both rates
    files = {}
    for name in SONGS:
        hits = sorted(a.music.glob(name + ".*"))
        if not hits:
            print(f"missing track: {name} (in {a.music})", file=sys.stderr)
            return 2
        files[name] = hits[0]
        for sr in (44100, music.SR):
            try:
                if len(decode(hits[0], sr)) < sr:
                    raise ValueError("under 1 s")
            except (subprocess.CalledProcessError, ValueError) as e:
                print(f"track {name} does not decode at {sr} Hz: {e}", file=sys.stderr)
                return 2

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        ref_exe, new_exe = build_ref(a.ref, d / "ref"), music.build_host(d)
        print(f"{'track':18s} {'beats 44.1k':>11s} {'beats 22k':>9s} {'F (70 ms)':>9s} {'BPM 44.1k':>9s} "
              f"{'BPM 22k':>8s}")
        fs, bad = [], []
        for name, path in files.items():
            x44, x22 = decode(path, 44100), decode(path, music.SR)
            n = min(len(x44) // 441, len(x22) // music.HOP)  # the same number of 10 ms hops
            a44 = music.run_host(ref_exe, "track", x44[:n * 441], cols=3)[:, 0]
            a22 = music.run_host(new_exe, "track", x22[:n * music.HOP], cols=3)[:, 0]
            if len(a44) < 3 or len(a22) < 3:
                print(f"{name:18s} {len(a44):11d} {len(a22):9d}  fewer than 3 beats: no tempo")
                bad.append(f"{name}: fewer than 3 beats")
                continue
            f, b44, b22 = fmeasure(a44, a22), bpm(a44), bpm(a22)
            fs.append(f)
            print(f"{name:18s} {len(a44):11d} {len(a22):9d} {f:9.3f} {b44:9.1f} {b22:8.1f}")
            if f < MIN_F:
                bad.append(f"{name}: F {f:.3f} < {MIN_F}")
            if abs(b44 - b22) > MAX_DBPM:
                bad.append(f"{name}: tempo {b44:.1f} vs {b22:.1f} BPM")
    mean = float(np.mean(fs)) if fs else 0.0
    print(f"mean F {mean:.3f} over {len(fs)} tracks")
    if mean < MEAN_F:
        bad.append(f"mean F {mean:.3f} < {MEAN_F}")
    for b in bad:
        print("FAIL", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
