"""Render Arduino/patterns_layered on the host and write an mp4 of the tree.

python -m xmas_lights.firmware_preview [PATTERN=playlist] [SECONDS=40] [--out PATH] [--fps 20] [--front-deg D] [--orbit]
"""
import argparse
import re
from pathlib import Path

import numpy as np

from .firmware_host import ROOT, SKETCH, _coordinates, build_host, list_patterns, render


def front_deg_default(text: str | None = None) -> float:
    """The firmware's front as an absolute azimuth: bulb 0's azimuth plus the sketch's `#define FRONT_DEG <offset>`
    (or the given .ino text's; offset 0 when absent)."""
    if text is None:
        text = (SKETCH / "patterns_layered.ino").read_text()
    m = re.search(r"^\s*#define\s+FRONT_DEG\s+(-?\d+(?:\.\d*)?)", text, re.M)
    return bulb0_deg() + (float(m.group(1)) if m else 0.0)


def bulb0_deg() -> float:
    """Azimuth of bulb 0 in degrees, like the firmware's bulb0_front_deg()."""
    c = _coordinates()
    return float(np.degrees(np.arctan2(c[0, 1], c[0, 0])))


def write_video(frames: np.ndarray, out: Path, fps: int, front_deg: float, orbit: bool) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter

    c = _coordinates()
    fig = plt.figure(figsize=(7.2, 7.2), dpi=100, facecolor="black")   # 720x720
    ax = fig.add_subplot(projection="3d", facecolor="black")
    ax.set_axis_off()
    half = (c.max(axis=0) - c.min(axis=0)).max() / 2 * 0.7   # crop to the tree
    mid = (c.max(axis=0) + c.min(axis=0)) / 2
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)
    ax.set_box_aspect((1, 1, 1))
    sc = ax.scatter(c[:, 0], c[:, 1], c[:, 2], s=14, c=frames[0] / 255.0, depthshade=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(out), dpi=100):
        for i, f in enumerate(frames):
            sc.set_facecolor(np.c_[f / 255.0, np.ones(len(f))])
            ax.view_init(elev=10, azim=front_deg + (i / fps * 12 if orbit else 0))
            writer.grab_frame(facecolor="black")
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pattern", nargs="?", default="playlist", help="pattern name, or playlist (default) for the whole show")
    ap.add_argument("seconds", nargs="?", type=float, default=40.0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--front-deg", type=float, default=None,
                    help="front offset from bulb 0's side, as -DFRONT_DEG=N (default: FRONT_DEG in the .ino)")
    ap.add_argument("--orbit", action="store_true", help="slowly orbit the camera")
    a = ap.parse_args(argv)
    exe = build_host()
    names = ["playlist", *list_patterns(exe)]
    if a.pattern not in names:
        ap.error(f"unknown pattern {a.pattern!r}; choose from: {', '.join(names)}")
    front = front_deg_default() if a.front_deg is None else bulb0_deg() + a.front_deg
    pattern = None if a.pattern == "playlist" else a.pattern
    frames, _ = render(exe, "composite", pattern=pattern, seconds=a.seconds, fps=a.fps, front_deg=front)
    out = a.out or ROOT / f"build/preview_{a.pattern}.mp4"
    return write_video(frames, out, a.fps, front, a.orbit)


if __name__ == "__main__":
    print(main())
