"""Build and run the host (PC) harness for Arduino/patterns_layered."""
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SKETCH = ROOT / "Arduino/patterns_layered"
_FASTLED_SRCS = ["noise", "hsv2rgb", "colorpalettes", "lib8tion", "crgb"]


def fastled_dir() -> Path:
    env = os.environ.get("XMAS_FASTLED")
    return Path(env) if env else SKETCH / ".pio/libdeps/nodemcu-32s/FastLED"


def build_host(build_dir: Path = ROOT / "build/patterns_host") -> Path:
    fl = fastled_dir()
    if not (fl / "src").is_dir():
        raise FileNotFoundError(f"FastLED source not found at {fl}; run: pio pkg install -d Arduino/patterns_layered")
    build_dir.mkdir(parents=True, exist_ok=True)
    exe = build_dir / "patterns_host"
    srcs = [SKETCH / "host/patterns_host.cpp"]
    srcs += [fl / "src" / f"{n}.cpp" for n in _FASTLED_SRCS]
    srcs += sorted((fl / "src/fl").glob("*.cpp"))
    deps = [*srcs, *SKETCH.glob("*.h"), *(SKETCH / "host").glob("*.h"), *(SKETCH / "host").glob("*.cpp"), ROOT / "Arduino/patterns_3d/coordinates.h"]
    if exe.exists() and exe.stat().st_mtime > max(p.stat().st_mtime for p in deps):
        return exe
    cmd = ["c++", "-std=gnu++17", "-O1", "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections",
           "-DFASTLED_STUB_IMPL", "-DFASTLED_USE_STUB_ARDUINO", f"-I{fl / 'src'}", f"-I{SKETCH}",
           "-include", str(SKETCH / "host/arduino_compat.h"), "-o", str(exe), *map(str, srcs), "-lpthread"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"host build failed:\n{r.stderr}")
    return exe


def build_layered_host(build_dir: Path = ROOT / "build/layered_host") -> Path:
    """Compile `tests/layered_host.cpp` (the music_layered driver) with `build_host`'s FastLED stub flags plus
    `-I Arduino/music_3d -I Arduino/music_layered`; rebuilt only when a source or header is newer."""
    return _build_layered(ROOT / "tests/layered_host.cpp", Path(build_dir) / "layered_host")


def build_layered_live(build_dir: Path = ROOT / "build/layered_live") -> Path:
    """Compile `Arduino/music_layered/host/live_frames.cpp` (music_layered's draw loop for the live portal), as
    `build_layered_host`."""
    return _build_layered(ROOT / "Arduino/music_layered/host/live_frames.cpp", Path(build_dir) / "live_frames")


def _build_layered(main: Path, exe: Path) -> Path:
    fl = fastled_dir()
    if not (fl / "src").is_dir():
        raise FileNotFoundError(f"FastLED source not found at {fl}; run: pio pkg install -d Arduino/patterns_layered")
    exe.parent.mkdir(parents=True, exist_ok=True)
    m3, ml = ROOT / "Arduino/music_3d", ROOT / "Arduino/music_layered"
    srcs = [main]
    srcs += [fl / "src" / f"{n}.cpp" for n in _FASTLED_SRCS]
    srcs += sorted((fl / "src/fl").glob("*.cpp"))
    deps = [*srcs, *SKETCH.glob("*.h"), *(SKETCH / "host").glob("*.h"), *m3.glob("*.h"), *ml.glob("*.h"),
            ROOT / "Arduino/patterns_3d/coordinates.h"]
    if exe.exists() and exe.stat().st_mtime > max(p.stat().st_mtime for p in deps):
        return exe
    cmd = ["c++", "-std=gnu++17", "-O1", "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections",
           "-DFASTLED_STUB_IMPL", "-DFASTLED_USE_STUB_ARDUINO", f"-I{fl / 'src'}", f"-I{SKETCH}", f"-I{m3}",
           f"-I{ml}", "-include", str(SKETCH / "host/arduino_compat.h"), "-o", str(exe), *map(str, srcs),
           "-lpthread"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{exe.name} build failed:\n{r.stderr}")
    return exe


def run(exe: Path, *args: str) -> str:
    r = subprocess.run([str(exe), *args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{exe.name} {' '.join(args)} exited {r.returncode}:\n{r.stderr}")
    return r.stdout


def list_patterns(exe: Path) -> list[str]:
    return run(exe, "list").split()


def render(exe: Path, layer: str, *, pattern: str | None = None, seconds: float, fps: float = 20,
           start_ms: int = 0, seed: int = 1, front_deg: float = 0.0, jitter: bool = False):
    """Run the host renderer: (frames uint8 (n, NUM_LEDS, 3), [(pattern name, start now), ...])."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "frames.bin"
        args = ["render", "--layer", layer, "--seconds", repr(float(seconds)), "--fps", repr(float(fps)),
                "--start-ms", str(start_ms), "--seed", str(seed), "--front-deg", repr(float(front_deg)),
                "--out", str(out)]
        if pattern:
            args += ["--pattern", pattern]
        if jitter:
            args.append("--jitter")
        stdout = run(exe, *args)
        raw = np.fromfile(out, dtype=np.uint8)
    events = [(p[1], int(p[2])) for p in (ln.split() for ln in stdout.splitlines()) if p and p[0] == "start"]
    return raw.reshape(-1, _coordinates().shape[0], 3), events


def _coordinates() -> np.ndarray:
    text = (ROOT / "Arduino/patterns_3d/coordinates.h").read_text()
    body = text[text.index("cartesian[NUM_LEDS][3]"):]
    body = body[body.index("{"):body.index("};")]
    return np.array([[int(v) for v in m] for m in re.findall(r"\{\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\}", body)], dtype=float)


def bulb_fields(front_deg: float = 0.0) -> dict[str, np.ndarray]:
    """h (0..1 over z) and angle (rad), computed like geometry_init (front_deg only affects u)."""
    c = _coordinates()
    z = c[:, 2]
    span = z.max() - z.min()
    f = np.radians(front_deg)
    return {"h": (z - z.min()) / span if span > 0 else np.zeros_like(z), "angle": np.arctan2(c[:, 1], c[:, 0]),
            "radius": np.hypot(c[:, 0], c[:, 1]), "u": -c[:, 0] * np.sin(f) + c[:, 1] * np.cos(f)}


def glow() -> np.ndarray:
    return np.array([40, 18, 3], dtype=np.uint8)


def output(frames: np.ndarray) -> np.ndarray:
    """Per-frame mean of all channels over all bulbs, / 255."""
    return frames.reshape(len(frames), -1).mean(axis=1) / 255.0
