"""Build and run the host (PC) harness for Arduino/patterns_layered."""
import os
import subprocess
from pathlib import Path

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
    deps = [*srcs, *SKETCH.glob("*.h"), SKETCH / "host/arduino_compat.h", ROOT / "Arduino/patterns_3d/coordinates.h"]
    if exe.exists() and exe.stat().st_mtime > max(p.stat().st_mtime for p in deps):
        return exe
    cmd = ["c++", "-std=gnu++17", "-O1", "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections",
           "-DFASTLED_STUB_IMPL", "-DFASTLED_USE_STUB_ARDUINO", f"-I{fl / 'src'}", f"-I{SKETCH}",
           "-include", str(SKETCH / "host/arduino_compat.h"), "-o", str(exe), *map(str, srcs), "-lpthread"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"host build failed:\n{r.stderr}")
    return exe


def run(exe: Path, *args: str) -> str:
    r = subprocess.run([str(exe), *args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{exe.name} {' '.join(args)} exited {r.returncode}:\n{r.stderr}")
    return r.stdout
