import sys
import time

__version__ = "0.1.0"
_T0 = time.monotonic()


def progress(msg: str) -> None:
    """Progress line on stderr (stdout keeps the results), stamped with the time since start."""
    t = int(time.monotonic() - _T0)
    print(f"[{t // 60:3d}:{t % 60:02d}] {msg}", file=sys.stderr, flush=True)


class CalibrationError(Exception):
    """User-facing calibration failure; the message says what to do."""
