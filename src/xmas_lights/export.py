"""Orientation, normalization, gap fill, quality gates and header writing (spec §8-9)."""
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np

from xmas_lights import CalibrationError
from xmas_lights.sfm_triangulate import BulbFit

MIN_POINTS = 10
MAX_INTERP_GAP = 3
AXIS_WARN_DEG = 15.0


def _finite(points: np.ndarray) -> np.ndarray:
    pts = points[np.isfinite(points).all(axis=1)]
    if len(pts) < MIN_POINTS:
        raise CalibrationError(
            f"too few bulbs reconstructed ({len(pts)}); record again with the whole tree in view"
        )
    return pts


def _z_range(z: np.ndarray) -> tuple[float, float]:
    z0, z1 = np.quantile(z, [0.001, 0.999])
    if z1 - z0 < 1e-9 * max(1.0, np.abs(z).max()):
        raise CalibrationError("too few bulbs reconstructed: they have no height; record again")
    return z0, z1


def orient(points: np.ndarray, centers: np.ndarray, ups: np.ndarray) -> tuple[np.ndarray, str | None]:
    pts = _finite(points)
    up = np.linalg.svd(centers - centers.mean(axis=0))[2][2]
    if up @ ups.mean(axis=0) < 0:
        up = -up
    _z_range(pts @ up)
    pca = np.linalg.svd(pts - pts.mean(axis=0))[2][0]
    angle = np.degrees(np.arccos(min(1.0, abs(pca @ up))))
    warning = None
    if angle > AXIS_WARN_DEG:
        warning = (
            f"camera-path up axis and bulbs' main axis differ by {angle:.0f} deg; "
            "keeping the camera-path axis (walk at a constant height)"
        )
    x = np.cross([0, 1.0, 0] if abs(up[1]) < 0.9 else [1.0, 0, 0], up)
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(up, x), up]), warning


def normalize(points_world: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = _finite(points_world) @ R.T
    z0, z1 = _z_range(p[:, 2])
    s = 100.0 / (z1 - z0)
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = -s * np.array([*np.median(p[:, :2], axis=0), z0])
    return points_world @ T[:3, :3].T + T[:3, 3], T


def coverage_deg(centers_tree: np.ndarray) -> float:
    az = np.sort(np.degrees(np.arctan2(centers_tree[:, 1], centers_tree[:, 0])))
    gaps = np.r_[np.diff(az), 360 - (az[-1] - az[0])]
    return float(360 - gaps.max())


def gap_fill(points: np.ndarray, per_strip: int = 50) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    out = points.copy()
    filled = ~np.isfinite(points).all(axis=1)
    flagged = np.zeros(len(points), bool)
    median = np.nanmedian(points[~filled], axis=0) if (~filled).any() else np.full(3, np.nan)
    for s in range(0, len(points), per_strip):
        miss = filled[s : s + per_strip]
        have = np.flatnonzero(~miss)
        idx = np.flatnonzero(miss)
        if len(have) == 0:
            out[s : s + per_strip] = median
            flagged[s : s + per_strip] = True
            continue
        seg = points[s : s + per_strip]
        for k in range(3):
            # np.interp copies the end values outside [have[0], have[-1]]: strip ends copy the nearest
            out[s + idx, k] = np.interp(idx, have, seg[have, k])
        j = np.searchsorted(have, idx)
        prev = np.where(j > 0, have[np.maximum(j - 1, 0)], -1)
        nxt = np.where(j < len(have), have[np.minimum(j, len(have) - 1)], len(seg))
        flagged[s + idx] = nxt - prev - 1 > MAX_INTERP_GAP
    return out, filled, flagged


def evaluate_gates(
    fits: list[BulbFit], points_tree: np.ndarray, coverage: float, per_strip: int = 50
) -> list[tuple[str, bool, str]]:
    ok = np.array([f.status == "ok" for f in fits]) & np.isfinite(points_tree).all(axis=1)
    frac = ok.mean()
    rms = np.array([f.rms_px for f in fits])[ok]
    med = float(np.median(rms)) if len(rms) else np.inf
    # pairs of adjacent IDs in the same strip, both reconstructed
    i = np.flatnonzero(ok[:-1] & ok[1:] & ((np.arange(len(ok) - 1) + 1) % per_strip != 0))
    d = np.linalg.norm(points_tree[i + 1] - points_tree[i], axis=1)
    cont = float((d <= 3 * np.median(d)).mean()) if len(d) else 0.0
    return [
        ("reconstructed", bool(frac >= 0.9), f"{ok.sum()}/{len(ok)} IDs reconstructed ({frac:.0%}, need 90%)"),
        ("reprojection", bool(med < 2.0), f"median reprojection error {med:.2f} px at 1080p (need < 2)"),
        ("coverage", bool(coverage >= 270), f"camera azimuth coverage {coverage:.0f} deg (need 270); walk all the way around"),
        ("continuity", bool(cont >= 0.95), f"{cont:.0%} of consecutive bulb pairs within 3x median spacing (need 95%)"),
    ]


def tree_dims(cart: np.ndarray, reconstructed: np.ndarray) -> tuple[float, float]:
    rec = cart[reconstructed].astype(float)
    bottom = rec[rec[:, 2] <= np.quantile(rec[:, 2], 0.2)]
    return float(cart[:, 2].max()), float(2 * np.percentile(np.hypot(bottom[:, 0], bottom[:, 1]), 95))


def to_int8(points: np.ndarray) -> np.ndarray:
    if not np.isfinite(points).all():
        raise CalibrationError("non-finite bulb coordinate; cannot write the header")
    r = np.rint(points)
    if r.min() < -128 or r.max() > 127:
        raise CalibrationError(f"bulb coordinate out of int8 range [{r.min():.0f}, {r.max():.0f}]")
    return r.astype(np.int8)


def parse_num_leds(text: str) -> int:
    m = re.findall(r"^\s*#define\s+NUM_LEDS\s+(\d+)", text, re.M)
    if len(m) != 1:
        raise CalibrationError(f"expected one '#define NUM_LEDS <n>', found {len(m)}")
    return int(m[0])


_SPANS = {
    "height": re.compile(r"const float height\s*=\s*([^;]*);"),
    "diameter": re.compile(r"const float diameter\s*=\s*([^;]*);"),
    "cartesian": re.compile(r"const int8_t cartesian\s*\[\s*NUM_LEDS\s*\]\s*\[\s*3\s*\]\s*=\s*\{(.*?)\};", re.S),
}


def _rows(cart: np.ndarray) -> str:
    return "\n" + ",\n".join("    {%d, %d, %d}" % tuple(map(int, r)) for r in cart) + "\n"


def _spans(text: str) -> list[tuple[int, int, str]]:
    out = []
    for name, pat in _SPANS.items():
        m = list(pat.finditer(text))
        if len(m) != 1:
            raise CalibrationError(f"header must contain exactly one '{name}' definition, found {len(m)}; not editing it")
        out.append((*m[0].span(1), name))
    return sorted(out)


def _outside(text: str, spans) -> list[str]:
    edges = [0] + [x for s, e, _ in spans for x in (s, e)] + [len(text)]
    return [text[edges[k] : edges[k + 1]] for k in range(0, len(edges), 2)]


def update_header(text: str, cart: np.ndarray, height: float, diameter: float) -> str:
    n = parse_num_leds(text)
    if len(cart) != n:
        raise CalibrationError(f"header NUM_LEDS is {n} but {len(cart)} bulbs were calibrated")
    spans = _spans(text)
    new = {"height": f"{height:g}", "diameter": f"{diameter:g}", "cartesian": _rows(cart)}
    parts = _outside(text, spans)
    out = parts[0] + "".join(new[name] + parts[k + 1] for k, (_, _, name) in enumerate(spans))
    assert _outside(out, _spans(out)) == parts, "header text outside the replaced spans changed"
    return out


def snippet(cart: np.ndarray, height: float, diameter: float) -> str:
    return (
        f"#define NUM_LEDS    {len(cart)}\n\n"
        f"const float height = {height:g};  // tree height\n"
        f"const float diameter = {diameter:g};  // tree base diameter\n\n\n"
        f"const int8_t cartesian[NUM_LEDS][3] = {{{_rows(cart)}}};\n"
    )


def write_header_atomic(path: Path, text: str) -> None:
    path = Path(path)
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
        try:
            data = text.encode()
            while data:
                data = data[os.write(fd, data) :]
            os.fsync(fd)
        finally:
            os.close(fd)
        shutil.copymode(path, tmp)  # mkstemp creates 0600
        shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
        os.replace(tmp, path)
    except OSError as e:
        if tmp is not None and os.path.exists(tmp):
            os.unlink(tmp)
        raise CalibrationError(f"could not write {path}: {e}") from e
