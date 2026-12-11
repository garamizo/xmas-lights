"""`xmas-calibrate VIDEO [--header PATH] [--force]`: bulb coordinates from a walk-around video (spec §10)."""
import argparse
import logging
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from xmas_lights import CalibrationError
from xmas_lights.blinkcode import MAX_BULBS
from xmas_lights.export import (
    coverage_deg, evaluate_gates, face_x, gap_fill, heading_warning, header_spans, normalize, orient, parse_num_leds, save_outputs, to_int8,
    tree_dims, update_header, write_header_atomic)
from xmas_lights.sfm_triangulate import bulb_keypoints, camera_centers, camera_ups, observations, run_sfm, triangulate
from xmas_lights.track_decode import assign_ids, fit_clock, scan_video

DEFAULT_BULBS = 450  # the tree; keep equal to LED_COUNT in the calibration sketch
log = logging.getLogger(__name__)


def _read(path: Path) -> str:
    try:
        with open(path, newline="") as f:  # keep CRLF/LF byte-for-byte
            return f.read()
    except OSError as e:
        raise CalibrationError(f"cannot read {path}: {e}") from e


def bulb_count(header: Path | None) -> int:
    if header is None:
        return DEFAULT_BULBS
    text = _read(header)
    n = parse_num_leds(text)
    header_spans(text)  # refuse a header we could not edit before spending a whole run
    # shortcut: reads the sketch's default LED_COUNT, so a -DLED_COUNT flash override goes unchecked
    sketch = header.parent.parent / "calibrate_blinker" / "calibrate_blinker.ino"
    if not sketch.is_file():
        raise CalibrationError(
            f"calibration sketch not found at {sketch}; --header must point into the repo's "
            "Arduino/music_layered/ so the sketch in Arduino/calibrate_blinker/ is found")
    n_sketch = parse_num_leds(_read(sketch), "LED_COUNT")
    if n != n_sketch:
        raise CalibrationError(
            f"{header} has NUM_LEDS {n} but the calibration sketch {sketch} has LED_COUNT {n_sketch}; "
            "make them equal and reflash the sketch")
    if n > MAX_BULBS:
        raise CalibrationError(f"NUM_LEDS {n} exceeds the blink code limit of {MAX_BULBS}")
    return n


def run(video: Path, header: Path | None, force: bool) -> int:
    n = bulb_count(header)
    out = video.parent / f"{video.stem}_calib"
    # checked before the output dir is wiped
    if header is not None and header.resolve().is_relative_to(out.resolve()):
        raise CalibrationError(f"header {header} is inside the output dir {out}, which is deleted on each run")
    cap = cv2.VideoCapture(str(video))
    opened = cap.isOpened()
    cap.release()
    if not opened:
        raise CalibrationError(f"cannot open video {video}")
    try:
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir()
    except OSError as e:
        raise CalibrationError(f"cannot create output dir {out}: {e}") from e

    log.info("scanning %s: blob tracks and keyframes", video)
    scan = scan_video(video, out / "keyframes")
    log.info("decoding %d tracks", len(scan.tracks))
    clock = fit_clock(scan.tracks)
    decoded = assign_ids(scan.tracks, clock, n)
    cams = run_sfm(bulb_keypoints(scan.tracks, decoded, scan.keyframes), scan.keyframes, out / "keyframes", out / "sfm")
    obs = observations(decoded, cams.poses)  # unfiltered: track numbers index into `decoded`
    log.info("triangulating bulbs from %d camera poses", len(cams.poses))
    points_world, fits = triangulate(obs, cams, n)
    log.info("orienting, gap fill, quality gates")
    R, warning = orient(points_world, camera_centers(cams), camera_ups(cams))
    if warning:
        log.warning("warning: %s", warning)
    points_tree, T = normalize(points_world, R)
    T = face_x(T, gap_fill(points_tree)[0][0])  # bulb 0 (gap filled if unseen) on +x
    points_tree = points_world @ T[:3, :3].T + T[:3, 3]
    centers_tree = camera_centers(cams) @ T[:3, :3].T + T[:3, 3]
    filled_pts, filled, flagged = gap_fill(points_tree)
    if heading := heading_warning(filled_pts, filled):
        log.warning("warning: %s", heading)
    try:
        cart, overflow = to_int8(filled_pts), None
    except CalibrationError as e:  # still write results and report (float points) for diagnosis
        cart, overflow = filled_pts, e
    height, diameter = tree_dims(cart, ~filled)
    gates = evaluate_gates(fits, points_tree, coverage_deg(centers_tree))
    save_outputs(out, dict(
        cart=cart, height=height, diameter=diameter, points_world=points_world, points_tree=points_tree,
        fits=fits, filled=filled, flagged=flagged, centers_tree=centers_tree, poses=cams.poses, gates=gates,
        camera_params={"model": cams.camera.model.name, "params": list(map(float, cams.camera.params))}))
    if overflow is not None:
        raise overflow

    passed = all(ok for _, ok, _ in gates)
    if header is not None and (passed or force):
        write_header_atomic(header, update_header(_read(header), cart, height, diameter))
    status = np.array([f.status for f in fits])
    rms = [f.rms_px for f in fits if f.status == "ok"]
    code = 0 if passed or force else 2
    print(f"reconstructed {(status == 'ok').sum()} / filled {filled.sum()} / ambiguous "
          f"{(status == 'ambiguous').sum()} / total {n}")
    print(f"merged blobs (colour not used) {scan.merged_fraction:.1%} of detections")
    print(f"median reprojection error {np.median(rms) if rms else float('nan'):.2f} px at 1080p")
    for _, ok, msg in gates:
        print(f"  {'PASS' if ok else 'FAIL'} {msg}")
    if not passed:
        print("quality gates failed" + (", bypassed by --force" if force else "; header left untouched"))
    print(f"outputs: {out}" + (f"; header: {header}" if header is not None and code == 0 else ""))
    print(f"exit status {code}")
    return code


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="xmas-calibrate", description="Calibrate bulb coordinates from a video.")
    p.add_argument("video", type=Path)
    p.add_argument("--header", type=Path, help="coordinates.h to update (default: 450 bulbs, no header)")
    p.add_argument("--force", action="store_true", help="write the header even if quality gates fail")
    a = p.parse_args(argv)
    # progress and warnings on stderr, results on stdout; library callers stay quiet unless they configure logging
    pkg = logging.getLogger("xmas_lights")
    if not pkg.handlers:  # main() may run several times in one process (tests)
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S"))
        pkg.addHandler(handler)
    pkg.setLevel(logging.INFO)
    try:
        return run(a.video, a.header, a.force)
    except CalibrationError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
