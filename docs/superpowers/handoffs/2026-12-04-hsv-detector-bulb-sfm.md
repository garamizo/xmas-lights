# Handoff: HSV bulb detector and bulb-only SfM (2026-12-04)

Branch `feat/bulb-lab`, merged into `master`. The new walk-around video
`~/Videos/tree_calib_450.mp4` (450 bulbs, dark room, unclipped bulb cores; camera settings in the
README recording guide) now calibrates end to end in production.

## Result on tree_calib_450.mp4

`xmas-calibrate ~/Videos/tree_calib_450.mp4` exits 0 (outputs in `~/Videos/tree_calib_450_calib/`;
no `--header`, so no header was written; `just calibrate` would write it):

| | old pipeline | now |
|---|---|---|
| bulbs decoded and observed | 285 | 397 |
| reconstructed | 261 (58%), room SfM posed 12% of keyframes | 366 (81.3%), 250/250 keyframes posed |
| gap filled | - | 84 |
| ambiguous (one ID on two tracks) | - | 12 |
| median reprojection | - | 0.85 px at 1080p |

All four gates pass (reconstructed >= 70%, reprojection < 2 px, azimuth 351 deg, strand continuity 100%).
Scan takes ~8 min for the 90 s video; SfM ~30 s.

## What changed

- **Detector** (`track_decode._detect_blobs`): green / red masks by HSV (green H 40-100, red H <= 20 or
  >= 170, S >= 60, V >= 80), disk closing (2 px), blobs >= 12 px; V-weighted centroid; colour =
  (sum G - sum R) / (sum G + sum R) over the blob. Flagged `merged` (colour and position not used):
  a green and a red blob that touch, and a blob with two peaks and a deep dip between (two bulbs of
  one colour fused by glow), or more than 8 peaks (a lit surface). Merging trades samples for no wrong
  IDs. The old peak / ring detector and `scripts/bulblab_methods.py` are gone (git history).
- **SfM** (`sfm_triangulate.bulb_keypoints`, `run_sfm`): the bulbs are the only features. A keypoint is a
  tracked bulb centroid labelled by its decoded ID (the whole track) or by its track (undecoded, seen in
  >= 2 keyframes); a match is the same label in two keyframes (>= 8 shared). COLMAP verifies the
  matches and maps incrementally, bundle-adjusting poses, bulbs and focal length jointly. No room
  texture needed. There is no separate BA step after it; each bulb is then re-triangulated against
  the fixed poses from all its decoded frames.
- **Pixel convention**: SfM keypoints and triangulation observations both use COLMAP pixel centres (+0.5).
- **Gate**: reconstructed >= 70% (was 90%), the user's call: gap fill interpolates the rest.

## Known limits (shortcuts)

- The HSV thresholds come from labelled pixels of this one video. Another exposure (clipped white
  cores, other white balance) will likely need new thresholds; the synthetic test video renders
  clipped cores and still decodes, but with fewer bulbs.
- Of 450 bulbs: 366 placed, 12 ambiguous, 72 missing (gap filled from strand neighbours); 19 of the
  missing were decoded but too few or too inconsistent views to triangulate.
  Likely causes: neighbours of one colour fusing (merged), bulbs hidden at the back/top.
- Undecoded non-bulb lights become anonymous SfM points; fine while they are static.

## Possible next steps

1. Flash `patterns_3d` with the new header (`xmas-calibrate ... --header` / `just calibrate`) and check
   space patterns on the tree.
2. More bulbs: a second lap at another height; or split fused same-colour blobs at their peaks
   instead of discarding them.
3. Refine: a final BA over all decoded frames (not only keyframes), if positions look noisy.
4. Generalise the detector thresholds (per-video histogram of labelled pixels) before the next
   recording with different settings.

## Exploration material (not in git)

- Spike scripts: `/home/garamizo/xmas-lights/.superpowers/spikes/bulb-lab/` (gitignored):
  `colour_mask.py` (HSV masks, histograms), `colour_hist.py` (labelled pixels), `hsv_scan.py`,
  `bulb_sfm.py`, `bulb_merge.py`, `bulblab_calib.py` (spike-lab methods; imports the deleted lab
  script, so it no longer runs as is).
- Scans and figures were in the session scratchpad (`/tmp/...`), which does not survive a reboot.
