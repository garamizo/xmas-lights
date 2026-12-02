"""xmas-lights bulb detection methods for spike-lab (exploring-processing-pipelines skill).

Knobs: brightness 0-1 (= uint8 / 255); distances as a fraction of the largest side (1920 on the 1080x1920 walk
videos: 0.0005 = 1 px). Run: PY ~/.claude/skills/exploring-processing-pipelines/lab/server.py THIS_FILE VIDEO
--host "$(tailscale ip -4),127.0.0.1" --port P
"""
import numpy as np, cv2
from scipy.spatial import cKDTree
import threading
from spikelab import stage, method, Range, Bool, Choice, points, crosses, circles, polygons, labels, boxes
from xmas_lights import track_decode as T

stage("pre", "1 Preprocess")
stage("detect", "2 Detect bulbs")

PX = 1 / 1920  # one pixel of a 1920-px side, as a fraction
KEPT, DROPPED, CUR, GLOW = "#33dd55", "#ff3344", "#ff44ff", "#ffc84a"
BLUR = Range("blur", "Blur σ", 0.15 * PX, 4 * PX, 0.05 * PX, PX, "fraction of the largest side; 0.0005 = 1 px")
COLOUR = [Bool("colour", "Colour test", True, "glow ring must be green: mean G − R over the ring"),
          Range("green_over_red", "Colour test: min G − R", 0, 0.32, 1 / 255, T.COLOUR_MIN / 255,
                "brightness 0-1; 0.078 = 20 grey levels"),
          Bool("bright", "Brightness floor", True, "drop peaks dimmer than a fraction of the frame's brightest bulbs"),
          Range("bright_frac", "Brightness floor: fraction", 0, 1, 0.05, T.FLOOR_FRAC, "of the 99th percentile")]


def _a(bgr):
    return min(bgr.shape[:2]) / 1080


def _gray(bgr, blur):
    """Grey, blurred by blur (fraction of the largest side)."""
    return cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (0, 0), max(0.3, blur * max(bgr.shape[:2])))


def _green(bgr):
    return cv2.GaussianBlur(np.ascontiguousarray(bgr[..., 1]), (0, 0), max(0.5, _a(bgr)))


def _ring_green(bgr, xy, a):
    """The green/OFF detector's ring score (G - R, second-least quadrant); the lab predates red bulbs."""
    return T._second_least(T._ring_quads(bgr[..., 1].astype(np.float32) - bgr[..., 2], xy, a))


def _filters(bgr, xy, p):
    """The detector's colour test and per-frame brightness floor, switchable."""
    a, g = _a(bgr), _green(bgr)
    ok = np.ones(len(xy), bool)
    if not len(xy):
        return ok
    ij = np.rint(xy).astype(int)
    wide = np.zeros(len(xy), bool)
    if p["colour"]:
        green = _ring_green(bgr, xy, a); ok = green >= p["green_over_red"] * 255
        val = g[ij[:, 1], ij[:, 0]]
        for k in (2, 4):
            redo = ~ok & ~wide & (val >= T.SATURATED)
            if redo.any():
                green[redo] = _ring_green(bgr, xy[redo], k * a); wide |= redo & (green >= p["green_over_red"] * 255); ok |= wide
    if p["bright"] and ok.any():
        b = _gray(bgr, PX)[ij[:, 1], ij[:, 0]].astype(float)
        ref = ok & ~wide if (ok & ~wide).any() else ok
        ok &= b >= p["bright_frac"] * np.percentile(b[ref], T.FLOOR_PCTL)
    return ok


def prominence(B, floor):
    """Topographic prominence of every regional maximum of B above floor: {pixel: (prominence, saddle)}.
    Union-find over pixels in descending brightness; where two regions meet, the lower peak dies."""
    h, w = B.shape; Bf = B.ravel()
    idx = np.flatnonzero(Bf >= floor); order = idx[np.argsort(-Bf[idx], kind="stable")]
    parent, peak, out = {}, {}, {}

    def find(q):
        r = q
        while parent[r] != r: r = parent[r]
        while parent[q] != r: parent[q], q = r, parent[q]
        return r
    for q in order.tolist():
        y, x = divmod(q, w); v = Bf[q]; roots = set()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = y + dy, x + dx
                if (dy or dx) and 0 <= yy < h and 0 <= xx < w and (n := yy * w + xx) in parent: roots.add(find(n))
        if not roots: parent[q] = q; peak[q] = q; continue
        roots = sorted(roots, key=lambda r: Bf[peak[r]], reverse=True)
        parent[q] = roots[0]
        for r in roots[1:]:
            out[peak[r]] = (Bf[peak[r]] - v, v); parent[r] = roots[0]
    for q in parent:
        if parent[q] == q: out[peak[q]] = (Bf[peak[q]] - floor, floor)
    return out


def _island(B, x, y, col, rad):
    """Rings of the region a peak owns: pixels connected to it brighter than its saddle, within rad."""
    y0, x0 = max(0, y - rad), max(0, x - rad)
    win = (B[y0:y + rad + 1, x0:x + rad + 1] > col).astype(np.uint8)
    _, lab = cv2.connectedComponents(win)
    cs, _ = cv2.findContours((lab == lab[y - y0, x - x0]).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.approxPolyDP(c, 0.6, True).reshape(-1, 2) + [x0, y0] + 0.5 for c in cs]


@method("pre", "Brightness (blurred grey)", params=[BLUR])
def brightness(frame, p, ctx):
    """The image rule B (prominence) works on."""
    B = _gray(frame, p["blur"])
    return dict(image=B, stats={"mean": B.mean() / 255, "p99": np.percentile(B, 99) / 255})


@method("pre", "Top-hat (max R, G)", params=[Range("opening", "Opening size", 5 * PX, 121 * PX, 2 * PX, T.TOPHAT_PX * PX,
                                                "fraction of the largest side; 0.0214 = 41 px"),
                                          Range("gain", "Display gain", 1, 8, 0.5, 2)])
def tophat(frame, p, ctx):
    """max(R, G) minus its morphological opening: what the detector's peak margin is measured on (a green bulb
    peaks in G, a red one in R)."""
    g = cv2.GaussianBlur(np.maximum(frame[..., 1], frame[..., 2]), (0, 0), max(0.5, _a(frame))); k = 2 * round(p["opening"] * max(frame.shape[:2]) / 2) + 1
    top = g - cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    return dict(image=np.clip(top.astype(float) * p["gain"], 0, 255).astype(np.uint8),
                stats={"pixels above 0.157": int((top >= 40).sum())})


CHANNELS = {"G (green bulbs)": lambda f: f[..., 1], "R (red bulbs)": lambda f: f[..., 2],
            "max(R, G): where bulbs are found": lambda f: np.maximum(f[..., 1], f[..., 2]),
            "brightness (gray): the floor's measure": lambda f: cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)}


@method("pre", "Channels the detector uses", params=[
    Choice("channel", "Channel", list(CHANNELS), "max(R, G): where bulbs are found",
           "blurred as the detector blurs it (1 px at 1080p); bulbs are peaks in max(R, G), the brightness floor reads gray"),
    Range("gain", "Display gain", 1, 8, 0.5, 1)])
def channels(frame, p, ctx):
    """The single-channel images behind the detector: G and R (a bulb's own channel), max(R, G) (candidate
    peaks), and gray (the per-colour brightness floor)."""
    a = _a(frame)
    img = cv2.GaussianBlur(np.ascontiguousarray(CHANNELS[p["channel"]](frame)), (0, 0), max(0.5, a))
    return dict(image=np.clip(img.astype(np.float32) * p["gain"], 0, 255).astype(np.uint8),
                stats={"p50": float(np.percentile(img, 50)) / 255, "p99": float(np.percentile(img, 99)) / 255,
                       "pixels >= 250": int((img >= T.SATURATED).sum())})


@method("pre", "Colour map (G - R) / (G + R)", params=[
    Range("clip", "Clipped at", 0.8, 1, 1 / 255, T.SATURATED / 255, "any channel at or above this is clipped (grey); 0.98 = 250"),
    Range("dark", "Too dark below (G + R)", 0, 0.5, 1 / 255, T.MIN_RING_LIGHT / 255,
          "G + R below this (as a fraction of 255) is black: no colour to read; 0.157 = 40, the sampler's cut"),
    Range("gain", "Colour gain", 0.5, 4, 0.25, 1.5, "brightness = |c| x max(G, R) x gain")])
def colour_map(frame, p, ctx):
    """The colour the sampler reads, per pixel: green where G > R, red where R > G, brightness = |c| x max(G, R)
    x gain, so bulb glow stands out over the needles it lights.
    Clipped pixels (white cores) are grey: their colour is lost there, so the sampler must read the glow
    around them. Black = too dark to read."""
    b, g, r = (frame[..., i].astype(np.float32) for i in range(3))
    s = g + r
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(s > 0, (g - r) / s, 0)
    v = np.clip(np.abs(c) * np.maximum(g, r) * p["gain"], 0, 255)
    out = np.zeros(frame.shape, np.uint8)
    out[..., 1] = np.where(c > 0, v, 0)
    out[..., 2] = np.where(c < 0, v, 0)
    clipped = frame.max(2) >= p["clip"] * 255
    dark = s < p["dark"] * 255
    out[dark] = 0
    out[clipped] = 128
    bright = ~dark
    return dict(image=out, stats={"clipped / readable pixels": f"{clipped.sum()} / {(bright & ~clipped).sum()}",
                                  "green px": int((bright & ~clipped & (c > 0)).sum()),
                                  "red px": int((bright & ~clipped & (c < 0)).sum())})


_CONST_LOCK = threading.Lock()  # the server is threaded; the detector reads module constants


@method("detect", "Current detector", params=[
    Range("spacing", "Min spacing (px at 1080p)", 2, 40, 1, T.NMS_PX,
          "the detector's NMS_PX, in pixels of a 1080-px short side (scaled with the video): a weaker peak this close "
          "to a kept one is dropped unless a dip (Valley) separates them"),
    Range("valley", "Valley", 0, 1, 0.05, T.VALLEY,
          "two peaks are one object when the line between them stays above this x the weaker one; 1 = always split"),
    Range("marker", "Marker size", 4, 40, 1, 14,
                                                     "box half-size in screen pixels: large enough to frame the glow, not cover it")])
def current(frame, p, ctx):
    """track_decode.detect_blobs: peaks on max(R, G), green or red ring test, per-colour brightness floor, 16 px
    suppression with valley test. Split by the colour value c the tracker reads (ring (G - R) / (G + R))."""
    nms = p["spacing"]  # the detector scales NMS_PX by the short side itself
    with _CONST_LOCK:
        saved = T.NMS_PX, T.VALLEY
        T.NMS_PX, T.VALLEY = nms, p["valley"]
        try:
            xy = T.detect_blobs(frame)
        finally:
            T.NMS_PX, T.VALLEY = saved
    B = _gray(frame, PX)
    c = T._colour_sample(frame, xy, _a(frame)) if len(xy) else np.zeros(0)
    blur = cv2.GaussianBlur(frame, (0, 0), max(0.5, _a(frame)))
    core = [blur[int(round(y)), int(round(x))] for x, y in xy]  # B, G, R
    info = np.array([f"brightness {B[int(round(y)), int(round(x))] / 255:.3f}, colour c {v:+.2f}, core B/G/R {k[0]}/{k[1]}/{k[2]}"
                     + (" clipped" if k.max() >= T.SATURATED else "") for (x, y), v, k in zip(xy, c, core)])
    g, r = c > 0, c < 0
    unread = ~(g | r)
    m = int(p["marker"])
    layers = [boxes("green (bit 1)", xy[g], "#33ff66", info=list(info[g]), size=m),
              boxes("red (bit 0)", xy[r], "#ff4444", info=list(info[r]), size=m)]
    if unread.any():
        layers.append(boxes("colour unreadable", xy[unread], "#ffffff", info=list(info[unread]), size=m))
    return dict(layers=layers, stats={"detections": len(xy), "green": int(g.sum()), "red": int(r.sum()),
                                      "unreadable": int(unread.sum()),
                                      "median |c|": float(np.median(np.abs(c[~unread]))) if (~unread).any() else 0.0})


@method("detect", "Min separation", params=[
    Range("sep", "Min separation", 0, 0.03, 0.0005, T.NMS_PX * PX, "fraction of the largest side; 0.0083 = 16 px"),
    Range("peak_margin", "Peak margin over background", 0, 0.47, 1 / 255, T.PEAK_MARGIN / 255,
          "brightness 0-1 above the top-hat background; 0.157 = 40 grey levels"),
    *COLOUR])
def min_separation(frame, p, ctx):
    """Green-channel maxima, filters, then keep the brightest and drop every peak within the separation."""
    a, S = _a(frame), max(frame.shape[:2])
    g = _green(frame); top = g - T._background(g); r = max(1, round(T.PEAK_R_PX * a))
    cand = (g == cv2.dilate(g, np.ones((2 * r + 1, 2 * r + 1), np.uint8))) & (top >= p["peak_margin"] * 255) & (g >= T.PEAK_FLOOR)
    xy = cv2.connectedComponentsWithStats(cand.astype(np.uint8))[3][1:]
    xy = xy[_filters(frame, xy, p)]
    B = _gray(frame, PX).astype(float) / 255
    b = B[np.rint(xy[:, 1]).astype(int), np.rint(xy[:, 0]).astype(int)] if len(xy) else np.zeros(0)
    kept, gone = np.zeros(len(xy), bool), np.zeros(len(xy), bool)
    if len(xy):
        tree = cKDTree(xy / S)
        for k in np.argsort(-b, kind="stable"):
            if not gone[k]:
                kept[k] = True; gone[tree.query_ball_point(xy[k] / S, p["sep"])] = True
    ij = np.rint(xy).astype(int)
    info = [f"brightness {v:.3f}, green {gv / 255:.3f}" for v, gv in zip(b, g[ij[:, 1], ij[:, 0]])]
    return dict(image=g, layers=[
        circles("separation radius", np.c_[xy[kept], np.full(kept.sum(), p["sep"] * S)], "#ffd40099", on=False),
        crosses("dropped", xy[~kept], DROPPED, info=[s for s, k in zip(info, kept) if not k]),
        points("kept", xy[kept], KEPT, info=[s for s, k in zip(info, kept) if k])],
        stats={"kept": int(kept.sum()), "candidates": len(xy)})


@method("detect", "Min prominence", params=[
    Range("prom", "Min prominence", 0, 0.5, 0.005, 0.10, "brightness 0-1 a peak stands above the highest saddle to a brighter peak; 0.1 = 26 grey levels"),
    Range("floor", "Prominence floor", 0, 0.6, 0.01, 0.10, "brightness 0-1; darker pixels are ignored; lower is slower"),
    Range("noise", "Noise cut", 0, 0.1, 0.005, 0.02, "brightness 0-1; peaks below this prominence are not shown"),
    BLUR,
    Range("contour_r", "Contour window", 0.005, 0.06, 0.005, 0.02, "contours clipped to this radius; fraction of the largest side, 0.02 = 38 px"),
    *COLOUR])
def min_prominence(frame, p, ctx):
    """Regional maxima of blurred brightness, their topographic prominence, filters, then the minimum prominence."""
    h, w = frame.shape[:2]; S = max(h, w)
    Bu = _gray(frame, p["blur"]); B = Bu.astype(float) / 255
    pr = prominence(B, p["floor"])
    pk = np.array(list(pr), dtype=np.int64)
    xy = np.stack([pk % w, pk // w], 1).astype(float) if len(pk) else np.zeros((0, 2))
    pv = np.array([pr[q] for q in pr]).reshape(-1, 2)
    m = pv[:, 0] >= p["noise"]; xy, pv = xy[m], pv[m]
    m = _filters(frame, xy, p); xy, pv = xy[m], pv[m]
    kept = pv[:, 0] >= p["prom"]
    rad = max(4, int(p["contour_r"] * S))
    rings = [_island(B, int(x), int(y), c, rad) for (x, y), (_, c) in zip(xy, pv)]
    info = [f"prominence {q:.3f}, peak {q + c:.3f}, saddle {c:.3f}" for q, c in pv]
    pick = lambda arr, sel: [v for v, k in zip(arr, sel) if k]
    return dict(image=Bu, layers=[
        polygons("contours, kept", pick(rings, kept), KEPT, info=pick(info, kept)),
        polygons("contours, below", pick(rings, ~kept), DROPPED, info=pick(info, ~kept), dashed=True),
        crosses("below", xy[~kept], DROPPED, info=pick(info, ~kept)),
        points("kept", xy[kept], KEPT, info=pick(info, kept)),
        labels("prominence", xy, [f"{q:.2f}" for q in pv[:, 0]], GLOW)],
        stats={"kept": int(kept.sum()), "peaks shown": len(xy)})
