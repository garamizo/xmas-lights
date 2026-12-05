"""spike-lab methods: compare causal beat trackers and light-show styles on the calibrated tree.

Run (PY = the worktree's .env/bin/python, L = the spike-lab dir):
  PY $L/check.py lab_methods.py --index 300
  exec PY $L/server.py lab_methods.py --host "$(tailscale ip -4),127.0.0.1" --port P

The scrubber walks all songs back to back at 30 frames/s. The image is the tree at that instant; the panel at
the bottom is +-3 s of the song: spectral flux, tempo (method solid, reference dashed), and rows of markers for the
reference's and the method's beats and downbeats. The lab plays no audio: the mp4s in out/ have the music.
"""
import inspect, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import beatlab as B
from sources import jpeg
from spikelab import stage, method, Range, Choice, lines, points, boxes, crosses, polygons

VFPS, W, TREE_H, TL_H = 30.0, 480, 640, 170
H = TREE_H + TL_H
TW = 3.0  # timeline half-width (s)
P = B.bulbs()
DUR = {s: len(B.load(s)) / B.SR for s in B.SONGS}
START = np.cumsum([0] + [int(DUR[s] * VFPS) for s in B.SONGS])


def where(i):
    k = int(np.searchsorted(START, i, "right") - 1)
    return B.SONGS[k], (i - START[k]) / VFPS


def frame(rgb, t, style=""):
    img = np.zeros((H, W, 3), np.uint8)
    img[:TREE_H] = B.draw_tree(P, rgb, W, TREE_H, angle=B.view_angle(style, t))
    return img


class TimelineSource:
    kind = "video"
    n, fps, width, height = int(START[-1]), VFPS, W, H

    def info(self):
        return dict(kind=self.kind, name=" + ".join(B.SONGS), n=self.n, fps=self.fps, width=W, height=H)

    def item(self, i):
        return SimpleItem(i)

    def render(self, i):
        song, t = where(i)
        return jpeg(frame(np.zeros((len(P), 3)), t)), "image/jpeg"

    def ctx(self, i):
        return dict(fps=VFPS)


class SimpleItem:
    def __init__(self, i):
        self.i = i
        self.song, self.t = where(i)


SOURCE = TimelineSource()

# ----------------------------------------------------------------------------------------------------- timeline
TOP = TREE_H + 4
ROWS = ["reference beats", "reference downbeats", "method beats", "method downbeats", "reference off-beats",
        "method off-beats (size = groove)"]
PLOT0, PLOT1 = TOP + 12 * len(ROWS) + 6, H - 6


def _x(t, now):
    return (np.asarray(t, float) - now + TW) / (2 * TW) * W


def _yp(v, lo, hi):
    return PLOT1 - (np.clip((np.asarray(v, float) - lo) / (hi - lo), 0, 1)) * (PLOT1 - PLOT0)


def timeline(song, now, ev, ref, color):
    TL = "timeline"
    lay = [polygons(TL, [[[(0, TOP - 4), (W, TOP - 4), (W, H), (0, H)]]], "#00000000", fill="#000000c8", fixed="bottom")]
    fr = B.front(song)
    m = (fr.t > now - TW) & (fr.t < now + TW)
    o = fr.flux / (np.percentile(fr.flux, 99) + 1e-9)
    lay.append(lines("spectral flux", _x(fr.t[m], now), _yp(o[m], 0, 1.2), "#ff9f43", width=1.2, parent=TL,
                     info=[[f"t {a:.2f} s, flux {b:.2f}" for a, b in zip(fr.t[m], o[m])]]))
    for e, lab, dashed in ((ev, "method tempo", False), (ref, "reference tempo", True)):
        if len(e.bpm_t):
            k = (e.bpm_t > now - TW) & (e.bpm_t < now + TW)
            if k.sum() > 1:
                lay.append(lines(lab + " (40-200 bpm)", _x(e.bpm_t[k], now), _yp(e.bpm[k], 40, 200), "#48dbfb",
                                 dashed=dashed, parent=TL, info=[[f"t {a:.2f} s, {b:.0f} bpm" for a, b in zip(e.bpm_t[k], e.bpm[k])]]))
    for r, (lab, tt, mark, col) in enumerate((
            (ROWS[0], ref.t[~ref.down], boxes, "#9e9e9e"), (ROWS[1], ref.t[ref.down], boxes, "#ff6b6b"),
            (ROWS[2], ev.t[~ev.down & (ev.t <= now)], crosses, color), (ROWS[3], ev.t[ev.down & (ev.t <= now)], points, "#ff6b6b"),
            (ROWS[4], ref.off_t, boxes, "#9e9e9e"))):
        tt = tt[(tt > now - TW) & (tt < now + TW)]
        lay.append(mark(lab, np.c_[_x(tt, now), np.full(len(tt), TOP + 6 + 12 * r)], col, size=4 if r < 4 else 3, parent=TL,
                        info=[f"t {a:.2f} s" for a in tt]))
    k = (ev.off_t > now - TW) & (ev.off_t <= now)
    lay.append(points(ROWS[5], np.c_[_x(ev.off_t[k], now), np.full(k.sum(), TOP + 6 + 12 * 5)], "#ff9ff3", size=2, parent=TL,
                      info=[f"t {a:.2f} s, groove {g:.2f}" for a, g in zip(ev.off_t[k], ev.off_s[k])]))
    lay.append(lines("now", [np.full(2, W / 2)], [np.r_[TOP - 4, H]], "#9e9e9e", parent=TL, info=[f"t {now:.2f} s"]))
    return lay


def _f(v, fmt="{:.2f}"):
    return "-" if v is None or not np.isfinite(v) else fmt.format(v)


def result(it, tracker, kw, style, color="#ffffff"):
    ev, ref = B.run(tracker, it.song, **kw), B.run("reference", it.song)
    sc = B.score(ref, ev, dur=B.dur(it.song))
    stats = {"song / time": f"{it.song}  {it.t:.2f} s",
             "this song": f"beat F {_f(sc['beat_f'])}  downbeat F {_f(sc['down_f'])}  offset {_f(sc['offset_ms'], '{:+.0f}')} ms  "
                          f"fires {_f(sc['per_min'], '{:.0f}')}/min" + ("  (speech only: should be ~0)" if it.song == "talk" else ""),
             "off-beats": f"F {_f(sc['off_f'])}  groove now {_f(ev.off_s[ev.off_t <= it.t][-1] if (ev.off_t <= it.t).any() else np.nan)}"
                          + ("  (no tempo: no off-beats)" if tracker in B.NO_TEMPO else ""),
             "tempo now": f"{60 / B.period_at(ev, it.t):.0f} bpm (reference {60 / B.period_at(ref, it.t):.0f})",
             "beats / downbeats": f"{len(ev.t)} / {int(ev.down.sum())} (reference {len(ref.t)} / {int(ref.down.sum())})"}
    if not kw:  # all songs, default parameters (cached)
        s = [B.score(B.run("reference", x), B.run(tracker, x)) for x in B.SONGS]
        stats["all songs (defaults)"] = (f"beat F {_f(np.nanmean([q['beat_f'] for q in s]))}  downbeat F "
                                         f"{_f(np.nanmean([q['down_f'] for q in s]) if any(np.isfinite(q['down_f']) for q in s) else np.nan)}")
    img = frame(B.colors(P, ev, it.t, style), it.t, style)
    return dict(image=img, layers=timeline(it.song, it.t, ev, ref, color), stats=stats)


def changed(fn, p, keys):
    """Only the parameters that differ from the tracker's defaults (so default runs hit the disk cache)."""
    d = {k: v.default for k, v in inspect.signature(fn).parameters.items() if k in keys}
    return {k: (type(d[k])(p[k]) if not isinstance(d[k], str) else p[k]) for k in keys if
            (str(p[k]) != str(d[k]) if isinstance(d[k], str) else abs(float(p[k]) - float(d[k])) > 1e-9)}


STYLE = Choice("style", "Light show", ["wave", "ticktock", "fireworks", "pulse", "sweep"], "wave",
               "wave: downbeat = colour band rising from the base, every beat = a small burst at a random spot; ticktock: downbeat = whole tree + flash, on-beat = alternating halves, off-beat = sparkle up top; fireworks: a burst per beat, a big one + flash per downbeat; pulse: whole tree flashes, colour per bar; "
               "sweep: a band rises once per beat (shows tempo lock)")
METER = Choice("meter", "Meter (downbeat vote)", ["auto", "4", "3"], "auto", "beats per bar the downbeat vote assumes")
GATE = Range("floor_db", "Silence gate (dBFS)", -80, -20, 1, -50, "no beats while the last 0.25 s is quieter")

stage("beats", "1 Beat trackers", "Each method is one tracker; all but the reference are causal (hear only up to now).")


@method("beats", "Bass energy vs average (ESP32)", params=[
    Range("ratio", "Energy ratio", 1.05, 3, 0.05, 1.4, "fire when 40-200 Hz energy > ratio x its recent mean"),
    Range("avg_s", "Average over (s)", 0.2, 3, 0.1, 1.0), Range("refractory", "Refractory (s)", 0.05, 0.6, 0.01, 0.3),
    GATE, STYLE])
def energy_avg(it, p, ctx):
    return result(it, "energy_avg", changed(B.energy_avg, p, ["ratio", "avg_s", "refractory", "floor_db"]), p["style"], "#feca57")


@method("beats", "Spectral-flux onsets (ESP32)", params=[
    Range("delta", "Threshold above median", 0, 0.5, 0.01, 0.08, "flux scaled 0..1 by a running max"),
    Range("med_s", "Median window (s)", 0.1, 2, 0.05, 0.5), Range("refractory", "Refractory (s)", 0.03, 0.5, 0.01, 0.12),
    GATE, STYLE])
def flux_peaks(it, p, ctx):
    return result(it, "flux_peaks", changed(B.flux_peaks, p, ["delta", "med_s", "refractory", "floor_db"]), p["style"], "#feca57")


@method("beats", "Flux + tempo + predict, BTrack-like (ESP32)", params=[
    Range("alpha", "Score memory", 0.5, 0.99, 0.01, 0.9, "cumulative beat score weight of the past"),
    Range("prior_bpm", "Tempo prior (bpm)", 70, 160, 1, 120), Range("lead_ms", "Fire early (ms)", 0, 80, 1, 25,
    "the prediction is made half a beat ahead, so the lights can fire before the beat's frame is complete"),
    METER, GATE, STYLE])
def flux_pll(it, p, ctx):
    return result(it, "flux_pll", changed(B.flux_pll, p, ["alpha", "prior_bpm", "lead_ms", "meter", "floor_db"]), p["style"], "#1dd1a1")


@method("beats", "BTrack-like v2: bass + half-beat tempo (ESP32)", params=[
    Choice("odf", "Onset function", ["flux", "superflux"], "flux", "superflux: ignores vibrato (voice, strings)"),
    Range("bass_w", "Bass onset weight", 0, 3, 0.1, 0.5, "kicks anchor the phase on the beat"),
    Range("half_w", "Half-beat tempo support", 0, 4, 0.1, 2.0, "rewards tempos with an eighth-note pulse (no 3:2)"),
    Range("lead_ms", "Fire early (ms)", 0, 80, 1, 25), METER, GATE, STYLE])
def flux_pll2(it, p, ctx):
    return result(it, "flux_pll2", changed(B.flux_pll2, p, ["odf", "bass_w", "half_w", "lead_ms", "meter", "floor_db"]),
                  p["style"], "#1dd1a1")


@method("beats", "madmom lite: 1 net, int8 (ESP32 candidate)", params=[
    Choice("net", "Network (of 8)", [str(k) for k in range(8)], "0"),
    Choice("bits", "Weight bits", ["8", "16", "32"], "8", "32 = float, as trained"), METER, STYLE])
def madmom_lite(it, p, ctx):
    return result(it, "madmom_lite", changed(B.madmom_lite, p, ["net", "bits", "meter"]), p["style"], "#a29bfe")


@method("beats", "aubio tempo (ESP32-portable C)", params=[
    Choice("win", "Window (samples)", ["512", "1024", "2048"], "1024"), METER, GATE, STYLE])
def aubio_tempo(it, p, ctx):
    return result(it, "aubio_tempo", changed(B.aubio_tempo, p, ["meter", "floor_db"]) |
                  ({"win": int(p["win"])} if p["win"] != "1024" else {}), p["style"], "#54a0ff")


@method("beats", "madmom online RNN (PC)", params=[METER, STYLE])
def madmom_online(it, p, ctx):
    return result(it, "madmom_online", changed(B.madmom_online, p, ["meter"]), p["style"], "#5f27cd")


@method("beats", "Offline reference (sees the future)", params=[STYLE])
def reference(it, p, ctx):
    return result(it, "reference", {}, p["style"], "#c8d6e5")


stage("show", "2 Light show", "Same beats, different looks. Pick the tracker in each panel.")
TRACK = Choice("tracker", "Beats from", list(B.TRACKERS), "madmom_online")


@method("show", "Wave + bursts (down / every beat)", params=[TRACK])
def wave(it, p, ctx):
    return result(it, p["tracker"], {}, "wave")


@method("show", "Tick-tock (down / on / off)", params=[TRACK])
def ticktock(it, p, ctx):
    return result(it, p["tracker"], {}, "ticktock")


@method("show", "Fireworks", params=[TRACK])
def fireworks(it, p, ctx):
    return result(it, p["tracker"], {}, "fireworks")


@method("show", "Pulse", params=[TRACK])
def pulse(it, p, ctx):
    return result(it, p["tracker"], {}, "pulse")


@method("show", "Sweep", params=[TRACK])
def sweep(it, p, ctx):
    return result(it, p["tracker"], {}, "sweep")
