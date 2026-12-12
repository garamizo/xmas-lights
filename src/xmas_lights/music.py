"""madmom lite for the `music_layered` firmware: exporter, golden fixture and synthetic test clip.

`export_tables()` reads madmom's online beat tracker (one network, `BEATS_LSTM[MODEL_NET]`, weights rounded to
int8 with one symmetric scale per matrix, as the spike's `madmom_lite`) and returns every table the
firmware needs: the logarithmic filterbank, the chroma map, the LSTM tensors and the online DBN's
transition and observation tables. `write_header` turns them into `Arduino/music_layered/model_data.h`
(deterministic text, so a regeneration is byte-identical) and `parse_header` reads that header back.
`golden(path)` writes the test fixture: madmom's features, the int8 network's activations and the DBN's
beat frames for `synth_clip(seed)`.

madmom is imported lazily: only `export_tables`, `export_header` and `golden` need it (a git install
pinned to `MADMOM_COMMIT`; see docs/firmware.md). The model is CC BY-NC-SA 4.0 (non-commercial use).
"""
import argparse
import collections
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

SR = 22000  # sample rate [Hz] (the network was trained at 44.1 kHz; see WINDOW_GAIN, NBANDS_LIVE)
HOP = 220  # hop size [samples] (100 frames/s, as trained)
FRAME = 1024  # frame and FFT size [samples] (46.5 ms; trained on 2048 at 44.1 kHz = 46.4 ms)
NBINS = 512  # FFT magnitude bins 0..511 (no Nyquist)
NBANDS = 81  # the network's spectrum inputs (madmom's 44.1 kHz logarithmic filterbank)
NBANDS_LIVE = 74  # the bands the 22 kHz filterbank fills (inputs 0..73); inputs 74..80 (>= 11.2 kHz) stay 0
WINDOW_GAIN = 2048 / FRAME  # spectra of half-length frames are half as large: restores the trained level
NFEAT = 2 * NBANDS  # [log spectrum, positive difference]
NUNITS = 25  # LSTM units per layer
FPS = 100

MADMOM_COMMIT = "27f032e8947204902c675e5e341a3faf5dc86dae"
# Which of madmom's 8 online beat networks (BEATS_LSTM index) the firmware runs. 7 since 2026-12-06 (was 0):
# against madmom's offline tracker on the spike tracks and a busy mic recording, mean beat F 0.88 vs 0.82, worst
# track 0.70 vs 0.59 (network 0 slid onto a 3:2 grid on the busy one); int8 and 22 kHz cost nothing either way.
MODEL_NET = 7
EXPORTER_VERSION = 3  # 2: compact DBN tables (tempo blocks); 3: 22 kHz, 74 live bands, window gain in fb_w
SEED = 2026

GATES = ("input_gate", "forget_gate", "cell", "output_gate")  # order of the stacked LSTM tensors
PEEPHOLE_GATES = ("input_gate", "forget_gate", "output_gate")  # the cell has no peepholes

ROOT = Path(__file__).resolve().parents[2]
COORDINATES_H = ROOT / "Arduino" / "music_layered" / "coordinates.h"


# --- synthetic clip ------------------------------------------------------------------------------

def _midi_hz(m):
    return 440.0 * 2.0 ** ((m - 69) / 12)


def synth_clip(seed: int = SEED) -> np.ndarray:
    """12 s of float32 audio at SR (22 kHz): 10 s of 128 bpm 4/4 (kick on 1 and 3, snare on 2 and 4, hats
    on eighths, a bass line on eighths and one chord per bar: C, Am, F, G), mixed to about -20 dBFS RMS,
    then 2 s of uniform noise at -70 dBFS RMS. Deterministic: noise from numpy's PCG64 (uniform draws
    only), the rest closed-form, computed in float64."""
    rng = np.random.Generator(np.random.PCG64(seed))
    n, n_music = 12 * SR, 10 * SR
    beat = 60.0 / 128
    t0 = 0.05  # first downbeat [s]
    y = np.zeros(n)

    def add(start_s, sig):
        i = int(round(start_s * SR))
        seg = sig[: max(0, n_music - i)]
        y[i:i + len(seg)] += seg

    def tt(dur):
        return np.arange(int(round(dur * SR))) / SR

    def noise(m):
        return rng.random(m) * 2 - 1

    tk = tt(0.3)
    kick = np.sin(2 * np.pi * np.cumsum(50 + 100 * np.exp(-tk / 0.03)) / SR) * np.exp(-tk / 0.12)
    ts = tt(0.25)
    th = tt(0.08)
    chords = [(60, 64, 67), (57, 60, 64), (53, 57, 60), (55, 59, 62)]  # C, Am, F, G
    roots = [36, 33, 41, 43]

    nbeats = int(np.floor((10.0 - t0) / beat)) + 1
    for k in range(nbeats):
        tb = t0 + k * beat
        bar, pos = divmod(k, 4)
        if pos in (0, 2):
            add(tb, 0.9 * kick)
        else:
            add(tb, 0.5 * (0.6 * noise(len(ts)) * np.exp(-ts / 0.08)
                           + 0.4 * np.sin(2 * np.pi * 180 * ts) * np.exp(-ts / 0.05)))
        for half in (0, 1):
            te = tb + half * beat / 2
            hat = np.diff(noise(len(th) + 1)) * np.exp(-th / 0.02)
            add(te, (0.12 if half else 0.08) * hat)
            tn = tt(beat / 2)
            f = _midi_hz(roots[bar % 4])
            env = np.minimum(1, tn / 0.005) * np.exp(-tn / 0.15)
            add(te, 0.35 * env * sum(np.sin(2 * np.pi * h * f * tn) / h for h in (1, 2, 3, 4)))
        if pos == 0:
            tc = tt(4 * beat)
            env = np.minimum(1, tc / 0.02) * np.minimum(1, (4 * beat - tc) / 0.05)
            pad = sum(np.sin(2 * np.pi * _midi_hz(m) * tc) + 0.3 * np.sin(4 * np.pi * _midi_hz(m) * tc)
                      for m in chords[bar % 4])
            add(tb, 0.08 * env * pad)

    fade = int(0.02 * SR)
    y[n_music - fade:n_music] *= np.linspace(1, 0, fade)
    music = y[:n_music]
    y[:n_music] *= min(10 ** (-20 / 20) / np.sqrt(np.mean(music ** 2)), 0.95 / np.abs(music).max())
    y[n_music:] = noise(n - n_music) * 10 ** (-70 / 20) * np.sqrt(3)
    return y.astype(np.float32)


# --- numpy twin of the front end -------------------------------------------------------------------

def frontend(x, tables):
    """numpy twin of the C++ `FrontEnd` on the audio `x` (float, [-1, 1)), madmom online framing:
    frame i holds samples i*220-1023 .. i*220 (zeros before the start), `ceil(len/220)` frames. The window
    gain is in the filterbank weights; bands NBANDS_LIVE.. stay 0.
    Returns (features (T, 162) float32, magnitudes (T, NBINS) float32). `tables` is `parse_header(...)`."""
    x = np.asarray(x, np.float64)
    t = -(-len(x) // HOP)
    pad = np.concatenate([np.zeros(FRAME - 1), x])
    idx = np.arange(t)[:, None] * HOP + np.arange(FRAME)[None, :]
    mag = np.abs(np.fft.rfft(pad[idx] * np.hanning(FRAME), axis=1)[:, :NBINS])
    fb = np.zeros((NBINS, NBANDS))
    off = 0
    for b in range(NBANDS_LIVE):
        s, n = int(tables["fb_start"][b]), int(tables["fb_len"][b])
        fb[s:s + n, b] = tables["fb_w"][off:off + n]
        off += n
    spec = np.log10(1.0 + mag @ fb)
    diff = np.maximum(np.diff(spec, axis=0, prepend=spec[:1]), 0)
    return np.hstack([spec, diff]).astype(np.float32), mag.astype(np.float32)


BASS_ACC_DECAY = 0.85  # per bar, spread over the meter: 0.85 ** (1 / m) per beat


def downbeat_vote(feats, mag, beat_frames, tables, meter="auto") -> np.ndarray:
    """numpy twin of the C++ `DownbeatVote` (spec "Downbeat"), run offline on whole-clip arrays.
    `feats` (T, 162) and `mag` (T, NBINS) come from `frontend`; `beat_frames` are the DBN's reported beat
    frames. `meter` is "auto" (3 or 4 from the 8th beat) or 3 / 4. Returns one bool per beat."""
    if meter not in ("auto", 3, 4):
        raise ValueError(f"meter must be 'auto', 3 or 4, not {meter!r}")
    feats = np.asarray(feats, np.float64)
    mag = np.asarray(mag, np.float64)
    pc = np.asarray(tables["chroma_pc"])
    nb = int(tables["bass_bands"])
    T = len(feats)
    bass = feats[:, NBANDS:NBANDS + nb].sum(axis=1)
    chroma = np.zeros((T, 12))
    for c in range(12):
        chroma[:, c] = (mag[:, pc == c] ** 2).sum(axis=1)
    tot = chroma.sum(axis=1, keepdims=True)
    chroma = np.where(tot > 0, chroma / np.where(tot > 0, tot, 1), 0.0)
    csum = np.vstack([np.zeros(12), np.cumsum(chroma, axis=0)])
    bsum = np.concatenate([[0.0], np.cumsum(bass)])

    def seg(a, b):  # mean chroma over frames [a, b)
        return (csum[b] - csum[a]) / max(b - a, 1)

    f = [int(v) for v in beat_frames]
    acc = {3: np.zeros(3), 4: np.zeros(4)}
    m = 4 if meter == "auto" else meter
    bass_ref = 1e-6
    out = np.zeros(len(f), bool)
    for j in range(len(f)):
        if j >= 2:
            a, b = seg(f[j - 2], f[j - 1]), seg(f[j - 1], f[j])
            chg = 1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
            lo, hi = max(f[j - 1] - 3, 0), min(f[j - 1] + 3, T)
            bs = bsum[hi] - bsum[lo]
            bass_ref = max(bass_ref * 0.995, bs, 1e-6)
            v = 0.5 * bs / bass_ref + 4.0 * chg
            for mm in (3, 4):
                acc[mm] *= BASS_ACC_DECAY ** (1 / mm)
                acc[mm][(j - 1) % mm] += v
        if meter == "auto" and j >= 8:
            con = {mm: (acc[mm].max() - acc[mm].mean()) / (acc[mm].mean() + 1e-9) for mm in (3, 4)}
            m = 3 if con[3] > 1.25 * con[4] else 4
        out[j] = j >= 4 and j % m == int(np.argmax(acc[m]))
    return out


# --- wave show twin (C++ `WaveShow` / `ShowMix` in wave.h) -----------------------------------------------------

XMAS_HUES = (0.0, 0.33, 0.12, 0.58)  # red, green, gold, ice blue: one per bar
BURST_S = 0.9  # a beat burst's life [s]
WARM = np.array([1.0, 0.62, 0.25]) * 0.6  # calm show in silence: steady warm white


def _hsv(h, s=0.9):
    k = (np.array([5.0, 3.0, 1.0]) + h * 6) % 6
    return 1 - s * np.clip(np.minimum(k, 4 - k), 0, 1)


def burst_centre(t_ms, n):
    """Bulb index of a beat's burst: hash of the beat's capture time in whole ms (Python ints: exact)."""
    return ((int(t_ms) * 2654435761 & 0xFFFFFFFF) * n) >> 32


NEVER = -(2 ** 63)  # INT64_MIN: "no beat yet" / "no gate edge yet" (C++ `kNever`)
ShowStatus = collections.namedtuple(
    "ShowStatus", "level_dbfs gate_open calm stopped gate_opened_us gate_closed_us")


def safe_status(stopped_us) -> ShowStatus:
    """The audio task's status when capture is unavailable: silent, gate closed since `stopped_us`, calm."""
    return ShowStatus(-120.0, False, True, False, NEVER, int(stopped_us))


def calm_colors(z_n, now_us, bar_colour, breath) -> np.ndarray:
    """Twin of the calm show: warm white, with a slow band of the bar's colour (8 s up the tree) that breathes
    with the loudness. `band = max(0, sin(2 pi (0.8 z_n - t / 8)))^3`, `t / 8` from integer microseconds."""
    z_n = np.asarray(z_n, float)
    phase = (int(now_us) % 8_000_000) / 8e6
    band = np.maximum(0.0, np.sin(2 * np.pi * (0.8 * z_n - phase))) ** 3
    return np.minimum(1.0, (1 + 0.25 * breath) * WARM + (0.35 * breath * band)[:, None] * np.asarray(bar_colour))


def wave_colors(P, beat_t, beat_down, beat_period, t, strengths=None, mix=None) -> np.ndarray:
    """numpy twin of `WaveShow::render` and the spike's `beatlab.colors(..., "wave")` at time `t` [s]. `P`
    (n, 3) bulb positions (z up); `beat_t` [s], `beat_down` (bool), `beat_period` [s] and `strengths` (0..1,
    default 1) one entry per event in time order; only events at or before `t` count. The band's period is
    the latest event's `period_s`. Bursts scale with their own beat's strength (radius `0.6 + 0.4 s`,
    brightness `0.12 + 0.88 s`), the band with the last downbeat's (`0.15 + 0.85 s`). `mix` (a `ShowMix`, or
    anything with `m` and `breath`) blends in the calm show: `(1 - m) wave + m calm`. Returns (n, 3), 0..1."""
    P = np.asarray(P, float)
    n = len(P)
    bt, bd, bp = (np.asarray(a) for a in (beat_t, beat_down, beat_period))
    bs = np.ones(len(bt)) if strengths is None else np.asarray(strengths, float)
    z = P[:, 2] / max(P[:, 2].max(), 1)
    past = np.flatnonzero(bt <= t)
    out = np.zeros((n, 3)) + 0.02
    nbar = int(np.count_nonzero(bd[past]))
    col = _hsv(XMAS_HUES[nbar % 4])
    out += 0.05 * col
    if len(past):
        Pd = float(bp[past[-1]])
        dn = past[bd[past]]
        if len(dn):
            a = t - bt[dn[-1]]
            if a < 1.6 * Pd:
                h = 0.7 * min(1.0, a / (1.1 * Pd))
                fade = (0.15 + 0.85 * bs[dn[-1]]) * (1 - a / (1.6 * Pd)) ** 1.5
                band = np.exp(-((z - h) / 0.09) ** 2) + 0.35 * (z < h)
                out += (fade * band)[:, None] * col
        for k in past[-3:]:
            a = t - bt[k]
            if a < BURST_S:
                c = burst_centre(np.floor(bt[k] * 1000 + 0.5), n)
                d = np.linalg.norm(P - P[c], axis=1)
                r = 32 * (1 - np.exp(-a / 0.18)) * (0.6 + 0.4 * bs[k])
                sf = 0.12 + 0.88 * bs[k]
                g = sf * (np.exp(-((d - r) / 6) ** 2) * (1 - a / BURST_S) ** 2 + np.exp(-(d / 8) ** 2) * np.exp(-a / 0.08))
                out += (1.5 * g)[:, None] * (0.6 * col + 0.4)
    out = np.clip(out, 0, 1)
    if mix is None or mix.m <= 0:
        return out
    now_us = int(round(t * 1e6))
    return (1 - mix.m) * out + mix.m * calm_colors(z, now_us, col, mix.breath)


class ShowMix:
    """Twin of C++ `ShowMix`: the wave/calm blend `m` (1 = calm) and the loudness `breath`, stepped once per
    render instant by `update(now_us, status, last_beat_us)` (integer microseconds; `last_beat_us` None before
    the first beat); the first update has dt = 0. Rules in order: stopped `m += dt/0.25`; quiet (gate closed
    for 3 s with no beat since) or calm `m += dt/1.5`; a beat at or after the gate's last reopen
    `m -= dt/0.3`. The edge times come from the status (capture time). Returns `m`."""

    def __init__(self):
        self.m, self.breath = 1.0, 0.0
        self._prev = None

    def update(self, now_us, st, last_beat_us=None):
        now_us = int(now_us)
        dt = 0.0 if self._prev is None else (now_us - self._prev) * 1e-6
        self._prev = now_us
        last = NEVER if last_beat_us is None else int(last_beat_us)
        ref = max(int(st.gate_closed_us), last)
        quiet = (not st.gate_open) and (ref == NEVER or now_us - ref >= 3_000_000)
        if st.stopped:
            self.m += dt / 0.25
        elif quiet or st.calm:
            self.m += dt / 1.5
        elif last != NEVER and last >= int(st.gate_opened_us):
            self.m -= dt / 0.3
        self.m = min(1.0, max(0.0, self.m))
        loud = min(1.0, max(0.0, (st.level_dbfs + 50) / 30)) if st.gate_open else 0.0
        self.breath += (loud - self.breath) * min(1.0, dt / 1.0)
        return self.m


# --- beat confidence and stop gate (twin of BeatTracker's confidence code) --------------------------

class Confidence:
    """Python twin of the spec's "Beat confidence, stop gate and calm show" (portal `Session._hop` and
    `_confidence`; C++ `BeatTracker`). Call `step(act, reported, hop_ms)` once per hop with the network's
    activation, whether the DBN reported a beat and the hop's mean square (high-passed, pre-gain); times
    are in frames. float64 throughout."""
    CONTRAST_MIN, PERIODICITY_MIN = 0.45, 0.35  # contrast 0.30 with network 0; network 7 rates speech up to 0.36
    CALM_AFTER, CALM_LEAVE = 8, 2
    BEATS_STOP_FRAMES = 400
    STOP_DROP_DB, STOP_RELEASE_DB, STOP_HOLD, STOP_END_FRAMES = 18.0, 6.0, 100, 200
    STOP_DECAY = 3.0 * HOP / SR  # dB per hop (3 dB/s)
    PERIODICITY_FRAMES, LOOK_AHEAD, HISTORY = 500, 3, 600

    def __init__(self, silence_dbfs=-60.0, stop_gate=True):
        self.silence_dbfs, self.stop_gate = float(silence_dbfs), bool(stop_gate)
        self.frame = 0
        self.ms = []  # the last 25 hop mean squares (level meter)
        self.fast_n = 0  # hops in the 100 ms window since a short gap
        self.ref, self.below, self.stop_frame = -120.0, 0, 0
        self.stopped = self.ended = False
        self.hist = []  # the last 600 activations; the newest is frame `frame - 1` after a step
        self.pending = None  # (beat frame, previous beat frame)
        self.last_beat = None
        self.contrast = self.periodicity = self.strength = 0.0
        self.sure = self.unsure = 0
        self.calm = True
        self.level = -120.0

    def on_gap(self, short, skip=0):
        """A discontinuity. short: the frame counter advances by `skip`; full: it returns to 0."""
        self.hist, self.pending = [], None
        if short:
            self.frame += int(skip)
            self.fast_n, self.below = 0, 0
        else:
            self.frame = 0
            self.last_beat = None
            self.stopped = self.ended = False
            self.below, self.ref = 0, -120.0
            self.calm, self.sure, self.unsure = True, 0, 0

    def step(self, act, reported, hop_ms):
        f = self.frame
        self.ms = (self.ms + [float(hop_ms)])[-25:]
        self.fast_n = min(self.fast_n + 1, 10)
        mean = sum(self.ms) / len(self.ms)
        self.level = 10 * np.log10(mean) if mean > 1e-12 else -120.0
        self.level = max(self.level, -120.0)
        gate = bool(self.level >= self.silence_dbfs)
        if self.stop_gate:
            n = min(self.fast_n, 10)
            fm = sum(self.ms[-n:]) / n
            fast = 10 * np.log10(max(fm, 1e-12))
            if not self.stopped or (self.stopped and f - self.stop_frame > self.STOP_END_FRAMES):
                self.ref = max(fast, self.ref - self.STOP_DECAY)
            self.below = self.below + 1 if fast < self.ref - self.STOP_DROP_DB else 0
            if not self.stopped and self.below > self.STOP_HOLD and self.ref > -60:
                self.stopped, self.stop_frame = True, f
            elif self.stopped and fast > self.ref - self.STOP_RELEASE_DB:
                self.stopped = False
            self.ended = self.stopped and f - self.stop_frame > self.STOP_END_FRAMES
            if self.ended:
                self.calm, self.sure = True, 0
        self.hist = (self.hist + [float(act)])[-self.HISTORY:]
        self.frame += 1
        emitted = False
        if reported:
            if self.last_beat is not None:
                self.pending = (f, self.last_beat)
            self.last_beat = f
            emitted = gate and not self.stopped
        strength_at_emit = self.strength
        if self.pending and f >= self.pending[0] + self.LOOK_AHEAD:
            if not self.stopped or self.ended:
                self._score(f, *self.pending)
            self.pending = None
        if self.last_beat is not None and f - self.last_beat > self.BEATS_STOP_FRAMES:
            self.calm, self.sure = True, 0
        return dict(calm=self.calm, stopped=self.stopped, ended=self.ended, gate=gate,
                    emit_ok=gate and not self.stopped, emitted=emitted, contrast=self.contrast,
                    periodicity=self.periodicity, strength=self.strength, strength_at_emit=strength_at_emit,
                    level=self.level)

    @staticmethod
    def strength_of(contrast, periodicity) -> float:
        """Beat strength s: 0 for speech (C ~0.19, R ~0.1), ~0.4-0.5 at the thresholds, 1 for clear beats."""
        return float(np.clip(max((contrast - 0.15) / 0.40, (periodicity - 0.10) / 0.50), 0, 1))

    def _score(self, c, f, f0):
        """Score the beat at frame f (previous beat f0) with frame c = f + 3 the newest."""
        a = np.asarray(self.hist, np.float64)
        if len(a) < 20:
            return
        fr = c - len(a) + 1 + np.arange(len(a))
        la = self.LOOK_AHEAD
        pk = a[(fr >= f - la) & (fr <= f + la)].max()
        m = (fr > f0 + la) & (fr < f - la)
        mid = float(np.median(a[m])) if m.any() else pk
        lag = f - f0
        w = a[-self.PERIODICITY_FRAMES:]
        r = 0.0
        if lag > 10 and len(w) > lag + 50:
            w = w - w.mean()
            r = float(w[lag:] @ w[:-lag] / (np.sqrt((w[lag:] ** 2).sum() * (w[:-lag] ** 2).sum()) + 1e-9))
        self.contrast = 0.75 * self.contrast + 0.25 * (pk - mid)
        self.periodicity = 0.75 * self.periodicity + 0.25 * r
        self.strength = self.strength_of(self.contrast, self.periodicity)
        low = self.contrast < self.CONTRAST_MIN and self.periodicity < self.PERIODICITY_MIN
        self.sure = 0 if low else self.sure + 1
        self.unsure = self.unsure + 1 if low else 0
        if self.unsure >= self.CALM_AFTER:
            self.calm = True
        elif self.sure >= self.CALM_LEAVE:
            self.calm = False


def noise_clip(seconds, dbfs, seed=1) -> np.ndarray:
    """White noise N(0, 1) x 10^(dbfs / 20), float32 (the tests' room noise and breaks)."""
    n = int(round(seconds * SR))
    return (np.random.default_rng(seed).normal(0.0, 1.0, n) * 10 ** (dbfs / 20)).astype(np.float32)


def stop_inputs(clip) -> dict:
    """Audio of the stop-gate tests built from the golden clip: `cut` = clip, 4 s of -50 dBFS noise, clip[:3 s];
    `break` = the clip with 1.5 s of -70 dBFS noise written over it at 5 s."""
    brk = clip.copy()
    brk[5 * SR:int(6.5 * SR)] = noise_clip(1.5, -70)
    return {"cut": np.concatenate([clip, noise_clip(4, -50), clip[:3 * SR]]), "break": brk}


def join_us(hi, lo):
    """The driver's (hi, lo) float pair -> int64 microseconds (hi * 2^24 + lo)."""
    return np.asarray(hi, np.float64).astype(np.int64) * 16777216 + np.asarray(lo, np.float64).astype(np.int64)


CONF_COLS = ("t_hi", "t_lo", "act", "reported", "hop_ms", "level_dbfs", "gate_open", "opened_hi", "opened_lo",
             "closed_hi", "closed_lo", "emitted", "downbeat", "period_s", "strength", "calm", "stopped",
             "ended", "contrast", "periodicity")


def run_conf(exe, x, **kw) -> dict:
    """C++ `conf` mode on whole hops of `x`: a dict of columns (CONF_COLS; times as `t_us`, `opened_us`,
    `closed_us` int64)."""
    x = np.asarray(x, np.float32)
    r = run_host(exe, "conf", x[: len(x) // HOP * HOP], cols=len(CONF_COLS), **kw)
    d = {k: r[:, i].copy() for i, k in enumerate(CONF_COLS)}
    d["t_us"] = join_us(d["t_hi"], d["t_lo"])
    d["opened_us"] = join_us(d["opened_hi"], d["opened_lo"])
    d["closed_us"] = join_us(d["closed_hi"], d["closed_lo"])
    return d


def twin_conf(act, reported, hop_ms, **kw) -> dict:
    """Run `Confidence` over per-hop inputs; returns arrays per output key."""
    c = Confidence(**kw)
    rows = [c.step(a, bool(r), m) for a, r, m in zip(act, reported, hop_ms)]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]} if rows else {}


def portal_traces(clip) -> dict:
    """The reference portal's per-hop trace (`spikes/music_beat/live_server.py` `Session`, madmom needed) on
    the stop-gate inputs (`stop_inputs`), one HOP-sample hop per push: `portal_<input>_<column>` with columns
    act, reported (the portal's beat count rose), ms (the newest hop mean square), and the outputs calm,
    stopped, ended, emitted, contrast, periodicity, strength. float64 values, bool flags."""
    import sys
    sys.path.insert(0, str(ROOT / "spikes" / "music_beat"))
    try:
        import live_server
    finally:
        sys.path.pop(0)
    out = {}
    for name, x in stop_inputs(clip).items():
        s = live_server.Session(SR)
        cols = {k: [] for k in ("act", "reported", "ms", "calm", "stopped", "ended", "emitted", "contrast",
                                 "periodicity", "strength")}
        for i in range(len(x) // HOP):
            n0 = s.nbeats
            ev = s.push(x[i * HOP:(i + 1) * HOP])
            s.acts = []
            for k, v in (("act", s.act), ("reported", s.nbeats > n0), ("ms", s.ms[-1]), ("calm", s.calm),
                         ("stopped", s.stopped), ("ended", s.ended), ("emitted", bool(ev)),
                         ("contrast", s.contrast), ("periodicity", s.periodicity), ("strength", s.strength)):
                cols[k].append(v)
        for k, v in cols.items():
            out[f"portal_{name}_{k}"] = np.asarray(v, bool if k in ("reported", "calm", "stopped", "ended", "emitted") else np.float64)
    return out


# --- host build of the C++ core --------------------------------------------------------------------

def build_host(out_dir, extra_flags=()) -> Path:
    """Compile `tests/music_host.cpp` + `Arduino/music_layered/beat_tracker.cpp` into `out_dir/music_host`
    (`extra_flags`: more compiler flags, e.g. sanitizers)."""
    exe = Path(out_dir) / "music_host"
    fw = ROOT / "Arduino" / "music_layered"
    subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", *extra_flags, "-I", str(fw),
                    str(ROOT / "tests" / "music_host.cpp"), str(fw / "beat_tracker.cpp"),
                    "-o", str(exe)], check=True)
    return exe


def run_host(exe, mode, data, cols=None, **kw) -> np.ndarray:
    """Run `music_host <mode> in.f32 out.f32 key=value...`: `data` goes in as raw little-endian float32
    (flattened), the output comes back as float32, shaped (-1, cols) when `cols` is given (the driver
    files carry no header; modes and their row widths are listed in `tests/music_host.cpp`)."""
    with tempfile.TemporaryDirectory() as d:
        fi, fo = Path(d) / "in.f32", Path(d) / "out.f32"
        fi.write_bytes(np.ascontiguousarray(data, "<f4").tobytes())
        subprocess.run([str(exe), mode, str(fi), str(fo)] + [f"{k}={v}" for k, v in kw.items()],
                       check=True)
        out = np.frombuffer(fo.read_bytes(), "<f4").copy()
    return out.reshape(-1, cols) if cols else out


def _split_us(t_us):
    """int64 microseconds -> (hi, lo) float32-exact pair, t = hi * 2^24 + lo (the driver's time encoding)."""
    t_us = int(t_us)
    return t_us >> 24, t_us & 0xFFFFFF


def run_wave(exe, bulbs, beats, instants, statuses=None, mix0=(0.0, 0.0), full=False, mode="wave"):
    """C++ `WaveShow` and `ShowMix` through the driver. `beats`: (t_us, downbeat, period_s[, strength[,
    delivery_us]]) in capture-time order, strength default 1, delivered to the show at `delivery_us`
    (default the capture time); `instants`: render times in microseconds and `statuses` one `ShowStatus` per
    instant (default: gate open, loud, not calm); both update the mix, then render. A beat delivered at or
    before an instant is delivered first. `mix0` = (m, breath) forces the mix's start (default pure wave).
    Returns (len(instants), n, 3) float32 colours, or with `full` also the arrays m and breath. `mode` "bursts":
    only `add_bursts` on zeros (n x 3 per instant, no m/breath); "wavecmp": the frozen pre-refactor show too, per
    instant: music rgb, frozen rgb, music m, frozen m (full: returns the 4-tuple (rgb, frozen_rgb, m, frozen_m))."""
    bulbs = np.asarray(bulbs)
    if statuses is None:
        statuses = [ShowStatus(-20.0, True, False, False, NEVER, NEVER)] * len(instants)
    sp = lambda t: _split_us(t)  # noqa: E731
    order = [(int(b[4] if len(b) > 4 else b[0]), 0, i, b) for i, b in enumerate(beats)]
    order += [(int(t), 1, i, st) for i, (t, st) in enumerate(zip(instants, statuses))]
    recs = [[5, 0, 0, mix0[0], mix0[1], 0, 0, 0, 0, 0, 0, 0]]
    for _, kind, i, v in sorted(order, key=lambda r: r[:3]):
        if kind == 0:
            hi, lo = sp(v[0])
            recs.append([1, hi, lo, float(v[1]), float(v[2]), float(v[3]) if len(v) > 3 else 1.0, 0, 0, 0, 0, 0, 0])
        else:
            hi, lo = sp(instants[i])
            flags = int(v.gate_open) | 2 * int(v.calm) | 4 * int(v.stopped)
            recs.append([2, hi, lo, v.level_dbfs, float(flags), 0, *sp(v.gate_opened_us), *sp(v.gate_closed_us), 0, 0])
    data = np.concatenate([[len(bulbs)], bulbs.astype(np.float32).ravel(), np.ravel(recs)])
    n = len(bulbs)
    if mode == "bursts":
        return run_host(exe, mode, data).reshape(len(instants), n, 3)
    if mode == "wavecmp":
        o = run_host(exe, mode, data).reshape(len(instants), 6 * n + 2)
        return (o[:, :3 * n].reshape(-1, n, 3), o[:, 3 * n:6 * n].reshape(-1, n, 3), o[:, 6 * n], o[:, 6 * n + 1])
    out = run_host(exe, "wave", data).reshape(len(instants), 3 * n + 2)
    rgb = out[:, :3 * n].reshape(-1, n, 3)
    return (rgb, out[:, 3 * n], out[:, 3 * n + 1]) if full else rgb


# --- madmom ---------------------------------------------------------------------------------------

def installed_madmom_commit():
    """The git commit madmom was installed from (its `direct_url.json`), or None."""
    from importlib import metadata
    try:
        info = json.loads(metadata.distribution("madmom").read_text("direct_url.json") or "{}")
    except metadata.PackageNotFoundError:
        return None
    return info.get("vcs_info", {}).get("commit_id")


def _quantize(nn, bits=8):
    """The spike's rule (`beatlab._quantize`): round every weight, recurrent-weight and peephole matrix
    (size > 1) of a madmom network to `bits`-bit symmetric integers, one scale per matrix
    (max|w| / 127); biases unchanged. Sets the rounded float weights in place and returns
    {(id(owner), name): (int8 values, float32 scale)}."""
    q = {}
    for layer in nn.layers:
        for g in [v for v in vars(layer).values() if hasattr(v, "__dict__")] + [layer]:
            for k in ("weights", "recurrent_weights", "peephole_weights"):
                w = getattr(g, k, None)
                if isinstance(w, np.ndarray) and w.size > 1:
                    sc = np.abs(w).max() / (2 ** (bits - 1) - 1)
                    r = np.round(w / sc)
                    setattr(g, k, (r * sc).astype(w.dtype))
                    q[(id(g), k)] = (r.astype(np.int8), np.float32(sc))
    return q


def _madmom_lite(net: int = MODEL_NET):
    """madmom's online beat activation processor with one of its 8 networks (`BEATS_LSTM[net]`; the firmware's
    is MODEL_NET) rounded to int8 (as the spike's `madmom_lite`, origin 'online'), the network and its quantised
    tensors."""
    from madmom.features.beats import RNNBeatProcessor
    from madmom.models import BEATS_LSTM
    proc = RNNBeatProcessor(online=True, nn_files=[BEATS_LSTM[net]], origin="online")
    nets = proc.processors[-1].processors[0].processors
    assert len(nets) == 1
    return proc, nets[0], _quantize(nets[0], 8), BEATS_LSTM[net]


def export_tables() -> dict:
    """Every table `model_data.h` holds, derived from madmom (see `write_header` for the layouts)."""
    from madmom.audio.stft import fft_frequencies
    from madmom.features.beats import DBNBeatTrackingProcessor
    proc, nn, q, model_file = _madmom_lite()
    t = {}
    t["model_sha256"] = hashlib.sha256(Path(model_file).read_bytes()).hexdigest()
    t["madmom_commit"] = installed_madmom_commit() or "unknown"

    # filterbank: the processor's own settings (its framing stays madmom's 44.1 kHz one), built for the 22 kHz
    # bins, times the window gain
    chain = proc.processors[0].processors[1].processors[0].processors
    framing, stft, filt, logp, diff = chain
    assert (framing.frame_size, framing.hop_size, framing.origin) == (2048, 441, "online")
    assert stft.include_nyquist is False and stft.fft_size is None
    assert (logp.mul, logp.add) == (1, 1) and diff.positive_diffs

    def bank(n_bins, sr):
        return filt.filterbank(fft_frequencies(n_bins, sr), num_bands=filt.num_bands, fmin=filt.fmin,
                               fmax=filt.fmax, fref=filt.fref, norm_filters=filt.norm_filters,
                               unique_filters=filt.unique_filters)
    fb = bank(NBINS, SR)
    c44 = np.asarray(bank(1024, 44100).center_frequencies)
    assert fb.shape == (NBINS, NBANDS_LIVE) and len(c44) == NBANDS
    assert np.abs(1200 * np.log2(np.asarray(fb.center_frequencies) / c44[:NBANDS_LIVE])).max() < 60
    fb = np.asarray(fb, np.float32) * np.float32(WINDOW_GAIN)
    start, length, w = [], [], []
    for b in range(NBANDS_LIVE):
        nz = np.nonzero(fb[:, b])[0]
        start.append(nz[0])
        length.append(nz[-1] - nz[0] + 1)
        w.append(fb[nz[0]:nz[-1] + 1, b])
    t["fb_start"] = np.array(start, np.uint16)
    t["fb_len"] = np.array(length, np.uint16)
    t["fb_w"] = np.concatenate(w).astype(np.float32)
    from madmom.audio.filters import Filterbank
    centre = np.asarray(Filterbank(fb, fft_frequencies(NBINS, SR)).center_frequencies, np.float32)
    t["band_centre_hz"] = centre
    t["bass_bands"] = np.array(int(np.argmax(centre > 200)), np.int32)  # leading bands with centre <= 200 Hz

    # chroma: pitch class of every bin in 60 Hz..5 kHz (A4 = 440 Hz, C = 0), -1 elsewhere
    f = np.arange(NBINS) * SR / FRAME
    pc = np.full(NBINS, -1, np.int8)
    inside = (f >= 60) & (f <= 5000)
    pc[inside] = (np.round(12 * np.log2(f[inside] / 440)).astype(int) + 9) % 12
    t["chroma_pc"] = pc

    # network: 3 LSTM layers + feed-forward output
    lstms, ff = nn.layers[:-1], nn.layers[-1]
    assert len(lstms) == 3 and type(ff).__name__ == "FeedForwardLayer"
    for i, layer in enumerate(lstms):
        gates = [getattr(layer, g) for g in GATES]
        peep = [getattr(layer, g) for g in PEEPHOLE_GATES]
        assert layer.cell.peephole_weights is None
        t[f"lstm{i}_w"] = np.stack([q[(id(g), "weights")][0] for g in gates])
        t[f"lstm{i}_w_scale"] = np.array([q[(id(g), "weights")][1] for g in gates], np.float32)
        t[f"lstm{i}_r"] = np.stack([q[(id(g), "recurrent_weights")][0] for g in gates])
        t[f"lstm{i}_r_scale"] = np.array([q[(id(g), "recurrent_weights")][1] for g in gates], np.float32)
        t[f"lstm{i}_p"] = np.stack([q[(id(g), "peephole_weights")][0] for g in peep])
        t[f"lstm{i}_p_scale"] = np.array([q[(id(g), "peephole_weights")][1] for g in peep], np.float32)
        t[f"lstm{i}_b"] = np.stack([g.bias for g in gates]).astype(np.float32)
        t[f"lstm{i}_h0"] = np.asarray(layer.init, np.float32)
        t[f"lstm{i}_c0"] = np.asarray(layer.cell_init, np.float32)
    ffq, ffs = q[(id(ff), "weights")]
    assert ffq.shape == (NUNITS, 1) and ff.bias.shape == (1,)
    t["ff_w"] = ffq[:, 0].copy()
    t["ff_scale"] = np.array(ffs, np.float32)
    t["ff_b"] = np.array(ff.bias[0], np.float32)

    # online DBN (defaults): transition CSR by destination state, observation pointers (1 = beat)
    dbn = DBNBeatTrackingProcessor(fps=FPS, online=True)
    tm, om = dbn.tm, dbn.om
    assert tm.states.max() < 2 ** 16 and tm.pointers.max() < 2 ** 16 and set(np.unique(om.pointers)) == {0, 1}
    assert np.allclose(dbn.hmm.initial_distribution, 1 / tm.num_states)  # uniform start
    t["dbn_states"] = tm.states.astype(np.uint16)
    t["dbn_pointers"] = tm.pointers.astype(np.uint16)
    t["dbn_probs"] = tm.probabilities.astype(np.float32)
    t["dbn_beat"] = om.pointers.astype(np.uint8)
    t["dbn_obs_lambda"] = np.array(om.observation_lambda, np.float32)
    t["dbn_max_bpm"] = np.array(dbn.max_bpm, np.float32)
    return t


# --- header ----------------------------------------------------------------------------------------

_CTYPE = {np.dtype(np.int8): "int8_t", np.dtype(np.uint8): "uint8_t", np.dtype(np.uint16): "uint16_t",
          np.dtype(np.int32): "int", np.dtype(np.float32): "float"}
_NPTYPE = {"int8_t": np.int8, "uint8_t": np.uint8, "uint16_t": np.uint16, "int": np.int32,
           "float": np.float32}

_LAYOUT = """\
// Layouts (row-major, C order):
//   fb_start/fb_len[band], fb_w: band b weighs FFT magnitude bins fb_start[b] .. fb_start[b]+fb_len[b]-1
//     with fb_w[sum(fb_len[:b]) ...] (madmom LogarithmicFilterbank, 12/octave, 30 Hz..17 kHz, norm, unique,
//     for the 22 kHz bins: kNumLiveBands bands, the network's inputs 0..kNumLiveBands-1; its inputs up to
//     kNumBands-1 stay 0). The weights include the window gain 2 (frames of 1024, trained on 2048).
//   band_centre_hz[band]; bass_bands = number of leading bands with centre <= 200 Hz.
//   chroma_pc[bin]: pitch class 0..11 (C = 0, A4 = 440 Hz) of FFT bins 60 Hz..5 kHz, -1 elsewhere.
//   lstmL_w[g][i][j], lstmL_r[g][k][j], lstmL_b[g][j]: gate g in (input, forget, cell, output), input i,
//     previous output k, unit j; weight = int8 * lstmL_w_scale[g] (resp. lstmL_r_scale[g]); pre-activation
//     x.W + h_prev.R + b (+ peephole * c_prev for the input and forget gates, * the NEW c for the
//     output gate; the cell gate has none). lstmL_p[g][j], g in (input, forget, output): peephole =
//     int8 * lstmL_p_scale[g]. lstmL_h0/c0: initial output and cell state.
//   ff_w[j] * ff_scale, ff_b: output = sigmoid(h.w + b).
//   DBN, compact (madmom's tempo blocks): block b holds states dbn_block_first[b] .. dbn_block_first[b+1]-1.
//     Its first state (the tempo entry) has the transitions k in dbn_entry_pointers[b] ..
//     dbn_entry_pointers[b+1]-1 (from dbn_entry_states[k], with probability dbn_entry_probs[k]); every other
//     state s has exactly one, from s - 1 with probability 1. The first dbn_block_beats[b] states of block b
//     are the beat states. Expanded (music.dbn_expand) this is madmom's full CSR model exactly.
//   dbn_obs_lambda: beat states get density act, the others (1 - act) / (lambda - 1).
//   dbn_max_bpm: reported beats are at least 60 / dbn_max_bpm s apart.
"""


DBN_FULL = ("dbn_states", "dbn_pointers", "dbn_probs", "dbn_beat")


def dbn_compact(t) -> dict:
    """The compact DBN tables `model_data.h` stores, from madmom's full CSR model (`dbn_states`,
    `dbn_pointers`, `dbn_probs` by destination state, `dbn_beat`). A block starts at every state that is
    not reached from s - 1 alone with probability exactly 1 (the tempo entries); the beat states must be
    a leading run of each block. Asserts the structure and that `dbn_expand` gives the input back exactly."""
    S, P, Pr, B = (np.asarray(t[k]) for k in DBN_FULL)
    n = len(B)
    cnt = np.diff(P.astype(np.int64))
    head = P[:-1].astype(np.int64)
    single = (cnt == 1) & (S[np.minimum(head, len(S) - 1)] == np.arange(n) - 1) & \
        (Pr[np.minimum(head, len(S) - 1)] == np.float32(1))
    first = np.nonzero(~single)[0]
    assert len(first) and first[0] == 0
    bounds = np.r_[first, n]
    beats, ep, es, epr = [], [0], [], []
    for b in range(len(first)):
        blk = B[bounds[b]:bounds[b + 1]].astype(bool)
        nbeat = int(np.argmin(blk)) if not blk.all() else len(blk)
        assert not blk[nbeat:].any(), f"beat states of block {b} are not a leading run"
        beats.append(nbeat)
        s = first[b]
        es.append(S[P[s]:P[s + 1]])
        epr.append(Pr[P[s]:P[s + 1]])
        ep.append(ep[-1] + int(cnt[s]))
    c = {
        "dbn_block_first": bounds.astype(np.uint16),
        "dbn_block_beats": np.array(beats, np.uint8),
        "dbn_entry_pointers": np.array(ep, np.uint16),
        "dbn_entry_states": np.concatenate(es).astype(np.uint16),
        "dbn_entry_probs": np.concatenate(epr).astype(np.float32),
    }
    back = dbn_expand(c)
    for k in DBN_FULL:
        assert back[k].dtype == np.asarray(t[k]).dtype and np.array_equal(back[k], t[k]), k
    return c


def dbn_expand(c) -> dict:
    """madmom's full CSR DBN tables (`DBN_FULL`) from the compact ones (`dbn_compact`)."""
    first = np.asarray(c["dbn_block_first"]).astype(np.int64)
    ep = np.asarray(c["dbn_entry_pointers"]).astype(np.int64)
    n = int(first[-1])
    states, probs, ptr = [], [], [0]
    beat = np.zeros(n, np.uint8)
    for b in range(len(first) - 1):
        f0, f1 = first[b], first[b + 1]
        beat[f0:f0 + int(c["dbn_block_beats"][b])] = 1
        states.append(np.asarray(c["dbn_entry_states"][ep[b]:ep[b + 1]], np.uint16))
        probs.append(np.asarray(c["dbn_entry_probs"][ep[b]:ep[b + 1]], np.float32))
        ptr.append(ptr[-1] + ep[b + 1] - ep[b])
        states.append(np.arange(f0, f1 - 1, dtype=np.uint16))  # states f0+1 .. f1-1, each from s - 1
        probs.append(np.ones(f1 - f0 - 1, np.float32))
        ptr += list(ptr[-1] + np.arange(1, f1 - f0))
    return {"dbn_states": np.concatenate(states), "dbn_pointers": np.array(ptr, np.uint16),
            "dbn_probs": np.concatenate(probs), "dbn_beat": beat}


def _header_tables(t) -> dict:
    """`export_tables()` as `model_data.h` stores it: the full DBN tables replaced (in place) by the compact
    ones."""
    out = {}
    for k, v in t.items():
        if k == DBN_FULL[0]:
            out.update(dbn_compact(t))
        elif k not in DBN_FULL:
            out[k] = v
    return out


def _fmt(v, ctype):
    if ctype == "float":
        v = float(v)
        assert np.isfinite(v)
        s = "%.9g" % v
        if not any(c in s for c in ".e"):
            s += ".0"
        return s + "f"
    return "%d" % int(v)


def _array(a, ctype, per_line):
    """Nested-brace C initializer of `a`; innermost rows wrapped at `per_line` values."""
    if a.ndim == 1:
        vals = [_fmt(v, ctype) for v in a]
        lines = [", ".join(vals[i:i + per_line]) for i in range(0, len(vals), per_line)]
        return "{\n    " + ",\n    ".join(lines) + "\n}"
    return "{\n" + ",\n".join(_array(s, ctype, per_line) for s in a) + "\n}"


def write_header(tables: dict, path):
    """Write `model_data.h`: one `static const` per table (arrays with literal dimensions), `constexpr`
    sizes, all inside `namespace model`. Deterministic text (floats as %.9g, exact for float32). The DBN is
    written compactly (`dbn_compact`); `parse_header` expands it back."""
    t = tables
    h = _header_tables(t)
    out = [
        "// model_data.h -- generated by xmas-music-export; do not edit.",
        "// Tables for Arduino/music_layered (madmom lite): filterbank, chroma map, int8 LSTM beat network,",
        "// online DBN beat tracker. Regenerate: xmas-music-export --header Arduino/music_layered/model_data.h",
        "//",
        "// Model and algorithms: madmom, CPJKU, CC BY-NC-SA 4.0 (non-commercial use only),",
        f"//   https://github.com/CPJKU/madmom -- models/beats/2016/beats_lstm_{MODEL_NET + 1}.pkl (BEATS_LSTM[{MODEL_NET}]),",
        "//   weights rounded to int8 with one symmetric scale per matrix (max|w| / 127).",
        f"// Model SHA-256: {t['model_sha256']}",
        f"// madmom commit: {t['madmom_commit']}",
        f"// Exporter version: {EXPORTER_VERSION}",
        "//",
        _LAYOUT.rstrip("\n"),
        "#pragma once",
        "#include <stdint.h>",
        "",
        "namespace model {",
        "",
        f"constexpr int kSampleRate = {SR};",
        f"constexpr int kHop = {HOP};",
        f"constexpr int kFrame = {FRAME};",
        f"constexpr int kNumBins = {NBINS};",
        f"constexpr int kNumBands = {NBANDS};",
        f"constexpr int kNumLiveBands = {NBANDS_LIVE};",
        f"constexpr int kNumFeatures = {NFEAT};",
        f"constexpr int kFbWeights = {len(t['fb_w'])};",
        f"constexpr int kLstmLayers = 3;",
        f"constexpr int kLstmUnits = {NUNITS};",
        f"constexpr int kDbnStates = {len(t['dbn_beat'])};",
        f"constexpr int kDbnTransitions = {len(t['dbn_states'])};",
        f"constexpr int kDbnBeatStates = {int(t['dbn_beat'].sum())};",
        f"constexpr int kDbnBlocks = {len(h['dbn_block_beats'])};",
        f"constexpr int kDbnEntryTransitions = {len(h['dbn_entry_states'])};",
        f"constexpr int kExporterVersion = {EXPORTER_VERSION};",
        "",
    ]
    for name, v in h.items():
        if isinstance(v, str):
            out += [f'static const char {name}[] = "{v}";', ""]
            continue
        v = np.asarray(v)
        ctype = _CTYPE[v.dtype]
        if v.ndim == 0:
            out.append(f"static const {ctype} {name} = {_fmt(v, ctype)};")
        else:
            dims = "".join(f"[{d}]" for d in v.shape)
            per_line = 8 if ctype == "float" else 25
            out.append(f"static const {ctype} {name}{dims} = {_array(v, ctype, per_line)};")
        out.append("")
    out += ["}  // namespace model", ""]
    Path(path).write_text("\n".join(out))


_DECL = re.compile(r"^static const (\w+) (\w+)(\[\]|(?:\[\d+\])*) = (.*?);$", re.M | re.S)


def parse_header(path, expand=True) -> dict:
    """Read `model_data.h` back into the dict `export_tables` returns (same keys, dtypes, shapes): the
    compact DBN tables are expanded to madmom's full ones (`dbn_expand`). `expand=False`: the tables as
    stored."""
    t = {}
    for ctype, name, dims, body in _DECL.findall(Path(path).read_text()):
        if ctype == "char":
            t[name] = body.strip().strip('"')
            continue
        dt = _NPTYPE[ctype]
        vals = [s.strip() for s in body.replace("{", " ").replace("}", " ").split(",")]
        vals = [float(s.rstrip("f")) if ctype == "float" else int(s) for s in vals if s]
        shape = tuple(int(d) for d in re.findall(r"\d+", dims))
        t[name] = np.array(vals, dt).reshape(shape)
    if not expand or "dbn_block_first" not in t:
        return t
    full = dbn_expand(t)
    out = {}
    for k, v in t.items():
        if k == "dbn_block_first":
            out.update(full)
        elif not k.startswith(("dbn_block_", "dbn_entry_")):
            out[k] = v
    return out


def export_header(path):
    write_header(export_tables(), path)


# --- golden fixture ---------------------------------------------------------------------------------

def coordinates(path=COORDINATES_H) -> np.ndarray:
    """Bulb positions (NUM_LEDS, 3) int8 from a `coordinates.h`."""
    s = Path(path).read_text()
    n = int(re.search(r"#define\s+NUM_LEDS\s+(\d+)", s).group(1))
    s = s[s.index("cartesian"):]
    s = s[:s.index("};")]
    rows = re.findall(r"\{\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\s*\}", s)
    assert len(rows) == n, (len(rows), n)
    return np.array(rows, int).astype(np.int8)


def spike_wave(fx):
    """The spike's own wave colours (`beatlab.colors(..., "wave")`, imported lazily from `spikes/music_beat`)
    at 40 instants over the fixture's beats: downbeat flags from `downbeat_vote`, strength 1, period = the
    tracker's last reported interval (as `bpm`), the fixture's frozen bulbs. Returns `(spike_t, spike_rgb)`."""
    import sys
    sys.path.insert(0, str(ROOT / "spikes" / "music_beat"))
    try:
        import beatlab
    finally:
        sys.path.pop(0)
    tables = {k[4:]: v for k, v in fx.items() if k.startswith("tab_")}
    fr = np.asarray(fx["beat_frames"]).astype(int)
    feats, mag = frontend(synth_clip(int(fx["seed"])), tables)
    down = downbeat_vote(feats, mag, fr, tables)
    bt = fr / FPS
    per = np.r_[0.5, np.diff(fr) / FPS]
    ev = beatlab.Events(bt, down, np.ones(len(bt)), bt, 60.0 / per)
    t = np.linspace(0.6, 10.8, 40)
    P = np.asarray(fx["bulbs"], float)
    return t, np.stack([beatlab.colors(P, ev, float(x), "wave") for x in t])


def reference_features(x) -> np.ndarray:
    """madmom's online front end for 22 kHz, built explicitly (`RNNBeatProcessor`'s own preprocessing is
    fixed at 44.1 kHz / 2048): frames of FRAME every HOP (origin online), STFT, the logarithmic filterbank
    (12/octave, 30 Hz..17 kHz, norm, unique: NBANDS_LIVE bands), log10(1 + x), positive difference; on
    WINDOW_GAIN * x (linear before the STFT: the gain the exporter folds into fb_w). The bands are padded
    to NBANDS with zeros, spectrum and difference alike: (T, NFEAT) float32."""
    from madmom.audio.filters import LogarithmicFilterbank
    from madmom.audio.signal import FramedSignalProcessor, Signal
    from madmom.audio.spectrogram import (FilteredSpectrogramProcessor, LogarithmicSpectrogramProcessor,
                                          SpectrogramDifferenceProcessor)
    from madmom.audio.stft import ShortTimeFourierTransformProcessor
    from madmom.processors import SequentialProcessor
    chain = SequentialProcessor([
        FramedSignalProcessor(frame_size=FRAME, hop_size=HOP, origin="online"),
        ShortTimeFourierTransformProcessor(),
        FilteredSpectrogramProcessor(filterbank=LogarithmicFilterbank, num_bands=12, fmin=30, fmax=17000,
                                     norm_filters=True, unique_filters=True),
        LogarithmicSpectrogramProcessor(mul=1, add=1),
        SpectrogramDifferenceProcessor(diff_ratio=0.5, positive_diffs=True, stack_diffs=np.hstack),
    ])
    sig = Signal((np.float32(WINDOW_GAIN) * np.asarray(x, np.float32)), sample_rate=SR, num_channels=1)
    f = np.asarray(chain.process(sig), np.float32)
    assert f.shape[1] == 2 * NBANDS_LIVE, f.shape
    out = np.zeros((len(f), NFEAT), np.float32)
    out[:, :NBANDS_LIVE] = f[:, :NBANDS_LIVE]
    out[:, NBANDS:NBANDS + NBANDS_LIVE] = f[:, NBANDS_LIVE:]
    return out


def golden(path, spike=None, bulbs=None, portal=None):
    """Write the test fixture (npz) for `synth_clip(SEED)`: madmom's 162 features per frame, the int8
    network's activations, the online DBN's reported beats as frame indices, a frozen copy of the bulb
    positions, every `export_tables()` entry as `tab_<key>`, the model hash and madmom commit.

    `bulbs` (N, 3) int8: the frozen positions to store. Pass the existing fixture's `bulbs` when
    regenerating, so a recalibrated `coordinates.h` does not re-base the fixture; None reads
    `coordinates.h` (first generation, or a deliberate re-base).

    `portal`, if given, is called with the clip and returns the portal trace dict (`portal_traces`), stored
    key for key.

    `spike`, if given, is called with the fixture dict (tables included, as `tab_<key>`) and returns `(spike_t (40,), spike_rgb (40, 450, 3))`,
    the spike's own wave colours at 40 instants; stored as `spike_t`/`spike_rgb`."""
    from madmom.features.beats import DBNBeatTrackingProcessor
    clip = synth_clip(SEED)
    proc = _madmom_lite()[0]
    feats = reference_features(clip)
    act = proc.processors[1](feats)
    feats, act = np.asarray(feats), np.asarray(act).ravel()
    assert feats.dtype == np.float32 and feats.shape == (int(np.ceil(len(clip) / HOP)), NFEAT)
    beats = DBNBeatTrackingProcessor(fps=FPS, online=True).process_online(act, reset=True)
    tables = export_tables()
    fx = {
        "seed": np.array(SEED, np.int64),
        "clip_sha256": hashlib.sha256(clip.tobytes()).hexdigest(),
        "features": feats,
        "activations": act.astype(np.float32),
        "beat_frames": np.round(np.asarray(beats, np.float64) * FPS).astype(np.int64),
        "bulbs": coordinates() if bulbs is None else np.asarray(bulbs).astype(np.int8),
        "model_sha256": tables["model_sha256"],
        "madmom_commit": tables["madmom_commit"],
    }
    if spike is not None:
        st, srgb = spike({**fx, **{f"tab_{k}": v for k, v in tables.items()}})
        st, srgb = np.asarray(st, np.float64), np.asarray(srgb, np.float32)
        assert st.shape == (40,) and srgb.shape == (40, len(fx["bulbs"]), 3)
        fx["spike_t"], fx["spike_rgb"] = st, srgb
    if portal is not None:
        fx.update(portal(clip))
    fx.update({f"tab_{k}": v for k, v in tables.items()})
    np.savez_compressed(path, **fx)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="xmas-music-export", description=(
        "Export madmom lite (madmom at the pinned commit required) to the music_layered firmware header "
        "and/or write the golden test fixture."))
    ap.add_argument("--header", type=Path, help="write model_data.h here")
    ap.add_argument("--golden", type=Path, help="write the golden fixture (npz) here")
    ap.add_argument("--fresh-bulbs", action="store_true", help=(
        "take the fixture's bulb positions from music_layered/coordinates.h even if the fixture exists "
        "(default: keep the existing fixture's frozen copy)"))
    a = ap.parse_args(argv)
    if not (a.header or a.golden):
        ap.error("nothing to do: give --header and/or --golden")
    commit = installed_madmom_commit()
    if commit != MADMOM_COMMIT:
        print(f"warning: madmom commit {commit}, pinned {MADMOM_COMMIT}; output will not match the fixture")
    if a.header:
        a.header.parent.mkdir(parents=True, exist_ok=True)
        export_header(a.header)
        print(f"wrote {a.header}")
    if a.golden:
        a.golden.parent.mkdir(parents=True, exist_ok=True)
        bulbs = None
        if a.golden.exists() and not a.fresh_bulbs:
            with np.load(a.golden, allow_pickle=False) as z:
                bulbs = z["bulbs"]
        golden(a.golden, spike=spike_wave, bulbs=bulbs, portal=portal_traces)
        src = "coordinates.h" if bulbs is None else "the existing fixture"
        print(f"wrote {a.golden} (bulbs from {src})")
    return 0
