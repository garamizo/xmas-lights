"""Spike: real-time beat / downbeat / tempo tracking for a music-reactive tree, and a light-show renderer.

Every tracker except `reference` is causal: it sees audio up to "now" only, and an event's time is the moment the
tracker would fire the lights (not the beat time it later realises). `reference` is madmom's offline joint
beat/downbeat tracker (it sees the whole song) and is the stand-in for ground truth.

Trackers return Events(t, down, strength, bpm_t, bpm). Front end for the ESP32-sized trackers: 16 kHz mono,
512-point FFT, hop 256 (16 ms), frames timed at their window's end (when the samples exist).
"""
import os, pickle, re
from dataclasses import dataclass, field
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
MUSIC = os.path.join(HERE, "music")
CACHE = os.path.join(HERE, "cache")
SONGS = ["choice", "vibeace", "fishin", "nutcracker", "sweetwaltz", "vibeace_talk", "nutcracker_talk", "talk"]
# Speech clips (make_mixes.py): a mix's truth is its clean song's reference; speech alone has no beats.
REF_OF = {"vibeace_talk": "vibeace", "nutcracker_talk": "nutcracker", "talk": None}
SR, NFFT, HOP = 16000, 512, 256
FPS = SR / HOP  # ODF frames per second (62.5)


def song_path(name):
    return next(os.path.join(MUSIC, f) for f in os.listdir(MUSIC) if f.startswith(name + "."))


@dataclass
class Events:
    t: np.ndarray                 # firing times (s)
    down: np.ndarray              # bool per event
    strength: np.ndarray          # 0..1 per event
    bpm_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    bpm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    off_t: np.ndarray = field(default_factory=lambda: np.zeros(0))   # off-beat firing times (s), see offbeats()
    off_s: np.ndarray = field(default_factory=lambda: np.zeros(0))   # off-beat strength 0..1


def _ev(t, down=None, strength=None, bpm_t=(), bpm=()):
    t = np.asarray(t, float)
    return Events(t, np.zeros(len(t), bool) if down is None else np.asarray(down, bool),
                  np.ones(len(t)) if strength is None else np.clip(np.asarray(strength, float), 0, 1),
                  np.asarray(bpm_t, float), np.asarray(bpm, float))


# ---------------------------------------------------------------- audio front end (shared by the ESP32-sized trackers)
class Front:
    """STFT features of one song: frame times, log spectral flux (all / bass), bass energy, chroma, RMS dB."""

    def __init__(self, y):
        import librosa
        self.y = y
        n = 1 + (len(y) - NFFT) // HOP
        idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
        X = np.abs(np.fft.rfft(y[idx] * np.hanning(NFFT), axis=1))          # (frames, 257)
        self.X = X
        self.t = (np.arange(n) * HOP + NFFT) / SR                              # end of each window
        f = np.fft.rfftfreq(NFFT, 1 / SR)
        L = np.log1p(100 * X)
        d = np.maximum(0, np.diff(L, axis=0, prepend=L[:1]))
        self.flux = d.sum(1)
        self.bass_flux = d[:, (f >= 30) & (f <= 200)].sum(1)
        self.bass_energy = (X[:, (f >= 40) & (f <= 200)] ** 2).sum(1)
        self.high_flux = d[:, f >= 2000].sum(1)                                # hi-hats, snare, claps
        C = librosa.filters.chroma(sr=SR, n_fft=NFFT) @ (X.T ** 2)
        self.chroma = (C / (C.sum(0, keepdims=True) + 1e-9)).T                 # (frames, 12)
        self.rms_db = 10 * np.log10(np.convolve((y[idx] ** 2).mean(1), np.ones(16) / 16, "full")[:n] + 1e-10)


_FRONT, _Y = {}, {}


def load(name, sr=SR):
    key = (name, sr)
    if key not in _Y:
        import librosa
        _Y[key] = librosa.load(song_path(name), sr=sr, mono=True)[0].astype(np.float32)
    return _Y[key]


def dur(name):
    return len(load(name)) / SR


def front(name):
    if name not in _FRONT:
        _FRONT[name] = Front(load(name))
    return _FRONT[name]


def _gate(fr, i, floor_db):
    """Silence gate: no beats while the last 0.25 s is quieter than floor_db (dBFS)."""
    return fr.rms_db[i] > floor_db


# ------------------------------------------------------------------------------------------------ causal trackers
def energy_avg(name, ratio=1.4, refractory=0.3, avg_s=1.0, floor_db=-50):
    """Bass energy (40-200 Hz) above `ratio` x its mean over the last `avg_s` seconds (WLED / beat-sync style)."""
    fr = front(name)
    E, W = fr.bass_energy, max(2, int(avg_s * FPS))
    cs = np.cumsum(np.r_[0, E])
    out, s, last, above = [], [], -1e9, False
    for i in range(W, len(E)):
        avg = (cs[i] - cs[i - W]) / W
        hit = E[i] > ratio * avg and _gate(fr, i, floor_db)
        if hit and not above and fr.t[i] - last >= refractory:
            out.append(fr.t[i]); s.append(min(1, (E[i] / (avg + 1e-12) - ratio) / ratio + 0.4)); last = fr.t[i]
        above = hit
    return _ev(out, strength=s)


def flux_peaks(name, delta=0.08, med_s=0.5, refractory=0.12, floor_db=-50):
    """Spectral-flux onsets: a local max (one frame of look-ahead) above the running median + delta, flux scaled by
    a slowly decaying running max (automatic gain)."""
    fr = front(name)
    o, W = fr.flux, max(3, int(med_s * FPS))
    peak, on = 1e-6, np.zeros(len(o))
    for i in range(len(o)):
        peak = max(o[i], peak * 0.999)
        on[i] = o[i] / peak
    out, s, last = [], [], -1e9
    for i in range(W + 2, len(o)):
        j = i - 1   # candidate peak; frame i is the look-ahead, so we fire at t[i]
        thr = np.median(on[j - W:j]) + delta
        if on[j] > on[j - 1] and on[j] >= on[i] and on[j] > thr and fr.t[i] - last >= refractory and _gate(fr, i, floor_db):
            out.append(fr.t[i]); s.append(on[j]); last = fr.t[i]
    return _ev(out, strength=s)


def _tempo_scores(odf, lo_bpm=60, hi_bpm=180, half_w=0.0):
    """Comb-filtered autocorrelation of an ODF window; returns (bpms, score). half_w adds the autocorrelation at
    half the period (eighth notes): a real beat level usually has them, a dotted (3:2) one does not."""
    o = odf - np.convolve(odf, np.ones(15) / 15, "same")
    o = np.maximum(o, 0)
    n = len(o)
    acf = np.correlate(o, o, "full")[n - 1:] / (n - np.arange(n))
    bpms = np.arange(lo_bpm, hi_bpm + 1, 1.0)
    sc = np.zeros(len(bpms))
    for k, b in enumerate(bpms):
        p = 60 * FPS / b
        for h in range(1, 5):
            c = int(round(h * p))
            if c + h < n:
                sc[k] += acf[max(0, c - h + 1):c + h].sum() / (2 * h - 1)
        if half_w:
            c = int(round(p / 2))
            sc[k] += half_w * acf[c - 1:c + 2].sum() / 3
    return bpms, sc


def flux_pll(name, alpha=0.9, prior_bpm=120, meter="auto", floor_db=-50, tempo_every=0.5, lead_ms=25):
    """BTrack-style causal beat tracker: spectral-flux ODF -> comb-filter tempo (log-Gaussian prior, smoothed over
    time) -> cumulative beat score; half a period after each beat, predict the next one; downbeat by a bar-position
    vote on bass onsets and chord changes. Fires lead_ms before the predicted frame (the ODF frame is timed at its
    window's end, and the prediction is made half a period ahead, so this stays causal). Small enough for an ESP32."""
    fr = front(name)
    o = fr.flux / (np.percentile(fr.flux, 99) + 1e-9)   # shortcut: a real device uses a running max (as flux_pll2)
    return _btrack(fr, o, alpha, prior_bpm, meter, floor_db, tempo_every, lead_ms)


def _btrack(fr, o, alpha, prior_bpm, meter, floor_db, tempo_every, lead_ms, half_w=0.0):
    """The BTrack-style core shared by flux_pll and flux_pll2 (o: the onset detection function, ~0..1)."""
    n, buf = len(o), int(8 * FPS)
    cs = np.zeros(n)
    post, bpm, period = None, float(prior_bpm), 60 * FPS / prior_bpm
    bpm_t, bpm_v, beats, last, pred = [], [], [], None, None
    tick = max(1, int(tempo_every * FPS))
    for i in range(n):
        if i >= int(2 * FPS) and i % tick == 0:
            bpms, sc = _tempo_scores(o[max(0, i - buf):i + 1], half_w=half_w)
            like = sc * np.exp(-0.5 * (np.log2(bpms / prior_bpm) / 0.6) ** 2)
            like = like / (like.sum() + 1e-12)
            if post is None:
                post = like
            else:
                k = np.exp(-0.5 * (np.arange(-10, 11) / 3.0) ** 2)
                post = np.convolve(post, k / k.sum(), "same") * like
                post = post / (post.sum() + 1e-12)
            bpm = float(bpms[np.argmax(post)])
            period = 60 * FPS / bpm
            bpm_t.append(fr.t[i]); bpm_v.append(bpm)
        P = period
        a, b = max(0, i - int(2 * P)), i - int(P / 2)
        if b > a:
            k = np.arange(a, b)
            w = np.exp(-0.5 * (5 * np.log((i - k) / P)) ** 2)
            cs[i] = (1 - alpha) * o[i] + alpha * np.max(w * cs[a:b])
        else:
            cs[i] = o[i]
        if post is None:
            continue
        if last is None:                             # first beat: strongest recent score
            last = i - int(np.argmax(cs[max(0, i - int(P)):i + 1][::-1]))
        if pred is None and i - last >= int(P / 2):  # predict: extend the score into the future with no ODF
            m = int(round(1.5 * P))
            fut = np.r_[cs[:i + 1], np.zeros(m)]
            for j in range(i + 1, i + 1 + m):
                a2, b2 = max(0, j - int(2 * P)), j - int(P / 2)
                kk = np.arange(a2, b2)
                fut[j] = alpha * np.max(np.exp(-0.5 * (5 * np.log((j - kk) / P)) ** 2) * fut[a2:b2])
            js = np.arange(i + 1, i + 1 + m)
            g = np.exp(-0.5 * ((js - (last + P)) / (P / 6)) ** 2)
            pred = int(js[np.argmax(fut[i + 1:] * g)])
        if pred is not None and i >= pred:
            if _gate(fr, i, floor_db):
                beats.append(i)
            last, pred = i, None
    t = fr.t[np.array(beats, int)] - lead_ms / 1000 if beats else np.zeros(0)
    down = downbeat_vote(fr, t, meter)
    s = np.array([min(1, o[max(0, j - 3):j + 1].max()) for j in beats]) if beats else np.zeros(0)
    return _ev(t, down, 0.4 + 0.6 * s, bpm_t, bpm_v)


def _agc(x, decay=0.9995):
    """x scaled by a slowly decaying running max (causal automatic gain)."""
    out, m = np.zeros(len(x)), 1e-9
    for i, v in enumerate(x):
        m = max(v, m * decay)
        out[i] = v / m
    return out


_MEL = {}


def superflux(fr, bands=40, lag=2, width=3):
    """SuperFlux onset function (Boeck & Widmer 2013): log mel-band magnitudes, each frame minus the max over
    `width` neighbouring bands `lag` frames earlier, positive part summed. The max filter ignores vibrato
    (voice, strings) that plain flux reads as onsets."""
    import librosa
    from scipy.ndimage import maximum_filter1d
    if bands not in _MEL:
        _MEL[bands] = librosa.filters.mel(sr=SR, n_fft=NFFT, n_mels=bands, fmin=30, fmax=8000)
    M = np.log10(1 + 100 * fr.X @ _MEL[bands].T)
    ref = maximum_filter1d(M, width, axis=1)
    d = np.zeros(len(M))
    d[lag:] = np.maximum(0, M[lag:] - ref[:-lag]).sum(1)
    return d


def flux_pll2(name, odf="flux", bass_w=0.5, half_w=2.0, alpha=0.9, prior_bpm=120, meter="auto",
              floor_db=-50, tempo_every=0.5, lead_ms=25):
    """flux_pll with the three cheap fixes: SuperFlux onsets (no vibrato onsets), bass onsets mixed in (kicks
    anchor the phase on the beat, not the off-beat), and tempo scored with its half-period pulse (no dotted 3:2
    tempo). Running-max gain instead of a whole-song percentile. Still a few % of one ESP32 core."""
    fr = front(name)
    base = superflux(fr) if odf == "superflux" else fr.flux
    o = (_agc(base) + bass_w * _agc(fr.bass_flux)) / (1 + bass_w)
    return _btrack(fr, o, alpha, prior_bpm, meter, floor_db, tempo_every, lead_ms, half_w)


def downbeat_vote(fr, beat_t, meter="auto", decay=0.85):
    """Causal downbeat guess: each beat's bar position k = beat index mod M gets a decaying vote from its bass onset
    strength and the chord change across it (the change needs the next beat's audio, so the vote for beat j lands
    when beat j+1 arrives). The downbeat is the position with the most votes; meter 'auto' picks 3 or 4 by contrast."""
    nb = len(beat_t)
    down = np.zeros(nb, bool)
    if nb < 3:
        return down
    fi = np.searchsorted(fr.t, beat_t)
    fi = np.clip(fi, 0, len(fr.t) - 1)
    bass = np.array([fr.bass_flux[max(0, j - 3):j + 3].sum() for j in fi])
    bass = bass / (np.percentile(bass, 90) + 1e-9)
    acc = {3: np.zeros(3), 4: np.zeros(4)}
    M = 4 if meter == "auto" else int(meter)
    for j in range(nb):
        if j >= 2:  # beat j-1's features are complete now (chroma over [j-2, j-1] and [j-1, j])
            a = fr.chroma[fi[j - 2]:fi[j - 1]].mean(0)
            b = fr.chroma[fi[j - 1]:fi[j]].mean(0)
            chg = 1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
            v = 0.5 * bass[j - 1] + 4.0 * chg
            for m in (3, 4):
                acc[m] *= decay ** (1 / m)
                acc[m][(j - 1) % m] += v
        if meter == "auto" and j >= 8:
            con = {m: (acc[m].max() - acc[m].mean()) / (acc[m].mean() + 1e-9) for m in (3, 4)}
            M = 3 if con[3] > 1.25 * con[4] else 4
        if j >= 4:
            down[j] = j % M == int(np.argmax(acc[M]))
    return down


def aubio_tempo(name, win=1024, meter="auto", floor_db=-50):
    """aubio's causal beat tracker (C library, Davies & Plumbley), fed 16 ms blocks; downbeat by downbeat_vote."""
    import aubio
    y, fr = load(name), front(name)
    tr = aubio.tempo("default", int(win), HOP, SR)
    out, bt, bv = [], [], []
    for k in range(len(y) // HOP):
        blk = y[k * HOP:(k + 1) * HOP]
        now = (k + 1) * HOP / SR
        if tr(blk)[0]:
            i = min(len(fr.t) - 1, int(np.searchsorted(fr.t, now)))
            if _gate(fr, i, floor_db):
                out.append(now)
        if k % 32 == 0 and tr.get_bpm() > 0:
            bt.append(now); bv.append(tr.get_bpm())
    t = np.array(out)
    return _ev(t, downbeat_vote(fr, t, meter), None, bt, bv)


def madmom_online(name, meter="auto"):
    """madmom RNN (unidirectional, online, all 8 networks) + online DBN beat tracker, past-only frames as when
    streaming; downbeat by downbeat_vote. PC-class only."""
    from madmom.audio.signal import Signal
    from madmom.features.beats import RNNBeatProcessor, DBNBeatTrackingProcessor
    sig = Signal(load(name, 44100), sample_rate=44100, num_channels=1)
    act = RNNBeatProcessor(online=True, origin="online")(sig)
    dbn = DBNBeatTrackingProcessor(fps=100, online=True)
    t = np.asarray(dbn.process_online(act, reset=True), float)
    fr = front(name)
    ibi = np.diff(t)
    return _ev(t, downbeat_vote(fr, t, meter), None, t[1:], 60 / np.maximum(ibi, 1e-3))


def _quantize(nn, bits=8):
    """Round every weight matrix of a madmom network to `bits`-bit symmetric integers (one scale per matrix)."""
    for layer in nn.layers:
        for g in [v for v in vars(layer).values() if hasattr(v, "__dict__")] + [layer]:
            for k in ("weights", "recurrent_weights", "peephole_weights"):
                w = getattr(g, k, None)
                if isinstance(w, np.ndarray) and w.size > 1:
                    sc = np.abs(w).max() / (2 ** (bits - 1) - 1)
                    setattr(g, k, (np.round(w / sc) * sc).astype(w.dtype))


def madmom_lite(name, net=0, bits=8, meter="auto", origin="online"):
    """What an ESP32 port of madmom would run: ONE of the 8 online beat networks (3 x 25-unit LSTM, 30k weights,
    rounded to `bits`-bit integers: ~29 KiB), 44.1 kHz, one 2048-point FFT per 10 ms, the online DBN beat tracker
    (5.6k states); downbeat by downbeat_vote. origin "online": each 2048-sample frame ends at its timestamp, as on
    the board (madmom's default centres it: 23 ms of future audio). Models CC BY-NC-SA (non-commercial use)."""
    from madmom.models import BEATS_LSTM
    from madmom.audio.signal import Signal
    from madmom.features.beats import RNNBeatProcessor, DBNBeatTrackingProcessor
    net, bits = int(net), int(bits)
    proc = RNNBeatProcessor(online=True, nn_files=[BEATS_LSTM[net]], origin=origin)
    if bits < 32:
        for n in proc.processors[-1].processors[0].processors:
            _quantize(n, bits)
    sig = Signal(load(name, 44100), sample_rate=44100, num_channels=1)
    t = np.asarray(DBNBeatTrackingProcessor(fps=100, online=True).process_online(proc(sig), reset=True), float)
    fr = front(name)
    return _ev(t, downbeat_vote(fr, t, meter), None, t[1:], 60 / np.maximum(np.diff(t), 1e-3))


def madmom_cpp(name):
    """The firmware's C++ tracker (Arduino/music_layered/beat_tracker.cpp) through the host driver, with the board
    defaults (AGC, DC filter, silence gate -60 dBFS, stop gate), fed as the board is: audio at the firmware's
    rate (`music.SR`), whole `music.HOP`-sample hops, no leading zeros. The event of DBN frame f is timed at the
    end of that frame, (f + 1) / 100 s (the conformance runs prepend HOP - 1 zeros, which makes frame f end at f / 100 s: the same audio instant). Downbeat: the causal
    vote of the spec. Never cached (it depends on the C++ and the vote constants)."""
    import sys, tempfile
    sys.path.insert(0, os.path.join(REPO, "src"))
    from xmas_lights import music
    global _HOST
    if _HOST is None:
        _HOST = music.build_host(tempfile.mkdtemp(prefix="music_host_"))
    x = load(name, music.SR)
    x = x[:len(x) // music.HOP * music.HOP]
    r = music.run_host(_HOST, "track", x, cols=3)
    t = (r[:, 0].astype(float) + 1) / 100
    return _ev(t, r[:, 1] > 0.5, None, t[1:], 60 / np.maximum(np.diff(t), 1e-3))


_HOST = None


def reference(name):
    """madmom offline RNN + DBN joint beat/downbeat tracker (3/4 and 4/4). Sees the whole song: not real-time."""
    from madmom.audio.signal import Signal
    from madmom.features.downbeats import RNNDownBeatProcessor, DBNDownBeatTrackingProcessor
    sig = Signal(load(name, 44100), sample_rate=44100, num_channels=1)
    r = DBNDownBeatTrackingProcessor(beats_per_bar=[3, 4], fps=100)(RNNDownBeatProcessor()(sig))
    t = r[:, 0]
    return _ev(t, r[:, 1] == 1, None, t[1:], 60 / np.maximum(np.diff(t), 1e-3))


TRACKERS = {  # id: (label, fn, runs on the ESP32?)
    "energy_avg": ("Bass energy vs average", energy_avg, True),
    "flux_peaks": ("Spectral-flux onsets", flux_peaks, True),
    "flux_pll": ("Flux + tempo + predict (BTrack-like)", flux_pll, True),
    "flux_pll2": ("BTrack-like v2 (bass, half-beat tempo)", flux_pll2, True),
    "aubio_tempo": ("aubio tempo", aubio_tempo, True),
    "madmom_lite": ("madmom lite: 1 net, int8", madmom_lite, True),
    "madmom_cpp": ("madmom lite in C++ (the firmware)", madmom_cpp, True),
    "madmom_online": ("madmom online RNN (PC)", madmom_online, False),
    "reference": ("Offline reference (sees future)", reference, False),
}


def run(tracker, name, **kw):
    """Tracker result with its off-beats; default parameters are cached on disk. The reference of a speech clip
    comes from REF_OF."""
    if tracker == "reference" and name in REF_OF:
        return run("reference", REF_OF[name]) if REF_OF[name] else _ev([])
    if tracker in NO_CACHE:
        ev = TRACKERS[tracker][1](name, **kw)
        ev.off_t, ev.off_s = offbeats(name, ev, tracker)
        return ev
    if not kw and (tracker, name) in _RUN:
        return _RUN[tracker, name]
    path = os.path.join(CACHE, f"{name}__{tracker}.pkl")
    if not kw and os.path.exists(path):
        ev = pickle.load(open(path, "rb"))
    else:
        ev = TRACKERS[tracker][1](name, **kw)
        if not kw:
            os.makedirs(CACHE, exist_ok=True)
            pickle.dump(ev, open(path, "wb"))
    ev.off_t, ev.off_s = offbeats(name, ev, tracker)
    if not kw:
        _RUN[tracker, name] = ev
    return ev


NO_CACHE = {"madmom_cpp"}  # depend on code, not only on parameters: never cached (the disk cache is keyed by name)
_RUN = {}  # default-parameter results of this process


NO_TEMPO = {"energy_avg", "flux_peaks"}  # onset detectors: no beat period, so no off-beats


def offbeats(name, ev, tracker, memory=0.7):
    """Off-beats (the "and" between beats). Causal trackers: fired at beat + half the beat period known at that
    beat (dropped if the next beat comes first). The reference: true midpoints. Strength: the song's off-beat groove
    so far, an exponential average (memory) of hi-hat/snare-band flux at past off-beats over that at their on-beats;
    measured after each off-beat, so the strength itself is causal too."""
    if tracker in NO_TEMPO or len(ev.t) < 2:
        return np.zeros(0), np.zeros(0)
    fr = front(name)
    hf = lambda t: fr.high_flux[np.searchsorted(fr.t, t - 0.03):np.searchsorted(fr.t, t + 0.06) + 1].max(initial=0)
    out, ss, groove = [], [], 0.5
    for j in range(len(ev.t) - (tracker == "reference")):
        if tracker == "reference":
            o = 0.5 * (ev.t[j] + ev.t[j + 1])
        else:
            o = ev.t[j] + 0.5 * period_at(ev, ev.t[j])
            if j + 1 < len(ev.t) and o >= ev.t[j + 1] - 0.03:
                continue
        out.append(o); ss.append(float(np.clip(groove, 0.1, 1)))
        groove = memory * groove + (1 - memory) * min(2.0, hf(o) / (hf(ev.t[j]) + 1e-6))
    return np.array(out), np.array(ss)


# ----------------------------------------------------------------------------------------------------- scoring
def match(ref, est, tol=0.07):
    """Greedy one-to-one matching within tol (s): (hits, signed offsets est - ref)."""
    used, offs = np.zeros(len(est), bool), []
    for r in ref:
        if not len(est):
            break
        d = np.abs(est - r)
        d[used] = np.inf
        k = int(np.argmin(d))
        if d[k] <= tol:
            used[k] = True
            offs.append(est[k] - r)
    return len(offs), np.array(offs)


def fscore(ref, est, tol=0.07):
    h, _ = match(ref, est, tol)
    p, r = h / max(len(est), 1), h / max(len(ref), 1)
    return 0.0 if h == 0 else 2 * p * r / (p + r)


def score(ref: Events, ev: Events, skip=5.0, dur=None):
    """Beat F (+-70 ms), downbeat F, median firing offset (ms; + = late), fires per minute (when dur, the clip's
    length in s, is given). The first `skip` s (warm-up) is ignored. No reference beats (speech only): F is NaN; no downbeats emitted against a reference with some: down F is 0."""
    rb, eb = ref.t[ref.t > skip], ev.t[ev.t > skip]
    rd, ed = ref.t[ref.down & (ref.t > skip)], ev.t[ev.down & (ev.t > skip)]
    _, offs = match(rb, eb)
    nan = float("nan")
    return dict(beat_f=fscore(rb, eb) if len(rb) else nan, down_f=(fscore(rd, ed) if ev.down.any() else 0.0) if len(rd) else nan,
                per_min=len(eb) / (dur - skip) * 60 if dur else nan,
                off_f=fscore(ref.off_t[ref.off_t > skip], ev.off_t[ev.off_t > skip]) if len(ev.off_t) and len(ref.off_t) else nan,
                offset_ms=float(np.median(offs) * 1000) if len(offs) else float("nan"))


# ------------------------------------------------------------------------------------------------- light show
def bulbs():
    """Calibrated bulb positions (N, 3), z up, from music_layered/coordinates.h (only the listed rows)."""
    s = open(os.path.join(REPO, "Arduino", "music_layered", "coordinates.h")).read()
    s = s[s.index("cartesian"):s.index("};")]
    return np.array(re.findall(r"\{\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\s*\}", s), float)


def _hsv(h, s=1.0, v=1.0):
    """hue 0..1 (array ok) -> RGB (..., 3) in 0..1."""
    h = np.asarray(h, float)[..., None]
    k = (np.array([5, 3, 1]) + h * 6) % 6
    return v * (1 - s * np.clip(np.minimum(k, 4 - k), 0, 1))


def period_at(ev: Events, t, default=0.5):
    if len(ev.bpm_t) and ev.bpm_t[0] <= t:
        return 60 / ev.bpm[np.searchsorted(ev.bpm_t, t, "right") - 1]
    past = ev.t[ev.t <= t][-9:]
    return float(np.median(np.diff(past))) if len(past) > 2 else default


def colors(P, ev: Events, t, style="fireworks"):
    """Per-bulb RGB (0..1) at time t for one tracker's events. P: bulb positions."""
    N = len(P)
    z = P[:, 2] / max(P[:, 2].max(), 1)
    past = np.nonzero(ev.t <= t)[0]
    out = np.zeros((N, 3)) + 0.02
    bar_hue = (np.count_nonzero(ev.down[past]) * 0.137) % 1 if len(past) else 0.0
    if style == "fireworks":
        for k in past[-8:]:
            a, dn, st = t - ev.t[k], ev.down[k], ev.strength[k]
            D = 1.4 if dn else 0.8
            if a > D:
                continue
            rng = np.random.default_rng(int(ev.t[k] * 1000))
            c = P[rng.integers(N)] if not dn else np.r_[rng.uniform(-10, 10, 2), rng.uniform(55, 95)]
            d = np.linalg.norm(P - c, axis=1)
            r = (90 if dn else 45) * (1 - np.exp(-a / 0.25)) * (0.6 + 0.4 * st)
            shell = np.exp(-((d - r) / (9 if dn else 6)) ** 2) * (1 - a / D) ** 2
            col = _hsv(rng.random(), 0.85 if not dn else 0.6)
            out += shell[:, None] * col * (1.4 if dn else 1.0)
            if dn:
                out += 0.45 * np.exp(-a / 0.1)
    elif style == "pulse":
        if len(past):
            k = past[-1]
            a, tau = t - ev.t[k], 0.3 * period_at(ev, t)
            lvl = (0.15 + 0.85 * np.exp(-a / tau)) * (0.5 + 0.5 * ev.strength[k])
            out += lvl * _hsv(bar_hue + 0.03 * np.sin(6 * z))
            if ev.down[k]:
                out += 0.5 * np.exp(-a / 0.12)
    elif style == "sweep":
        if len(past):
            k = past[-1]
            ph = min(1.0, (t - ev.t[k]) / period_at(ev, t))
            band = np.exp(-((z - ph) / 0.08) ** 2)
            out += band[:, None] * _hsv(np.full(N, bar_hue))
            out += 0.1 * _hsv(np.full(N, bar_hue))
            if ev.down[k]:
                out += 0.35 * np.exp(-(t - ev.t[k]) / 0.12)
    elif style == "ticktock":
        # downbeat: whole tree + white flash, new bar colour; on-beat: half the tree (by angle), alternating
        # sides and rotating a quarter turn per bar; off-beat: a sparkle on the top two thirds in the opposite
        # colour, as bright as the song's off-beat groove
        phi = np.arctan2(P[:, 1], P[:, 0])
        nbar = np.count_nonzero(ev.down[past]) if len(past) else 0
        out += 0.04 * _hsv(np.full(N, bar_hue))
        if len(past):
            k = past[-1]
            a, Pd = t - ev.t[k], period_at(ev, t)
            if ev.down[k]:
                out += np.exp(-a / (0.4 * Pd)) * _hsv(np.full(N, bar_hue)) + 0.5 * np.exp(-a / 0.1)
            else:
                half = (np.cos(phi - nbar * np.pi / 2) * (1 if k % 2 else -1)) > 0
                out += (half * np.exp(-a / (0.3 * Pd)) * (0.5 + 0.5 * ev.strength[k]))[:, None] * _hsv(np.full(N, bar_hue))
        po = np.nonzero(ev.off_t <= t)[0]
        if len(po):
            k = po[-1]
            a = t - ev.off_t[k]
            rng = np.random.default_rng(int(ev.off_t[k] * 1000))
            mask = (rng.random(N) < 0.35) & (z > 0.33)
            out += (mask * ev.off_s[k] * np.exp(-a / 0.09))[:, None] * _hsv(np.full(N, (bar_hue + 0.5) % 1), 0.5)
    elif style == "wave":
        # calm: downbeat = a band in the bar's colour rising from the base through the lower two thirds;
        # every beat (downbeats too) = a small firework burst at a random bulb, in the bar's colour lightened
        # (burst_center: the same hash as the browser player). No off-beats: too flashy.
        nbar = np.count_nonzero(ev.down[past]) if len(past) else 0
        col = _hsv(XMAS_HUES[nbar % len(XMAS_HUES)], 0.9)
        Pd = period_at(ev, t)
        out += 0.05 * col
        dn = past[ev.down[past]] if len(past) else past
        if len(dn):
            a = t - ev.t[dn[-1]]
            if a < 1.6 * Pd:
                h = 0.7 * min(1.0, a / (1.1 * Pd))                    # wave front height (fraction of the tree)
                fade = (1 - a / (1.6 * Pd)) ** 1.5
                band = np.exp(-((z - h) / 0.09) ** 2) + 0.35 * (z < h)  # bright front + a glow left behind it
                out += (fade * band)[:, None] * col
        for k in past[-3:]:
            a = t - ev.t[k]
            if a < BURST_S:
                d = np.linalg.norm(P - P[burst_center(ev.t[k], N)], axis=1)
                r = 32 * (1 - np.exp(-a / 0.18)) * (0.6 + 0.4 * ev.strength[k])
                g = np.exp(-((d - r) / 6) ** 2) * (1 - a / BURST_S) ** 2 + np.exp(-(d / 8) ** 2) * np.exp(-a / 0.08)
                out += (1.5 * g)[:, None] * (0.6 * col + 0.4)
    return np.clip(out, 0, 1)


XMAS_HUES = [0.0, 0.33, 0.12, 0.58]  # red, green, gold, ice blue: one per bar
BURST_S = 0.9                         # wave style: a beat burst's life (s)


def burst_center(t, n):
    """Bulb index of a beat's burst: an integer hash of the beat time in ms (exact in JS doubles too)."""
    return ((int(round(t * 1000)) * 2654435761) % 2 ** 32) * n >> 32   # high bits: the low ones barely change


def view_angle(style, t):
    """Render view angle (rad) at time t: fixed for wave (matches the browser player), else a slow turn."""
    return 0.0 if style == "wave" else 0.25 * t


def draw_tree(P, rgb, W=360, H=480, angle=0.0, glow=True):
    """BGR uint8 image of the tree: orthographic view rotated by `angle` about z; far bulbs dimmer; additive glow."""
    import cv2
    ca, sa = np.cos(angle), np.sin(angle)
    x, y, z = P[:, 0] * ca - P[:, 1] * sa, P[:, 0] * sa + P[:, 1] * ca, P[:, 2]
    s = 0.86 * H / 110
    u, v = W / 2 + s * x, H - 0.06 * H - s * z
    img = np.zeros((H, W, 3), np.float32)
    img[:] = (0.07, 0.045, 0.035)
    cone = np.array([[W / 2, H - 0.06 * H - s * 108], [W / 2 + s * 38, H - 0.06 * H], [W / 2 - s * 38, H - 0.06 * H]], np.int32)
    cv2.fillConvexPoly(img, cone, (0.06, 0.11, 0.05), cv2.LINE_AA)
    depth = 0.55 + 0.45 * (y - y.min()) / (np.ptp(y) + 1e-9)    # +y toward the viewer
    lit = rgb[:, ::-1] * depth[:, None]                           # RGB -> BGR
    light = np.zeros_like(img)
    r = max(2, int(round(W / 150)))
    for k in np.argsort(depth):
        c = (0.16, 0.16, 0.16) + lit[k] * 0.84
        cv2.circle(img, (int(u[k]), int(v[k])), r, tuple(float(q) for q in c), -1, cv2.LINE_AA)
        if glow and lit[k].max() > 0.05:
            cv2.circle(light, (int(u[k]), int(v[k])), r + 1, tuple(float(q) for q in lit[k]), -1, cv2.LINE_AA)
    if glow:
        img += 2.2 * cv2.GaussianBlur(light, (0, 0), W / 60) + 0.8 * cv2.GaussianBlur(light, (0, 0), W / 18)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)
