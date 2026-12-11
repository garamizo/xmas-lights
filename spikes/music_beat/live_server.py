"""Live portal: the browser's microphone drives the simulated tree in real time.

The page (live.html) captures the mic with an AudioWorklet and POSTs ~50 ms float32 chunks here; each
session runs the madmom-lite pipeline the firmware ports (spec docs/superpowers/specs/2026-12-05-music-3d-design.md):
DC high-pass -> level meter / silence gate / AGC -> 1024-sample frames every 220 samples (22 kHz; other
browser rates are resampled) -> numpy front end
(madmom filterbank tables from model_data.h) -> madmom's int8 beat network, stepped frame by frame ->
madmom's online DBN -> causal downbeat vote. The reply carries the beats found in that chunk (time since the
session's first sample, downbeat flag, beat period) and the level/gain/gate; the page draws the wave show.
Sample songs: GET /recordings also lists the spike's songs (song: true; spikes/music_beat/music, gitignored: the
main checkout's copy when this checkout has none), served at GET /songs/<name>; the page plays them like recordings.
Recordings: POST /record?sid=..&on=1 saves the session's audio as it arrives (16-bit WAV at the browser's rate) in
RECORDINGS until on=0; GET /recordings lists them, GET /recordings/<name> serves one; the page plays one back
through the same pipeline (a session fed from the file instead of the mic), for repeatable tests.
The page's "layered" show instead draws music_layered's firmware: GET /frame runs its draw loop (live_frames, the
sketch's own C++ on the PC: playlist at a speed, explosions, song changes) on this session's beats and status.

Browsers only open the mic on https (or localhost), so it serves TLS with a tailnet certificate:
  tailscale cert --cert-file C --key-file K <machine>.ts.net
  python live_server.py --cert C --key K --host <tailscale-ip> --port 8767   ->  https://<machine>.ts.net:8767/
Needs madmom and soxr (the project's .env). `just live-portal up|down` does all of the above. Not the firmware; the
firmware's C++ is tested against this `Session` (spec test 11, `music.portal_traces`).
"""
import argparse, json, math, os, ssl, subprocess, sys, threading, time, traceback, uuid, wave
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

import numpy as np
from scipy.signal import lfilter

from xmas_lights import firmware_host, music

HERE = os.path.dirname(os.path.abspath(__file__))
HEADER = os.path.join(music.ROOT, "Arduino", "music_layered", "model_data.h")
SR, HOP, FRAME = music.SR, music.HOP, music.FRAME
TABLES = music.parse_header(HEADER)


def _filterbank():
    fb = np.zeros((music.NBINS, music.NBANDS), np.float32)
    off = 0
    for b in range(music.NBANDS_LIVE):  # the network's inputs NBANDS_LIVE.. stay 0
        s, n = int(TABLES["fb_start"][b]), int(TABLES["fb_len"][b])
        fb[s:s + n, b] = TABLES["fb_w"][off:off + n]
        off += n
    return fb


FB = _filterbank()
WINDOW = np.hanning(FRAME).astype(np.float32)
PC = np.asarray(TABLES["chroma_pc"], int)
PC_MASK = PC >= 0
BASS_BANDS = int(TABLES["bass_bands"])


class Downbeat:
    """The spec's causal downbeat vote (section "Downbeat", plan-level decisions)."""

    def __init__(self):
        self.beats = 0
        self.frames = []            # frame index of every beat so far (only the last 3 are used)
        self.bass = deque(maxlen=400)  # (frame, bass onset)
        self.seg_sum = np.zeros(12)
        self.seg_n = 0
        self.prev_seg = None        # chroma mean over [f_{j-2}, f_{j-1})
        self.cur_seg = None         # chroma mean over [f_{j-1}, f_j)
        self.bass_ref = 1e-6
        self.acc = {3: np.zeros(3), 4: np.zeros(4)}
        self.meter = 4

    def on_frame(self, frame, feat, mag):
        self.bass.append((frame, float(feat[music.NBANDS:music.NBANDS + BASS_BANDS].sum())))
        e = np.bincount(PC[PC_MASK], weights=mag[PC_MASK].astype(np.float64) ** 2, minlength=12)
        s = e.sum()
        return e / s if s > 0 else np.zeros(12)

    def add_chroma(self, ch):
        self.seg_sum += ch
        self.seg_n += 1

    def on_beat(self, frame):
        """Call before add_chroma() of the beat's own frame. Returns True for a downbeat."""
        if self.beats >= 1:  # close the segment [f_{j-1}, f_j)
            self.prev_seg, self.cur_seg = self.cur_seg, self.seg_sum / max(self.seg_n, 1)
        self.seg_sum, self.seg_n = np.zeros(12), 0
        j = self.beats
        prev_f = self.frames[-1] if self.frames else None  # f_{j-1}
        self.frames = (self.frames + [frame])[-3:]
        if j >= 2 and self.prev_seg is not None:
            a, b = self.prev_seg, self.cur_seg
            chg = 1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
            bass = sum(v for fr, v in self.bass if prev_f - 3 <= fr <= prev_f + 2)
            self.bass_ref = max(self.bass_ref * 0.995, bass, 1e-6)
            v = 0.5 * bass / self.bass_ref + 4.0 * chg
            for m in (3, 4):
                self.acc[m] *= 0.85 ** (1 / m)
                self.acc[m][(j - 1) % m] += v
        if j >= 8:
            con = {m: (self.acc[m].max() - self.acc[m].mean()) / (self.acc[m].mean() + 1e-9) for m in (3, 4)}
            self.meter = 3 if con[3] > 1.25 * con[4] else 4
        self.beats += 1
        return j >= 4 and j % self.meter == int(np.argmax(self.acc[self.meter]))


# madmom beat network (BEATS_LSTM index) a portal session runs unless the page picks another (0..7): the
# firmware's (music.MODEL_NET, in model_data.h), as Session() by default (the firmware's C++ is tested against
# Session's traces, music.portal_traces).
DEFAULT_NET = music.MODEL_NET


class Session:
    def __init__(self, rate, net=DEFAULT_NET):
        self.rate = rate
        self.net_index = net
        self.contrast_min = CONTRAST_MIN_OF_NET.get(net, CONTRAST_MIN)
        from madmom.features.beats import DBNBeatTrackingProcessor
        _, self.net, _, _ = music._madmom_lite(net)
        self.net.reset()
        self.dbn = DBNBeatTrackingProcessor(fps=100, online=True)
        self.first = True
        self.rs = None
        if int(rate) != SR:
            import soxr
            self.rs = soxr.ResampleStream(int(rate), SR, 1, dtype="float32")
        a = math.exp(-2 * math.pi * 10 / SR)  # one-pole DC high-pass ~10 Hz
        self.dc_b, self.dc_a, self.dc_z = [a, -a], [1, -a], np.zeros(1)
        self.pending = np.zeros(0, np.float32)
        self.ring = np.zeros(FRAME, np.float32)
        self.prev_spec = None
        self.frame = 0
        self.ms = deque(maxlen=25)  # hop mean squares, 250 ms
        self.gain_db = 0.0
        self.level = -120.0
        self.ref = -120.0           # peak hold of the 100 ms level (dB), for the sudden-stop gate
        self.stopped = False        # music suddenly stopped: no bursts, the page fades to calm fast
        self.nstops = self.below = self.stop_frame = 0
        self.ended = False
        self.gate = False
        self.prev_beat_s = None
        self.to_score = None        # (beat frame, previous beat frame): scored LOOK_AHEAD frames after the beat
        self.act = 0.0
        self.acts = []              # activations of the current chunk, for the page's trace
        self.chunks = self.samples = self.nbeats = 0
        self.hist = deque(maxlen=600)  # (frame, activation): 6 s for the beat confidence
        self.contrast = self.periodicity = 0.0  # EMAs over beats (alpha 0.25)
        self.conf_beats = 0         # consecutive confident beats (leaving calm needs 2)
        self.low_beats = 0          # consecutive unsure beats (going calm needs CALM_AFTER)
        self.strength = 0.0         # beat strength 0..1 from the confidence: scales the bursts and the band
        self.calm = True            # low beat confidence: the page shows the calm pattern
        self.down = Downbeat()
        self.lock = threading.Lock()
        self.seen = time.time()
        # music_layered's draw loop (live_frames), started by the first /frame. Its clock is this session's audio
        # time plus clock_off (beats are dated on it too), carried on by the wall clock between chunks; after a
        # delivery gap clock_off grows so the audio clock resumes where the frames are (sync_clock)
        self.rec = None             # (wave writer, file name) while recording
        self.rec_file = None
        self.layered = None
        self.wall0 = time.monotonic()
        self.audio_wall = None      # wall time of the last chunk
        self.clock_off = 0.0        # s added to the audio time on the show's clock
        self.frame_wall = None      # wall time of the last /frame: beats go to live_frames only while it is pulled
        self.frame_us = 0           # the last frame's time: frames never go back

    def sync_clock(self):
        """A chunk arrived (call after counting its samples): from now on the show's clock is the audio time +
        clock_off, never behind the last frame (a gap ran the frames on the wall clock; without this the show
        would freeze until the audio time caught up)."""
        self.audio_wall = time.monotonic()
        self.clock_off = max(self.clock_off, self.frame_us / 1e6 - self.samples / self.rate)

    def layered_beats(self, events):
        # not while the page shows the wave (no frames pulled): they would queue up and fire at once later
        if self.layered is None or self.frame_wall is None or time.monotonic() - self.frame_wall > 1.0:
            return
        try:
            for e in events:
                t = e['t'] + self.clock_off
                self.layered.stdin.write(f"b {int(t * 1e6)} {int(e['down'])} {e['period']} {e['s']}\n".encode())
        except OSError:  # it died: the next /frame reports it and starts a new one
            pass

    def layered_frame(self, speed):
        """One frame of music_layered at the session's now: (NUM_LEDS x 3 bytes, "<pattern> <incoming> <held> <music>")."""
        if self.layered is None:
            self.layered = subprocess.Popen([str(LIVE_FRAMES), f"seed={int.from_bytes(os.urandom(2), 'little')}"],
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        now = time.monotonic()
        self.frame_wall = now
        if self.audio_wall is None:
            t = now - self.wall0
        else:
            t = self.samples / self.rate + self.clock_off + (now - self.audio_wall)
        self.frame_us = max(self.frame_us, int(t * 1e6))
        live = self.audio_wall is not None and now - self.audio_wall < 0.3
        flags = self.gate | self.calm << 1 | self.stopped << 2 | live << 3
        try:
            self.layered.stdin.write(f"f {self.frame_us} {flags} {self.level:.1f} {speed}\n".encode())
            self.layered.stdin.flush()
        except OSError:
            pass  # it died: the read below comes back short
        rgb = self.layered.stdout.read(3 * N_BULBS)
        info = self.layered.stdout.readline().decode().strip()
        if len(rgb) != 3 * N_BULBS or not info:
            self.layered.kill()  # only the process: the session (and a recording) goes on
            code = self.layered.wait()
            self.layered = None  # the next frame starts a new one
            raise RuntimeError(f"live_frames exited (code {code})")
        return rgb, info

    def record(self, on):
        """Start (on) or end the recording of this session's audio; returns the file name while recording, else
        None. A recording that got no audio is deleted when it ends."""
        if on and self.rec is None:
            os.makedirs(RECORDINGS, exist_ok=True)
            stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
            for k in range(100):  # another session (or checkout) may record in the same second: never overwrite
                name = stamp + (f"_{k}" if k else "") + ".wav"
                try:
                    f = open(os.path.join(RECORDINGS, name), "xb")
                    break
                except FileExistsError:
                    continue
            else:
                raise RuntimeError(f"no free recording name for {stamp}")
            w = wave.open(f, "wb")  # closing the writer leaves f open
            self.rec_file = f
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(int(round(self.rate)))
            self.rec = (w, name)
        elif not on and self.rec is not None:
            w, name = self.rec
            empty = w.getnframes() == 0
            w.close()
            self.rec_file.close()
            self.rec = self.rec_file = None
            if empty:  # no audio arrived: nothing to play back
                os.remove(os.path.join(RECORDINGS, name))
            return None
        return self.rec[1] if self.rec else None

    def close(self):
        self.record(False)
        if self.layered is not None:
            self.layered.kill()
            self.layered.wait()
            self.layered = None

    def push(self, x):
        if self.rs is not None:
            x = self.rs.resample_chunk(x)
        x, self.dc_z = lfilter(self.dc_b, self.dc_a, x.astype(np.float64), zi=self.dc_z)
        self.pending = np.concatenate([self.pending, x.astype(np.float32)])
        events = []
        while len(self.pending) >= HOP:
            hop, self.pending = self.pending[:HOP], self.pending[HOP:]
            ev = self._hop(hop)
            if ev:
                events.append(ev)
        return events

    def _hop(self, hop):
        self.ms.append(float(np.mean(hop.astype(np.float64) ** 2)))
        rms = math.sqrt(sum(self.ms) / len(self.ms))
        self.level = 20 * math.log10(max(rms, 1e-6))
        self.gate = self.level >= -60.0
        # sudden stop: the 100 ms level falls STOP_DROP_DB below a peak hold of the level that decays
        # STOP_DECAY_DB per second (slow fades and the gaps between notes never get that far below it)
        fast = 10 * math.log10(max(sum(list(self.ms)[-10:]) / min(10, len(self.ms)), 1e-12))
        ended = self.stopped and self.frame - self.stop_frame > STOP_END_S * 100
        if not self.stopped or ended:  # held during a break, so steady room noise cannot release it
            self.ref = max(fast, self.ref - STOP_DECAY_DB * HOP / SR)
        self.below = self.below + 1 if fast < self.ref - STOP_DROP_DB else 0
        if not self.stopped and self.below > STOP_HOLD and self.ref > -60:
            self.stopped, self.stop_frame, self.nstops = True, self.frame, self.nstops + 1
        elif self.stopped and fast > self.ref - STOP_RELEASE_DB:
            self.stopped = False  # a break in the music: the show comes straight back, confidence untouched
        self.ended = self.stopped and self.frame - self.stop_frame > STOP_END_S * 100
        if self.ended:
            self.calm, self.conf_beats = True, 0  # stopped for good: back to the beats only after sure beats
        if self.gate:  # AGC (plan-level decisions)
            want = min(40.0, max(-20.0, -20.0 - self.level))
            tau = 0.3 if self.level + self.gain_db > -14 else 3.0
            self.gain_db += (want - self.gain_db) * (1 - math.exp(-0.01 / tau))
        g = 10 ** (self.gain_db / 20)
        self.ring = np.concatenate([self.ring[HOP:], hop * g])
        mag = np.abs(np.fft.rfft(self.ring * WINDOW))[:music.NBINS].astype(np.float32)
        spec = np.log10(1 + mag @ FB)
        diff = np.zeros_like(spec) if self.prev_spec is None else np.maximum(spec - self.prev_spec, 0)
        self.prev_spec = spec
        feat = np.concatenate([spec, diff]).astype(np.float32)
        act = float(np.asarray(self.net.process(feat[None, :], reset=False)).ravel()[0])
        self.act = act
        self.acts.append(round(act, 3))
        self.hist.append((self.frame, act))
        f = self.frame
        self.frame += 1
        ch = self.down.on_frame(f, feat, mag)
        beat = len(self.dbn.process_online(np.array([act], np.float32), reset=self.first)) > 0
        self.first = False
        out = None
        if beat:
            if self.prev_beat_s is not None:
                self.to_score = (f, int(round(self.prev_beat_s * 100)))
            down = self.down.on_beat(f)
            t_beat = f / 100
            period = t_beat - self.prev_beat_s if self.prev_beat_s is not None else 0.5
            self.prev_beat_s = t_beat
            self.nbeats += 1
            if self.gate and not self.stopped:  # silence gate and stop gate: only suppress emitting
                out = dict(t=(f + 1) * HOP / SR, down=bool(down), period=round(period, 4), s=round(self.strength, 2))
        self.down.add_chroma(ch)
        if self.to_score and f >= self.to_score[0] + LOOK_AHEAD:
            if not self.stopped or self.ended:  # beats in a break are not scored: it must not lower the confidence
                self._confidence(*self.to_score)
            self.to_score = None
        if self.prev_beat_s is not None and f / 100 - self.prev_beat_s > BEATS_STOP_S:  # beats stopped
            self.calm, self.conf_beats = True, 0
        return out

    def _confidence(self, f, f0):
        """Beat confidence of the beat fired at frame f (previous beat f0), scored LOOK_AHEAD frames later because
        the activation peak often arrives 0-3 frames after the fired beat: contrast = activation peak within
        +-LOOK_AHEAD frames of the beat minus the median between the two beats; periodicity = normalised
        autocorrelation of the last 5 s of activation at the beat period. Both as EMAs over beats. Calm while both are low (speech: contrast ~0.2, periodicity < 0.3;
        music with drums: contrast >= 0.35 or periodicity >= 0.5)."""
        a = np.array([v for _, v in self.hist])
        fr = np.array([k for k, _ in self.hist])
        if len(a) < 20:
            return
        pk = a[(fr >= f - LOOK_AHEAD) & (fr <= f + LOOK_AHEAD)].max()
        mid_m = (fr > f0 + 3) & (fr < f - 3)
        mid = float(np.median(a[mid_m])) if mid_m.any() else pk
        lag = f - f0
        w = a[fr > fr[-1] - PERIODICITY_FRAMES]
        r = 0.0
        if 10 < lag and len(w) > lag + 50:
            w = w - w.mean()
            r = float(w[lag:] @ w[:-lag] / (np.sqrt((w[lag:] ** 2).sum() * (w[:-lag] ** 2).sum()) + 1e-9))
        self.contrast = 0.75 * self.contrast + 0.25 * (pk - mid)
        self.periodicity = 0.75 * self.periodicity + 0.25 * r
        # strength: 0 for speech (contrast ~0.19, regularity ~0.1), ~0.4-0.5 at the thresholds, 1 for clear beats
        # (contrast 0.55 or regularity 0.6)
        self.strength = float(np.clip(max((self.contrast - 0.15) / 0.40, (self.periodicity - 0.10) / 0.50), 0, 1))
        low = self.contrast < self.contrast_min and self.periodicity < PERIODICITY_MIN
        self.conf_beats = 0 if low else self.conf_beats + 1
        self.low_beats = self.low_beats + 1 if low else 0
        if self.low_beats >= CALM_AFTER:       # slow to lose confidence: ~4 s of unsure beats
            self.calm = True
        elif self.conf_beats >= CALM_LEAVE:    # quick to regain it
            self.calm = False


# beat confidence -> calm pattern (tuned on the spike's clips; see _confidence)
# Contrast 0.45 for network 7 (the firmware's): it gives speech more beat contrast (up to 0.36 on talk.wav;
# network 0: 0.27) and at 0.30 flashed on speech alone. Replaying its confidence inputs on the spike tracks, a
# busy mic recording and talk.wav, 0.45 keeps speech dark with margin; music coverage 0.79 (0.82 at 0.30;
# network 0 at 0.30: 0.69). Network 0 keeps its 0.30; the other thresholds are shared.
CONTRAST_MIN, PERIODICITY_MIN = 0.45, 0.35
CONTRAST_MIN_OF_NET = {0: 0.30}
CALM_AFTER, CALM_LEAVE = 8, 2      # unsure beats in a row to go calm; sure beats in a row to leave it
BEATS_STOP_S = 4.0                 # no beat for this long: calm
# sudden-stop gate (see _hop): 100 ms level STOP_DROP_DB below its peak hold (decaying STOP_DECAY_DB/s) for more
# than STOP_HOLD hops (1 s: breaks in a song do not count); released when within STOP_RELEASE_DB of it (the hold is frozen during the stop); longer
# than STOP_END_S = the music ended: calm, and the hold decays again
STOP_DROP_DB, STOP_RELEASE_DB, STOP_DECAY_DB, STOP_HOLD, STOP_END_S = 18.0, 6.0, 3.0, 100, 2.0
PERIODICITY_FRAMES = 500           # autocorrelation window (5 s)
LOOK_AHEAD = 3                     # contrast window +-30 ms around the fired beat; scored 30 ms after it

SESSIONS = {}
SLOCK = threading.Lock()
LIVE_FRAMES = None  # built in the background by main(); /frame answers 503 until then (the page draws the wave)
LIVE_FRAMES_STATE = "still building"


def _build_live_frames():
    global LIVE_FRAMES, LIVE_FRAMES_STATE
    try:
        LIVE_FRAMES = firmware_host.build_layered_live()
        print("layered show ready", flush=True)
    except Exception as e:  # e.g. no FastLED source yet: the wave show still works
        LIVE_FRAMES_STATE = (f"building music_layered's live_frames failed ({type(e).__name__}: {e}); "
                             "`pio pkg install -d Arduino/music_layered` installs the FastLED source")
        print(f"live portal: {LIVE_FRAMES_STATE}", flush=True)
def _songs_dir():
    """The spike's sample songs (gitignored, so only in the main checkout): here, else the main checkout's copy."""
    here = os.path.join(HERE, "music")
    if os.path.isdir(here):
        return here
    try:
        common = subprocess.run(["git", "-C", HERE, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    main = os.path.join(os.path.dirname(common), "spikes", "music_beat", "music")
    return main if os.path.isdir(main) else None


SONGS = _songs_dir()
AUDIO_TYPES = {".wav": "audio/wav", ".ogg": "audio/ogg", ".mp3": "audio/mpeg", ".flac": "audio/flac"}
_song_seconds = {}  # name -> duration (ffprobe, once)


def _duration(path):
    if path not in _song_seconds:
        try:  # no ffprobe: 0 s (the list must not fail)
            r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                               capture_output=True, text=True)
            _song_seconds[path] = round(float(r.stdout.strip()), 1)
        except (OSError, ValueError):
            _song_seconds[path] = 0.0
    return _song_seconds[path]


RECORDINGS = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "xmas-lights",
                          "recordings")  # outside the repo: shared by every checkout, kept when a worktree goes
N_BULBS = len(music.coordinates())


def _reap():
    while True:
        time.sleep(30)
        with SLOCK:
            for k in [k for k, s in SESSIONS.items() if time.time() - s.seen > 120]:
                s = SESSIONS.pop(k)
                with s.lock:
                    s.close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json", headers=()):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        for k, v in headers:
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _guard(self, fn):
        """Run a handler; on an exception log the traceback and answer 500 with the reason (the page shows it),
        instead of dropping the connection (which the browser only reports as "Failed to fetch")."""
        try:
            fn()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            traceback.print_exc()
            try:
                self._send(500, {"error": f"{type(e).__name__}: {e}"})
            except OSError:
                pass

    def do_GET(self):
        self._guard(self._get)

    def do_POST(self):
        self._guard(self._post)

    def _get(self):
        path = self.path.split("?")[0]
        if path in ("/", "/live.html"):
            self._send(200, open(os.path.join(HERE, "live.html"), "rb").read(), "text/html; charset=utf-8")
        elif path == "/data":
            P = music.coordinates()
            self._send(200, dict(bulbs=P.astype(int).tolist(), xmas_hues=[0.0, 0.33, 0.12, 0.58]))
        elif path == "/recordings":
            names = sorted((n for n in os.listdir(RECORDINGS) if n.endswith(".wav")), reverse=True) \
                if os.path.isdir(RECORDINGS) else []
            out = []
            for n in names:
                try:
                    with wave.open(os.path.join(RECORDINGS, n)) as w:
                        out.append(dict(name=n, seconds=round(w.getnframes() / w.getframerate(), 1)))
                except (wave.Error, EOFError):
                    pass  # one being written (header not final) or broken
            songs = sorted(n for n in os.listdir(SONGS) if os.path.splitext(n)[1] in AUDIO_TYPES) if SONGS else []
            out += [dict(name=n, seconds=_duration(os.path.join(SONGS, n)), song=True) for n in songs]
            self._send(200, out)
        elif path.startswith("/songs/"):
            name = unquote(path[len("/songs/"):])  # the page encodes it; matched against the folder below
            if not SONGS or name not in os.listdir(SONGS) or os.path.splitext(name)[1] not in AUDIO_TYPES:  # never a path
                return self._send(404, {"error": "no such song"})
            self._send(200, open(os.path.join(SONGS, name), "rb").read(), AUDIO_TYPES[os.path.splitext(name)[1]])
        elif path.startswith("/recordings/"):
            name = unquote(path[len("/recordings/"):])
            if name not in (os.listdir(RECORDINGS) if os.path.isdir(RECORDINGS) else []):  # never a path
                return self._send(404, {"error": "no such recording"})
            self._send(200, open(os.path.join(RECORDINGS, name), "rb").read(), "audio/wav")
        elif path == "/frame":
            from urllib.parse import parse_qs, urlparse
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            s = SESSIONS.get(q.get("sid", ""))
            if s is None:
                return self._send(410, {"error": "session expired"})
            if LIVE_FRAMES is None:
                return self._send(503, {"error": f"the layered show is not available: {LIVE_FRAMES_STATE}"})
            speed = min(400, max(1, int(q.get("speed", 100))))
            with s.lock:
                s.seen = time.time()
                rgb, info = s.layered_frame(speed)
            self._send(200, rgb, "application/octet-stream", [("X-Show", info)])
        else:
            self._send(404, {"error": "not found"})

    def _post(self):
        from urllib.parse import parse_qs, urlparse
        q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path.startswith("/start"):
            sid = uuid.uuid4().hex
            with SLOCK:
                net = int(q.get("net", DEFAULT_NET))
                if not 0 <= net <= 7:
                    return self._send(400, {"error": f"net must be 0..7, got {net}"})
                SESSIONS[sid] = Session(float(q.get("rate", SR)), net)
            print(f"[{sid[:6]}] new session, network {net}, browser rate {q.get('rate')} Hz, agent {self.headers.get('User-Agent', '')[:60]}",
                  flush=True)
            return self._send(200, dict(sid=sid, net=net))
        if self.path.startswith("/stop"):  # the page stopped: end the session (and its recording) now
            with SLOCK:
                s = SESSIONS.pop(q.get("sid", ""), None)
            if s is not None:
                with s.lock:
                    s.close()
                print(f"[{q.get('sid', '')[:6]}] session ended by the page", flush=True)
            return self._send(200, {})
        if self.path.startswith("/record"):
            s = SESSIONS.get(q.get("sid", ""))
            if s is None:
                return self._send(410, {"error": "session expired"})
            with s.lock:
                name = s.record(q.get("on") == "1")
            print(f"[{q.get('sid', '')[:6]}] recording {'to ' + name if name else 'ended'}", flush=True)
            return self._send(200, dict(name=name))
        if self.path.startswith("/audio"):
            s = SESSIONS.get(q.get("sid", ""))
            if s is None:
                return self._send(410, {"error": "session expired"})
            x = np.frombuffer(body, "<f4")
            with s.lock:
                s.seen = time.time()
                s.chunks += 1
                s.samples += len(x)
                s.sync_clock()
                peak = float(np.abs(x).max()) if len(x) else 0.0
                t0 = time.perf_counter()
                s.acts = []
                ev = s.push(x)
                if s.rec:
                    s.rec[0].writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
                s.layered_beats(ev)
                ms = (time.perf_counter() - t0) * 1000
                if s.chunks % 100 == 1:  # every ~5 s: what this session is receiving
                    print(f"[{q.get('sid', '')[:6]}] chunk {s.chunks} ({len(x)} samples, {s.samples / s.rate:.0f} s) "
                          f"peak {20 * math.log10(max(peak, 1e-9)):.0f} dBFS level {s.level:.0f} gain {s.gain_db:+.0f} "
                          f"gate {s.gate} beats {s.nbeats} calm {s.calm} contrast {s.contrast:.2f} periodicity {s.periodicity:.2f}",
                          flush=True)
                return self._send(200, dict(events=ev, level=round(s.level, 1), gain=round(s.gain_db, 1),
                                            gate=s.gate, acts=s.acts, proc_ms=round(ms, 1), meter=s.down.meter,
                                            peak=round(20 * math.log10(max(peak, 1e-9)), 1), calm=s.calm,
                                            contrast=round(s.contrast, 2), periodicity=round(s.periodicity, 2),
                                            stopped=s.stopped, ended=s.ended, low_beats=s.low_beats, strength=round(s.strength, 2), conf_beats=s.conf_beats,
                                            th=[s.contrast_min, PERIODICITY_MIN, CALM_AFTER, CALM_LEAVE]))
        self._send(404, {"error": "not found"})


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--cert")
    ap.add_argument("--key")
    a = ap.parse_args()
    try:  # fail at startup with the reason, not on the first browser request
        import madmom, soxr  # noqa: F401
    except ImportError as e:
        sys.exit(f"live portal: missing Python package '{e.name}': run `just setup` (it installs madmom and soxr).")
    try:
        Session(48000.0)
    except Exception as e:
        traceback.print_exc()
        sys.exit(f"live portal: building a tracker session failed: {type(e).__name__}: {e}")
    threading.Thread(target=_build_live_frames, daemon=True).start()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    if a.cert:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(a.cert, a.key)
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    threading.Thread(target=_reap, daemon=True).start()
    print(f"serving on {'https' if a.cert else 'http'}://{a.host}:{a.port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
