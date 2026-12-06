"""The live portal server (spikes/music_beat/live_server.py): recordings, file serving, the layered show's clock
and session ends. Needs madmom (a Session builds the tracker)."""
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("madmom")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spikes" / "music_beat"))
try:
    import live_server
finally:
    sys.path.pop(0)


@pytest.fixture
def recordings(tmp_path, monkeypatch):
    d = tmp_path / "recordings"
    monkeypatch.setattr(live_server, "RECORDINGS", str(d))
    return d


def test_recordings_started_in_the_same_second_never_overwrite(recordings, monkeypatch):
    monkeypatch.setattr(live_server.time, "strftime", lambda fmt: "2026-12-06_12-00-00")
    a, b = live_server.Session(22000.0), live_server.Session(22000.0)
    na, nb = a.record(True), b.record(True)
    assert na != nb
    for s, v in ((a, 1000), (b, -1000)):
        s.rec[0].writeframes(np.full(220, v, "<i2").tobytes())
        s.record(False)
    import wave
    for n, v in ((na, 1000), (nb, -1000)):
        with wave.open(str(recordings / n)) as w:
            assert np.frombuffer(w.readframes(w.getnframes()), "<i2").tolist() == [v] * 220


def test_an_empty_recording_is_deleted(recordings):
    s = live_server.Session(22000.0)
    name = s.record(True)
    assert (recordings / name).exists()
    s.record(False)
    assert not (recordings / name).exists()


def test_show_clock_resumes_where_the_frames_are_after_an_audio_gap():
    """Frames run on the wall clock during a gap; when chunks come back, the audio time (behind by the gap) plus
    clock_off must not fall behind the last frame, or the show freezes for as long as the gap was."""
    s = live_server.Session(22000.0)
    s.samples = 22000 * 10   # 10 s of audio arrived
    s.frame_us = 25_000_000  # but frames already showed 25 s (a 15 s gap)
    s.sync_clock()
    assert s.clock_off == pytest.approx(15.0)
    s.frame_us = 25_000_000
    s.samples += 22000       # 1 s more audio: the clock moves on from the frames' time
    s.sync_clock()
    assert s.samples / s.rate + s.clock_off == pytest.approx(26.0)
    assert s.clock_off == pytest.approx(15.0)


@pytest.fixture
def server(tmp_path, monkeypatch, recordings):
    songs = tmp_path / "songs"
    songs.mkdir()
    (songs / "a song.wav").write_bytes(b"RIFF-song")
    (songs / "notes.txt").write_bytes(b"not audio")
    monkeypatch.setattr(live_server, "SONGS", str(songs))
    monkeypatch.setattr(live_server, "LIVE_FRAMES", None)
    monkeypatch.setattr(live_server, "LIVE_FRAMES_STATE", "still building")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), live_server.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    live_server.SESSIONS.clear()


def _get(url, method="GET"):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method=method)) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_songs_are_served_by_their_encoded_names_and_never_as_paths(server):
    assert _get(f"{server}/songs/a%20song.wav") == (200, b"RIFF-song")
    assert _get(f"{server}/songs/notes.txt")[0] == 404                 # not an audio file
    assert _get(f"{server}/songs/..%2Flive_server.py")[0] == 404       # an encoded path
    assert _get(f"{server}/recordings/..%2F..%2Fetc%2Fpasswd")[0] == 404


def test_frame_answers_503_until_the_layered_show_is_built_and_stop_ends_the_session(server):
    code, body = _get(f"{server}/start?rate=22000", "POST")
    sid = json.loads(body)["sid"]
    code, body = _get(f"{server}/frame?sid={sid}&speed=50")
    assert code == 503 and "still building" in json.loads(body)["error"]
    assert _get(f"{server}/stop?sid={sid}", "POST")[0] == 200
    assert sid not in live_server.SESSIONS
    assert _get(f"{server}/frame?sid={sid}")[0] == 410
