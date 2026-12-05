"""Speech robustness clips in music/: talk.wav (three audiobook readers with pauses, no music) and
<song>_talk.wav (that speech looped over the song at `TALK_DB` relative to the music's RMS: a person talking
near the mic). The beats' truth for a mix is the clean song's reference (beatlab.REF_OF)."""
import numpy as np, librosa, soundfile as sf
import beatlab as B

SR, TALK_DB = 22050, 0.0
rng = np.random.default_rng(0)
parts = []
for k in ("libri1", "libri2", "libri3"):
    parts += [librosa.load(librosa.ex(k), sr=SR)[0], np.zeros(int(rng.uniform(1.0, 3.0) * SR), np.float32)]
speech = np.concatenate(parts)
sf.write(f"{B.MUSIC}/talk.wav", speech / np.abs(speech).max() * 0.7, SR)
rms = lambda x: np.sqrt(np.mean(x[np.abs(x) > 1e-4] ** 2))
for song in ("vibeace", "nutcracker"):
    m = librosa.load(B.song_path(song), sr=SR)[0]
    s = np.resize(speech, len(m))
    mix = m + s * rms(m) / rms(s) * 10 ** (TALK_DB / 20)
    sf.write(f"{B.MUSIC}/{song}_talk.wav", mix / np.abs(mix).max() * 0.9, SR)
    print(song, "mixed", round(len(m) / SR, 1), "s")
