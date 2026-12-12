# PC tools

The PC builds of the firmware need the FastLED source once: `pio pkg install -d Arduino/music_layered`.

**Preview.** `just preview` renders the playlist on the PC to `build/preview_playlist.mp4` (`just preview fire
10`: one pattern for 10 s; `just preview playlist 400`: the whole show; `--front-deg D`, `--orbit`).

**Live portal** (no board needed): `just live-portal up` (and `just live-portal down` to stop it; an optional
port follows, default 8767) serves a page on the tailnet where a phone's or laptop's microphone drives a
simulated tree in the browser. It runs the same beat pipeline in Python (`spikes/music_beat/live_server.py` and
`live.html`; the C++ is tested against it) and shows the beat confidence (contrast, regularity, strength) and
the mode (beats, calm, quiet, stopped), so you can try music, speech and silence, new patterns and new audio
processing before flashing. Its "layered" show is music_layered's own C++ draw loop, compiled for the PC
(`Arduino/music_layered/host/live_frames.cpp`, with a pattern-speed slider); the page draws the Python "wave"
show until that build is ready or if it fails. Record saves the microphone on the server
(`~/.local/share/xmas-lights/recordings`) and Play replays a recording or one of the sample songs through the
same pipeline. It needs madmom and soxr (`just setup` installs both) and a `tailscale cert` for https, which the
recipe fetches into the gitignored `spikes/music_beat/certs/` (on some machines `tailscale cert` needs `sudo` or
`sudo tailscale set --operator=$USER` once). Open the printed `https://<machine>.ts.net:8767/` URL and allow the
microphone.
