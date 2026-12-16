# The tree firmware (music_layered)

`just lights-music-layered /dev/ttyUSB0 [-D flags]` flashes `Arduino/music_layered`. It needs the calibrated
`coordinates.h` and `Arduino/common/credentials.h`.

- A warm glow plus a playlist of layered 3D patterns, crossfading every 30 s while the room is quiet.
- With music, the tree's microphone feeds a beat tracker on the board: beats burst out of the pattern as
  explosions, the pattern holds while a song plays and changes between songs (a gap in the music, a tempo jump,
  or 4 minutes at most).
- Alexa (Sinric Pro) turns it on and off and sets the brightness (Alexa's 100 % = `-DLED_BRIGHTNESS`, default
  64). The ESP32 remembers power in non-volatile storage (NVS). Brightness still comes from Sinric Pro.
  The tree stays dark at boot until a power request arrives, 5 s pass after connecting, or it spends 60 s
  offline. It then ramps up over 3 s only if on. Without a saved value, the timeout defaults to on.
- For the first 5 s of every Sinric connection, including after a restart, OFF takes priority. A brightness
  update sets only the level. If the tree is off, the board ignores ON during this interval because a
  replayed ON looks identical to a live command. Repeat a genuine ON after the 5 s have passed.
- `http://<board ip>/` (the address is printed at boot) is a read-only monitor: microphone level, tracker meters
  (activation trace, beat confidence, tempo), the show and the board's numbers; two viewers at once (a third is
  refused). `/log` lists the last 16 boots (reset reason, how far each got, uptime).
- The front of the tree (where the flat patterns face) is the side where bulb 0 is, turned by `FRONT_DEG`
  degrees (`music_layered.ino`, default 0, or `-DFRONT_DEG=N`).

`just pio` lists every flag; the ones most likely needed: `-DLED_PIN=N`, `-DLED_BRIGHTNESS=N`,
`-DMIC_SLOT_RIGHT` (if the microphone level stays near -120 dBFS with the mic wired, or L/R is tied to 3.3 V),
`-DMIC_GAIN_DB=N` (a fixed gain instead of the automatic one), `-DSILENCE_DBFS=N` (no beats below this level,
default -60), `-DMIN_BURST_STRENGTH=X` (weaker beats draw no explosion), `-DPATTERN_SPEED=N` (percent, default
50). Board checks: [music_layered_board_test.md](music_layered_board_test.md).

It uses the `min_spiffs` partition table (1.875 MB app slots), so flashing it repartitions the board. Flash runs
at 80 MHz in DIO mode, since the tracker reads its tables from flash every hop.

**Beat tracking** is "madmom lite": one of [madmom](https://github.com/CPJKU/madmom)'s online beat networks
(network 7 of `beats_lstm`, weights rounded to 8 bits) and its online DBN beat tracker, ported to C++
(`Arduino/music_layered/beat_tracker.cpp`) at 22 kHz; host tests compare every stage with madmom.

**Licence:** madmom's models are CC BY-NC-SA 4.0. The weights and tables in `Arduino/music_layered/model_data.h`
derive from them, so this firmware may be used, shared and adapted for non-commercial purposes only, with
attribution (madmom, CPJKU) and under the same licence.

**Regenerating the tables** (only after changing the exporter). madmom installs from git only, pinned to the
commit recorded in `model_data.h` (`music.MADMOM_COMMIT`); `just setup` installs it. By hand:

```
.env/bin/pip install cython setuptools numpy
.env/bin/pip install --no-build-isolation \
  "madmom @ git+https://github.com/CPJKU/madmom@27f032e8947204902c675e5e341a3faf5dc86dae"
.env/bin/xmas-music-export --header Arduino/music_layered/model_data.h --golden tests/data/music_golden.npz
```

`--golden` also runs the spike's reference code in `spikes/music_beat/` (the live portal and `beatlab.py`). The
output is deterministic: `test_regenerates_byte_for_byte` (skipped without madmom at the pinned commit) checks
it.

## Board telemetry

`music_layered` sends a status line every 10 s (WiFi signal, free memory, frame rate, Alexa state, pattern,
microphone) and an event line whenever something happens (boot and its reset reason, the dark-boot decision,
Alexa commands, Sinric and WiFi connects and drops, microphone init failures and restarts, music, pattern
changes) over UDP to the home PC. A relay there dates them and appends them to
`~/.local/share/xmas-lights/board-log/status.txt` and `events.txt`, with its own `relay silent` / `relay heard`
lines when the board goes quiet.

For a suspected unexpected turn-on, check `ev=alexa` for the resulting `power`, the restore window
(`win=1` while active) and `cmd=power`, `cmd=level` or `cmd=blocked_on`. The ESP32 logs `ev=power`
when loading or saving power. A first boot with no saved value shows `op=load power=-1`. The first
accepted power setting initializes the key. Further writes happen only on changes. A failed write
(`op=failed`) retries after 5 s. If NVS cannot open (`op=unavailable`), protection still works in RAM.

```bash
just board-relay install     # systemd user service; survives reboots (reinstall from the main checkout after a merge)
just board-relay tail        # follow both files
sudo ufw allow from 192.168.1.0/24 to any port 5140 proto udp   # once, so the board's lines get in
```

The board sends to `192.168.1.131` (`-DLOG_HOST`); a DHCP reservation for the PC keeps that address.
