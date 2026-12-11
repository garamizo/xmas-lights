// layered_music.h -- the music frame of music_layered: the layered playlist (`compose`) plus the beat show's
// bursts on top, only for beats accepted while the tracker is confident (spec "The frame"). Header-only, no
// Arduino/IDF includes: compiles on the host with the FastLED stub (tests/layered_host.cpp).
// `cartesian`/`NUM_LEDS` come through geometry.h (via show.h); coordinates.h has no include guard, so it is
// never included here directly.
#pragma once
#include <stdint.h>
#include <stdio.h>

#include "show.h"
#include "song.h"
#include "wave.h"

// Does a beat get an explosion? Only when the tracker is confident (gate open, not calm, not stopped) and the
// beat is strong enough. Rejected beats still update `last_beat_us` in the loop; they just draw nothing.
static inline bool accept_beat(const music::ShowStatus &st, float strength, float min_strength) {
  return st.gate_open && !st.calm && !st.stopped && strength >= min_strength;
}

// One beat event, in arrival order, after the status was peeked: every event updates `last_beat_us` (the mix
// and the gates see all beats), only an accepted one reaches the bursts. Returns the verdict (the song
// detector's `Beat::accepted`). The sketch's drain loop and the host driver both call this.
static inline bool handle_beat(const music::ShowStatus &st, float min_strength, music::WaveShow &w,
                               int64_t &last_beat_us, int64_t t_us, bool downbeat, float period_s, float strength) {
  const bool accepted = accept_beat(st, strength, min_strength);
  if (accepted) w.on_beat(t_us, downbeat, period_s, strength);
  last_beat_us = t_us;
  return accepted;
}

// Adds the live bursts of `w` over `leds` (saturating, per channel). v = burst_gain * gain * (0.6 col + 0.4) * 255,
// rounded; no float frame buffer. Does nothing when gain <= 0 or no burst is live.
static inline void add_bursts_crgb(const music::WaveShow &w, int64_t now_us, float gain, CRGB *leds) {
  if (!(gain > 0.f)) return;
  music::WaveShow::Burst b[3];
  const int nb = w.bursts(now_us, NUM_LEDS, b);
  if (nb == 0) return;
  float col[3];
  w.bar_colour(col);
  float tint[3];
  for (int c = 0; c < 3; c++) tint[c] = (0.6f * col[c] + 0.4f) * 255.f * gain;
  for (int i = 0; i < NUM_LEDS; i++) {
    uint8_t add[3] = {0, 0, 0};
    for (int j = 0; j < nb; j++) {
      const float g = music::WaveShow::burst_gain(b[j], cartesian[i], cartesian[b[j].c]);
      for (int c = 0; c < 3; c++) {
        float v = g * tint[c] + 0.5f;
        v = v < 0.f ? 0.f : (v > 255.f ? 255.f : v);
        add[c] = qadd8(add[c], (uint8_t)v);
      }
    }
    leds[i].r = qadd8(leds[i].r, add[0]);
    leds[i].g = qadd8(leds[i].g, add[1]);
    leds[i].b = qadd8(leds[i].b, add[2]);
  }
}

// `audio_live` for the song detector: the audio path is delivering. State is the previous call's live gen,
// the snapshot's `processed` counter and when it last changed.
struct LiveState {
  uint32_t gen = 0;
  uint32_t processed = 0;
  int64_t advanced_us = music::kNever;  // kNever: no call yet
};

constexpr int64_t kLiveStallUs = 300000;

// Live iff the live generation is unchanged since the previous call, the snapshot carries that generation (it
// only updates after a processed hop, so after a generation change it lags: that frame is not live) and `processed`
// changed within the last 300 ms. The first call is not live. Before any session (gen 0 everywhere, nothing
// processed) the calls of the first ~300 ms after it report live: harmless, the status is the safe one and no
// beats arrive, so the detector sees live silence with no music.
static inline bool audio_live_step(LiveState &s, uint32_t live_gen, uint32_t snap_gen, uint32_t processed, int64_t now_us) {
  const bool same_gen = s.advanced_us != music::kNever && live_gen == s.gen;
  if (!same_gen || processed != s.processed) s.advanced_us = now_us;
  s.gen = live_gen;
  s.processed = processed;
  return same_gen && snap_gen == live_gen && now_us - s.advanced_us < kLiveStallUs;
}

// The frame: the playlist composed as usual, then the bursts faded by (1 - mix.m) (gain_scale: BURST_GAIN).
static inline void music_frame(Show &show, uint32_t now_ms, const music::WaveShow &w, const music::ShowMix &mix,
                        float gain_scale, int64_t now_us, CRGB *leds) {
  compose(show, now_ms, leds);
  add_bursts_crgb(w, now_us, (1.f - mix.m) * gain_scale, leds);
}

// One frame of song handling (spec "Song changes"), before the music frame: steps the detector, holds the
// playlist while music plays and moves it on at a song change. The sketch and the host driver both call this.
// The per-pattern cap: whatever the detector does (it re-anchors at every music start, and a release gives a
// fresh 30 s), a pattern that has been on screen for max_ms (since its crossfade in began) moves on, held or
// not, reported as a cap; the detector then re-anchors as at its own cap.
struct SongStep {
  song::Reason why = song::Reason::kNone;  // the change made this frame (kNone: none)
  float after_s = 0;                       // the outgoing pattern's on-screen time
  float old_tempo_s = 0;                   // the song tempo before the change (0: none)
  float new_tempo_s = 0;                   // tempo changes: the new stable tempo; 0 for gap and cap
};

// drive_show false (FORCE_PAIR): the detector runs (stats, song lines) but the playlist keeps its 30 s rotation.
static inline SongStep song_frame(song::SongDetector &det, Show &show, int64_t now_us, uint32_t now_ms,
                                  const music::ShowStatus &st, bool audio_live, const song::Beat *beats, int n,
                                  bool drive_show = true, uint32_t max_ms = SONG_MAX_MS) {
  SongStep r;
  r.old_tempo_s = det.song_tempo_s();
  const float stable = det.stable_tempo_s();  // before a change resets it
  r.why = det.step(now_us, st, audio_live, beats, n);
  if (r.why == song::Reason::kTempo) r.new_tempo_s = stable;
  if (show.current()) r.after_s = (float)(now_ms - show.run_start()) * 1e-3f;
  if (!drive_show) return r;
  show.hold(det.music(), now_ms);
  if (r.why == song::Reason::kNone && show.current() && !show.incoming() && now_ms - show.run_start() >= max_ms) {
    r.why = song::Reason::kCap;
    det.moved_on();
  }
  if (r.why != song::Reason::kNone) show.next(now_ms);
  return r;
}

// The serial line of a change: "song: change <gap|tempo|cap> after <s> s, tempo <old> -> <new> bpm", "-" for
// a tempo that is not known (none yet, or the new one of a gap or a cap).
static inline int song_line(char *buf, size_t size, const SongStep &s) {
  const char *reason = s.why == song::Reason::kGap ? "gap" : s.why == song::Reason::kTempo ? "tempo" : "cap";
  char a[16] = "-", b[16] = "-";
  if (s.old_tempo_s > 0) snprintf(a, sizeof a, "%.1f", 60.f / s.old_tempo_s);
  if (s.new_tempo_s > 0) snprintf(b, sizeof b, "%.1f", 60.f / s.new_tempo_s);
  return snprintf(buf, size, "song: change %s after %.1f s, tempo %s -> %s bpm", reason, s.after_s, a, b);
}
