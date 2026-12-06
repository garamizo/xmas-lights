// song.h -- song-change detector for music_layered (spec "Song changes"; header-only, host-compilable: no
// Arduino/IDF includes). Stepped once per draw frame with the board time, the latest tracker status, the
// beats the loop took this frame (with the explosions' accept verdict) and `audio_live`. Decides when the
// playlist moves on: a gap (gate closed or stopped for SONG_GAP_MS), a tempo jump (a stable tempo more than
// SONG_TEMPO_PCT away from the song tempo, folded by factors of 2, confirmed for SONG_TEMPO_MS and 4 beats) or
// the cap (SONG_MAX_MS). Never within SONG_MIN_MS of the anchor (music start or the previous change).
// Every timer counts live audio time only: a "live clock" that advances between two consecutive live steps.
#pragma once
#include <math.h>
#include <stdint.h>

#include <algorithm>

#include "wave.h"

#ifndef SONG_GAP_MS
#define SONG_GAP_MS 2000
#endif
#ifndef SONG_END_MS
#define SONG_END_MS 8000
#endif
#ifndef SONG_TEMPO_MS
#define SONG_TEMPO_MS 4000
#endif
#ifndef SONG_MIN_MS
#define SONG_MIN_MS 20000
#endif
#ifndef SONG_MAX_MS
#define SONG_MAX_MS 240000
#endif
#ifndef SONG_TEMPO_PCT
#define SONG_TEMPO_PCT 8
#endif

namespace song {

enum class Reason : uint8_t { kNone, kGap, kTempo, kCap };

struct Config {
  int64_t gap_us = (int64_t)SONG_GAP_MS * 1000;      // gate closed / stopped this long: a gap
  int64_t end_us = (int64_t)SONG_END_MS * 1000;      // live time without an accepted beat (or a loss): music ends
  int64_t tempo_us = (int64_t)SONG_TEMPO_MS * 1000;  // a tempo candidate must hold this long
  int64_t min_us = (int64_t)SONG_MIN_MS * 1000;      // no change within this of the anchor
  int64_t max_us = (int64_t)SONG_MAX_MS * 1000;      // the cap
  float tempo_pct = SONG_TEMPO_PCT;                  // a candidate differs from the song tempo by more than this
};

struct Beat {
  int64_t t_us;    // capture time (not used by the rules: the detector times beats by the step that took them)
  float period_s;  // BeatEvent::period_s
  bool accepted;   // gate open, not calm, not stopped
};

class SongDetector {
 public:
  explicit SongDetector(const Config& c = Config()) : c_(c) {}

  // Once per frame. beats: this frame's events in arrival order. Returns at most one change.
  Reason step(int64_t now_us, const music::ShowStatus& st, bool audio_live, const Beat* beats, int n) {
    const bool had_prev = stepped_, prev_live = live_;
    stepped_ = true;
    live_ = audio_live;
    const int64_t prev_now = prev_now_;
    prev_now_ = now_us;
    if (!audio_live) {
      // A loss: every timer frozen, no change; history and candidate cleared, the rest kept.
      if (!had_prev || prev_live) loss_start_us_ = now_us;
      clear_tempo();
      skip_period_ = true;  // the first period after the loss spans it
      if (music_ && now_us - loss_start_us_ > c_.end_us) end_music();
      return Reason::kNone;
    }
    const int64_t clock0 = clock_;  // the previous live step: the status changed after it
    if (had_prev && prev_live) clock_ += now_us - prev_now;

    for (int i = 0; i < n; i++) on_beat(beats[i]);
    if (!music_) return Reason::kNone;

    if (pending_ && clock_ - last_accepted_ > (int64_t)(2e6f * cand_s_)) pending_ = false;
    if (clock_ - last_accepted_ >= c_.end_us) {
      end_music();
      return Reason::kNone;
    }
    const bool in_window = clock_ - anchor_ < c_.min_us;

    Reason why = Reason::kNone;
    if (!latch_ && (!st.gate_open || st.stopped)) {
      if (gap_start_ == kNone) gap_start_ = clock0;
      if (clock_ - gap_start_ >= c_.gap_us) {
        if (in_window) {
          latch_ = true;  // dropped, still latched
          gap_start_ = kNone;
        } else {
          why = Reason::kGap;
        }
      }
    } else {
      gap_start_ = kNone;
    }
    if (why == Reason::kNone && pending_ && !in_window && agree_ >= 4 && clock_ - cand_start_ >= c_.tempo_us)
      why = Reason::kTempo;
    if (why == Reason::kNone && clock_ - anchor_ >= c_.max_us) why = Reason::kCap;
    if (why != Reason::kNone) restart(why == Reason::kGap);
    return why;
  }

  // The playlist moved on without this detector (the sketch's per-pattern cap, layered_music.h): while music
  // plays, a change as the cap's (new anchor, tempo forgotten, latch clear). No-op without music.
  void moved_on() {
    if (music_) restart(false);
  }

  bool music() const { return music_; }
  float song_tempo_s() const { return song_s_; }      // 0: none yet
  float stable_tempo_s() const { return stable_s_; }  // 0: not stable

 private:
  static constexpr int kHist = 8, kStableMin = 6;
  static constexpr int64_t kNone = INT64_MIN;
  static constexpr float kAgree = 0.05f;  // stability and candidate agreement tolerance

  void on_beat(const Beat& b) {
    if (b.accepted && !music_) {  // music starts: this beat's period spans the silence before, not kept
      music_ = true;
      last_accepted_ = clock_;
      restart(false);
      skip_period_ = false;
      return;
    }
    if (!music_) return;
    if (b.accepted) {
      last_accepted_ = clock_;
      latch_ = false;
    }
    if (skip_period_) {
      skip_period_ = false;
    } else if (b.period_s > 0) {
      push_period(b.period_s);
    }
    if (pending_) {
      if (!b.accepted) pending_ = false;
      else if (stable_s_ > 0 && same_tempo(stable_s_, song_s_)) pending_ = false;  // back to the song tempo
      else if (fabsf(b.period_s / cand_s_ - 1.f) <= kAgree) agree_++;
      else pending_ = false;  // an accepted beat that disagrees
    }
    if (!pending_ && b.accepted && song_s_ > 0 && stable_s_ > 0 && clock_ - anchor_ >= c_.min_us &&
        !same_tempo(stable_s_, song_s_)) {
      pending_ = true;
      cand_s_ = stable_s_;
      cand_start_ = clock_;
      agree_ = 0;
    }
  }

  void push_period(float p) {
    hist_[head_] = p;
    head_ = (head_ + 1) % kHist;
    if (count_ < kHist) count_++;
    float s[kHist];
    std::copy(hist_, hist_ + count_, s);  // the ring's order does not matter: all count_ entries are recent
    std::sort(s, s + count_);
    const float med = (count_ & 1) ? s[count_ / 2] : 0.5f * (s[count_ / 2 - 1] + s[count_ / 2]);
    int near = 0;
    for (int i = 0; i < count_; i++) near += fabsf(s[i] - med) <= kAgree * med;
    stable_s_ = near >= kStableMin ? med : 0.f;
    if (stable_s_ > 0 && song_s_ == 0) song_s_ = stable_s_;
  }

  // The ratio folded by factors of 2 into [1/sqrt2, sqrt2), then within tempo_pct of 1.
  bool same_tempo(float a, float b) const {
    float r = a / b;
    while (r >= 1.41421356f) r *= 0.5f;
    while (r < 0.70710678f) r *= 2.f;
    return fabsf(r - 1.f) <= c_.tempo_pct * 0.01f;
  }

  void clear_tempo() {
    count_ = head_ = 0;
    stable_s_ = 0;
    pending_ = false;
  }

  // Music start or a change: new anchor, tempo forgotten; the gap latch set after a gap change.
  void restart(bool latch) {
    clear_tempo();
    song_s_ = 0;
    anchor_ = clock_;
    latch_ = latch;
    gap_start_ = kNone;
  }

  void end_music() {
    music_ = false;
    clear_tempo();
    song_s_ = 0;
    latch_ = false;
    gap_start_ = kNone;
  }

  Config c_;
  bool stepped_ = false, live_ = false, music_ = false, latch_ = false, pending_ = false, skip_period_ = false;
  int64_t prev_now_ = 0, loss_start_us_ = 0;
  int64_t clock_ = 0;  // live clock (us)
  int64_t anchor_ = 0, last_accepted_ = 0, gap_start_ = kNone, cand_start_ = 0;
  float hist_[kHist] = {};
  int head_ = 0, count_ = 0, agree_ = 0;
  float song_s_ = 0, stable_s_ = 0, cand_s_ = 0;
};

}  // namespace song
