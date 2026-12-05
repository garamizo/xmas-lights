// PC driver for the layered-patterns firmware: same headers, FastLED stub. Subcommands: selftest.
#include <stdio.h>
#include <string.h>
#include <vector>
#include <FastLED.h>
#include "../show.h"

// ---- selftest: playlist engine with fake patterns ----
struct Fake : Pattern {
  CRGB color;
  int starts = 0, draws = 0;
  uint32_t last_ms = 0;
  bool bad_ms = false;
  std::vector<int> *log = nullptr;
  int id = 0;
  void start() override { starts++; last_ms = 0; draws_since_start = 0; if (log) log->push_back(id); }
  void draw(uint32_t ms, CRGB *out) override {
    if (draws_since_start && ms < last_ms) bad_ms = true;
    draws_since_start++; draws++; last_ms = ms;
    fill_solid(out, NUM_LEDS, color);
  }
  int draws_since_start = 0;
};

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "selftest FAIL: " __VA_ARGS__); fputc('\n', stderr); return 1; } } while (0)

static bool all_equal(const CRGB *o, CRGB c) {
  for (int i = 0; i < NUM_LEDS; i++) if (o[i] != c) return false;
  return true;
}

static int selftest() {
  const uint32_t STEP = 50;
  static CRGB out[NUM_LEDS];

  // 4 fakes, 3 full rounds plus the start of the next
  {
    static Fake f[4];
    std::vector<int> log;
    Pattern *p[4];
    for (int i = 0; i < 4; i++) {
      f[i].id = i; f[i].log = &log; f[i].name = "fake";
      f[i].color = CRGB(10 + 20 * i, 200 - 30 * i, 5 + 40 * i);
      p[i] = &f[i];
    }
    Show show(p, 4);
    const uint32_t t0 = 4000000000u;  // near the millis() wrap, to exercise unsigned subtraction
    int runs_seen = 0;
    uint32_t t_in = 0;
    bool in_fade = false;
    const Pattern *prev = nullptr;
    uint32_t end = 3 * 4 * RUN_MS + 2000;
    for (uint32_t k = 0; k * STEP <= end; k++) {
      uint32_t now = t0 + k * STEP;
      show.frame(now, out);
      if (!prev) { prev = show.current(); runs_seen = 1; }
      if (show.incoming() && !in_fade) {
        in_fade = true; t_in = now; runs_seen++;
        const Fake *cur = static_cast<const Fake *>(show.current());
        CHECK(all_equal(out, cur->color), "fade start is not the outgoing colour at frame %u", k);
      }
      if (in_fade && now - t_in == FADE_MS - STEP) {
        CHECK(show.incoming(), "fade ended early");
      }
      if (in_fade && now - t_in == FADE_MS) {
        CHECK(!show.incoming(), "fade did not end at FADE_MS");
        const Fake *cur = static_cast<const Fake *>(show.current());
        CHECK(all_equal(out, cur->color), "fade end is not the incoming colour");
        CHECK(cur->last_ms == FADE_MS, "promoted fake ms %u != %u (restarted?)", cur->last_ms, FADE_MS);
        show.frame(now + STEP, out);  // not advancing wall time in the loop: next loop frame repeats this now+STEP
        CHECK(cur->last_ms == FADE_MS + STEP, "promoted fake ms after promotion %u", cur->last_ms);
        // re-run this same time again in the loop is harmless (ms equal, not decreasing)
        in_fade = false;
      }
    }
    CHECK(log.size() >= 12, "only %zu runs started", log.size());
    for (size_t r = 0; r + 4 <= 12; r += 4) {
      int seen[4] = {0, 0, 0, 0};
      for (int i = 0; i < 4; i++) seen[log[r + i]]++;
      for (int i = 0; i < 4; i++) CHECK(seen[i] == 1, "round %zu: fake %d appears %d times", r / 4, i, seen[i]);
    }
    for (size_t i = 1; i < log.size(); i++) CHECK(log[i] != log[i - 1], "fake %d follows itself at run %zu", log[i], i);
    int total = 0;
    for (int i = 0; i < 4; i++) { total += f[i].starts; CHECK(!f[i].bad_ms, "fake %d ms decreased within a run", i); }
    CHECK(total == (int)log.size() && total == runs_seen, "start() count %d, log %zu, runs observed %d", total, log.size(), runs_seen);
  }

  // One stateful fake: never fades, restarts every RUN_MS
  {
    static Fake f;
    std::vector<int> log;
    f.log = &log; f.color = CRGB(1, 2, 3);
    Pattern *p[1] = {&f};
    Show show(p, 1);
    int frames = 0;
    for (uint32_t now = 1000; now - 1000 < 3 * RUN_MS; now += STEP) {
      show.frame(now, out);
      frames++;
      CHECK(!show.incoming(), "single-pattern show faded");
      CHECK(all_equal(out, f.color), "single-pattern output wrong");
    }
    CHECK(f.starts == 3, "single fake started %d times, want 3", f.starts);
    CHECK(f.draws == frames, "single fake drawn %d times in %d frames", f.draws, frames);
    CHECK(!f.bad_ms, "single fake ms decreased within a run");
  }
  puts("selftest ok");
  return 0;
}

int main(int argc, char **argv) {
  if (argc >= 2 && !strcmp(argv[1], "selftest")) return selftest();
  fprintf(stderr, "usage: patterns_host selftest\n");
  return 2;
}
