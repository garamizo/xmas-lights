// PC driver for the layered-patterns firmware: same headers, FastLED stub. Subcommands: selftest, list, render.
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <cmath>
#include <random>
#include <string>
#include <vector>
#include <FastLED.h>
#include "../show.h"
#include "../patterns.h"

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

static void setup_fakes(Fake *f, int n, std::vector<int> *log, Pattern **p) {
  for (int i = 0; i < n; i++) {
    f[i].id = i; f[i].log = log; f[i].name = "fake";
    f[i].color = CRGB(10 + 20 * i, 200 - 30 * i, 5 + 40 * i);
    p[i] = &f[i];
  }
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
    const uint32_t t0 = 0xFFFFFFFFu - 100000u;  // several runs and fades straddle the millis() wrap (unsigned subtraction)
    int runs_seen = 0;
    uint32_t t_in = 0;
    bool in_fade = false;
    int fades_started = 0, fades_checked = 0;
    const Pattern *prev = nullptr;
    uint32_t end = 3 * 4 * RUN_MS + 2000;
    for (uint32_t k = 0; k * STEP <= end; k++) {
      uint32_t now = t0 + k * STEP;
      show.frame(now, out);
      if (!prev) { prev = show.current(); runs_seen = 1; }
      if (show.incoming() && !in_fade) {
        in_fade = true; t_in = now; runs_seen++; fades_started++;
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
        fades_checked++;
      }
    }
    CHECK(fades_started >= 12 && fades_checked == fades_started, "fade-end checks ran %d times for %d fades", fades_checked, fades_started);
    // the wrap lies inside the run, not before or after it
    CHECK(t0 + end < t0, "selftest window does not cross the 2^32 wrap");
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

  // ---- hold / next (each case crosses the 2^32 wrap: t0 + 40000 is past it) ----
  const uint32_t T0 = 0xFFFFFFFFu - 40000u;

  // held for 5 runs: no crossfade, one start() in total
  {
    static Fake f[4];
    std::vector<int> log;
    Pattern *p[4];
    setup_fakes(f, 4, &log, p);
    Show show(p, 4);
    show.frame(T0, out);
    show.hold(true, T0);
    CHECK(show.held(), "hold(true) not held");
    show.hold(true, T0 + STEP);  // twice: no-op
    for (uint32_t k = 1; k * STEP <= 5 * RUN_MS; k++) {
      show.frame(T0 + k * STEP, out);
      CHECK(!show.incoming(), "held show faded at +%u ms", k * STEP);
    }
    CHECK(log.size() == 1, "held show started %zu runs", log.size());
    const Fake *cur = static_cast<const Fake *>(show.current());
    CHECK(cur->last_ms == 5 * RUN_MS && !cur->bad_ms, "held fake ms %u", cur->last_ms);
  }

  // hold set during a fade: the fade promotes at FADE_MS, then nothing more while held
  {
    static Fake f[4];
    std::vector<int> log;
    Pattern *p[4];
    setup_fakes(f, 4, &log, p);
    Show show(p, 4);
    const uint32_t t_in = T0 + RUN_MS;
    for (uint32_t k = 0; k * STEP <= 5 * RUN_MS; k++) {
      const uint32_t now = T0 + k * STEP;
      if (now - t_in == 500) show.hold(true, now);
      show.frame(now, out);
      if (now - t_in == 0) CHECK(show.incoming(), "timer fade did not start at RUN_MS");
      if (now - t_in == FADE_MS - STEP) CHECK(show.incoming(), "held fade ended early");
      if (now - t_in == FADE_MS) {
        CHECK(!show.incoming(), "held fade did not promote at FADE_MS");
        const Fake *cur = static_cast<const Fake *>(show.current());
        CHECK(cur->id == log[1] && cur->last_ms == FADE_MS, "promoted fake %d ms %u", cur->id, cur->last_ms);
      }
      if (now - t_in > FADE_MS && now - T0 > RUN_MS) CHECK(!show.incoming(), "held show faded at +%u ms", now - T0);
    }
    CHECK(log.size() == 2, "hold during fade: %zu runs started, want 2", log.size());
  }

  // release at t: the current pattern keeps running (no rewind, no start()), next fade exactly at t + RUN_MS
  {
    static Fake f[4];
    std::vector<int> log;
    Pattern *p[4];
    setup_fakes(f, 4, &log, p);
    Show show(p, 4);
    const uint32_t t_rel = T0 + 45000;  // past the wrap
    show.frame(T0, out);
    show.hold(true, T0);
    const Fake *first = static_cast<const Fake *>(show.current());
    for (uint32_t k = 1; k * STEP <= 45000 + RUN_MS; k++) {
      const uint32_t now = T0 + k * STEP;
      if (now == t_rel) { show.hold(false, now); CHECK(!show.held(), "released show still held"); }
      if (now == t_rel + STEP) show.hold(false, now);  // release when not held: no-op
      show.frame(now, out);
      if (now - t_rel == RUN_MS) {
        CHECK(show.incoming(), "no fade at release + RUN_MS");
        CHECK(first->last_ms == now - T0, "outgoing fake ms %u, want %u", first->last_ms, now - T0);
      } else {
        CHECK(!show.incoming(), "fade at +%u ms, release at +45000", now - T0);
        CHECK(first->last_ms == now - T0, "held fake ms %u, want %u (rewound?)", first->last_ms, now - T0);
      }
    }
    CHECK(first->starts == 1 && !first->bad_ms && log.size() == 2, "release: starts %d, runs %zu", first->starts, log.size());
  }

  // release during a fade (t_in < t): after promotion the next fade starts at t + RUN_MS
  {
    static Fake f[4];
    std::vector<int> log;
    Pattern *p[4];
    setup_fakes(f, 4, &log, p);
    Show show(p, 4);
    const uint32_t t_in = T0 + RUN_MS, t_rel = t_in + 1000;
    for (uint32_t k = 0; k * STEP <= RUN_MS + 1000 + RUN_MS; k++) {
      const uint32_t now = T0 + k * STEP;
      if (now - t_in == 200) show.hold(true, now);
      if (now == t_rel) show.hold(false, now);
      show.frame(now, out);
      if (now - t_in == FADE_MS) CHECK(!show.incoming(), "fade did not promote at FADE_MS");
      if (now - t_in > FADE_MS && now - t_rel < RUN_MS) CHECK(!show.incoming(), "fade at +%u ms before release + RUN_MS", now - T0);
      if (now - t_rel == RUN_MS) CHECK(show.incoming(), "no fade at release + RUN_MS");
    }
    CHECK(log.size() == 3, "release in fade: %zu runs started, want 3", log.size());
  }

  // next() mid-run, then next() while held: exactly one fade each, starting at that now
  {
    static Fake f[4];
    std::vector<int> log;
    Pattern *p[4];
    setup_fakes(f, 4, &log, p);
    Show show(p, 4);
    const uint32_t t_n1 = T0 + 10000, t_hold = T0 + 15000, t_n2 = T0 + 30000;
    for (uint32_t k = 0; k * STEP <= 30000 + 3 * RUN_MS; k++) {
      const uint32_t now = T0 + k * STEP;
      if (now == t_hold) show.hold(true, now);
      if (now == t_n1 || now == t_n2) {
        CHECK(!show.incoming(), "fade running before next()");
        show.next(now);
        CHECK(show.incoming(), "next() did not start a fade");
        show.frame(now, out);
        const Fake *in = static_cast<const Fake *>(show.incoming());
        CHECK(in && in->last_ms == 0 && in->draws_since_start == 1, "next() fade does not start at now");
        continue;
      }
      show.frame(now, out);
      if (now - t_n1 == FADE_MS || now - t_n2 == FADE_MS) CHECK(!show.incoming(), "next() fade did not promote at FADE_MS");
    }
    CHECK(log.size() == 3, "next mid-run and held: %zu runs started, want 3", log.size());
  }

  // next() during a fade is ignored and does not consume the order: two rounds, each fake once per round
  {
    static Fake f[4];
    std::vector<int> log;
    Pattern *p[4];
    setup_fakes(f, 4, &log, p);
    Show show(p, 4);
    uint32_t t_in = 0;
    bool in_fade = false;
    for (uint32_t k = 0; log.size() < 9; k++) {
      const uint32_t now = T0 + k * STEP;
      show.frame(now, out);
      if (show.incoming() && !in_fade) { in_fade = true; t_in = now; }
      if (in_fade && (now - t_in == 500 || now - t_in == 1000)) {
        const Pattern *before = show.incoming();
        const size_t n = log.size();
        show.next(now);
        CHECK(show.incoming() == before && log.size() == n, "next() during a fade changed the incoming pattern");
      }
      if (!show.incoming()) in_fade = false;
      CHECK(k * STEP <= 10 * RUN_MS, "rotation stalled");
    }
    for (size_t r = 0; r + 4 <= 8; r += 4) {
      int seen[4] = {0, 0, 0, 0};
      for (int i = 0; i < 4; i++) seen[log[r + i]]++;
      for (int i = 0; i < 4; i++) CHECK(seen[i] == 1, "next in fade, round %zu: fake %d appears %d times", r / 4, i, seen[i]);
    }
  }

  // next() only (one every 2 s, many round ends): each round a permutation, never an immediate repeat
  {
    static Fake f[4];
    std::vector<int> log;
    Pattern *p[4];
    setup_fakes(f, 4, &log, p);
    Show show(p, 4);
    const uint32_t ROUNDS = 20;
    for (uint32_t k = 0; k * STEP <= ROUNDS * 4 * 2000; k++) {
      const uint32_t now = T0 + k * STEP;
      if (k && (k * STEP) % 2000 == 0) show.next(now);
      show.frame(now, out);
    }
    CHECK(log.size() == ROUNDS * 4 + 1, "next-only: %zu runs started", log.size());
    for (size_t r = 0; r + 4 <= log.size(); r += 4) {
      int seen[4] = {0, 0, 0, 0};
      for (int i = 0; i < 4; i++) seen[log[r + i]]++;
      for (int i = 0; i < 4; i++) CHECK(seen[i] == 1, "next-only round %zu: fake %d appears %d times", r / 4, i, seen[i]);
    }
    for (size_t i = 1; i < log.size(); i++) CHECK(log[i] != log[i - 1], "next-only: fake %d follows itself at run %zu", log[i], i);
  }

  // n_ == 1: next() restarts the pattern (both clocks = now), never crossfades; also while held
  {
    static Fake f;
    std::vector<int> log;
    Pattern *p[1];
    setup_fakes(&f, 1, &log, p);
    Show show(p, 1);
    show.next(T0);  // before the first frame: ignored
    CHECK(f.starts == 0, "next() before the first frame started the fake");
    const uint32_t t_n1 = T0 + 10000, t_hold = T0 + 50000, t_n2 = T0 + 80000;  // unheld, the timer would restart at +70000
    int want = 0;
    for (uint32_t k = 0; k * STEP <= 80000 + RUN_MS; k++) {
      const uint32_t now = T0 + k * STEP;
      if (now == t_hold) show.hold(true, now);
      if (now == t_n1 || now == t_n2) show.next(now);
      show.frame(now, out);
      CHECK(!show.incoming(), "single-pattern next() faded");
      // starts: first frame, next at +10000, timer at +40000, next (held) at +80000
      want = 1 + (now - T0 >= 10000) + (now - T0 >= 40000) + (now - T0 >= 80000);
      CHECK(f.starts == want, "single fake starts %d at +%u ms, want %d", f.starts, now - T0, want);
      if (now == t_n1 || now == t_n2) CHECK(f.last_ms == 0, "single next() did not draw from ms 0");
    }
    CHECK(!f.bad_ms, "single fake ms decreased within a run");
  }
  // set_speed: patterns get their on-screen time scaled; a change carries on without a jump, for the current
  // and the incoming pattern; the rotation and the crossfade stay in real time
  {
    static Fake f[2];
    std::vector<int> log;
    Pattern *p[2];
    setup_fakes(f, 2, &log, p);
    Show show(p, 2);
    show.set_speed(50, T0);  // before the first frame: only the speed
    CHECK(show.speed() == 50, "set_speed(50) not kept");
    const uint32_t t_fast = T0 + 10000, t_fade = T0 + RUN_MS, t_slow = t_fade + 500;
    for (uint32_t k = 0; k * STEP <= RUN_MS + FADE_MS + 2000; k++) {
      const uint32_t now = T0 + k * STEP;
      if (now == t_fast) show.set_speed(100, now);
      if (now == t_slow) show.set_speed(25, now);
      show.frame(now, out);
      // the current run started at T0 (its fade-in, at the first frame): half speed to +10 s, then real time
      const uint32_t cur_ms = now < t_fast ? (now - T0) / 2
                              : now < t_slow ? 5000 + (now - t_fast)
                                             : 5000 + (t_slow - t_fast) + (now - t_slow) / 4;
      // the incoming one (fade from RUN_MS): real time to +500 ms, then a quarter
      const uint32_t in_ms = now < t_slow ? now - t_fade : 500 + (now - t_slow) / 4;
      if (now < t_fade) {
        CHECK(!show.incoming(), "speed: crossfade before RUN_MS of real time (at +%u ms)", now - T0);
        const Fake *c = (const Fake *)show.current();
        CHECK(c->last_ms == cur_ms, "speed: current ms %u at +%u ms, want %u", c->last_ms, now - T0, cur_ms);
      } else if (now < t_fade + FADE_MS) {
        const Fake *c = (const Fake *)show.current(), *i = (const Fake *)show.incoming();
        CHECK(i, "speed: no crossfade at +%u ms", now - T0);
        CHECK(c->last_ms == cur_ms, "speed: outgoing ms %u at +%u ms, want %u", c->last_ms, now - T0, cur_ms);
        CHECK(i->last_ms == in_ms, "speed: incoming ms %u at +%u ms, want %u", i->last_ms, now - T0, in_ms);
      } else {
        const Fake *c = (const Fake *)show.current();
        CHECK(!show.incoming(), "speed: the crossfade did not end after FADE_MS of real time");
        CHECK(c->last_ms == in_ms, "speed: promoted ms %u at +%u ms, want %u", c->last_ms, now - T0, in_ms);
      }
    }
    CHECK(!f[0].bad_ms && !f[1].bad_ms, "speed: a fake's ms decreased within a run");
  }
  puts("selftest ok");
  return 0;
}

// ---- render ----
// Forwards to a real pattern and logs every start() with the current frame time.
static uint32_t g_now = 0;
static std::vector<std::pair<std::string, uint32_t>> g_events;
struct Spy : Pattern {
  Pattern *inner;
  Spy() : inner(nullptr) { name = ""; }
  void start() override { g_events.emplace_back(name, g_now); inner->start(); }
  void draw(uint32_t ms, CRGB *out) override { inner->draw(ms, out); }
};

static const char *arg_of(int argc, char **argv, const char *flag) {
  for (int i = 2; i + 1 < argc; i++) if (!strcmp(argv[i], flag)) return argv[i + 1];
  return nullptr;
}
static bool has_flag(int argc, char **argv, const char *flag) {
  for (int i = 2; i < argc; i++) if (!strcmp(argv[i], flag)) return true;
  return false;
}

static int render(int argc, char **argv) {
  const char *layer = arg_of(argc, argv, "--layer"), *pname = arg_of(argc, argv, "--pattern");
  const char *secs = arg_of(argc, argv, "--seconds"), *out_path = arg_of(argc, argv, "--out");
  if (!layer || !secs || !out_path) { fprintf(stderr, "render: --layer, --seconds and --out are required\n"); return 2; }
  auto num = [&](const char *f, const char *def) { const char *v = arg_of(argc, argv, f); return v ? v : def; };
  const double seconds = atof(secs), fps = atof(num("--fps", "20"));
  const uint32_t start_ms = (uint32_t)strtoull(num("--start-ms", "0"), nullptr, 10);
  const uint32_t seed = (uint32_t)strtoul(num("--seed", "1"), nullptr, 10);
  const float front = (float)atof(num("--front-deg", "0"));
  const bool jitter = has_flag(argc, argv, "--jitter");
  if (strcmp(layer, "composite") && strcmp(layer, "overlay") && strcmp(layer, "star")) {
    fprintf(stderr, "render: unknown layer %s\n", layer); return 2;
  }
  if (!std::isfinite(fps) || !std::isfinite(seconds) || !(fps > 0) || !(seconds >= 0)) { fprintf(stderr, "render: bad --seconds/--fps\n"); return 2; }

  random16_set_seed((uint16_t)seed);
  geometry_init(front);

  static Spy spies[NUM_PATTERNS];
  static Pattern *list[NUM_PATTERNS];
  for (uint8_t i = 0; i < NUM_PATTERNS; i++) {
    spies[i].inner = PATTERNS[i]; spies[i].name = PATTERNS[i]->name;
    list[i] = &spies[i];
  }
  Pattern *alone = nullptr;
  if (pname) {
    for (uint8_t i = 0; i < NUM_PATTERNS; i++) if (!strcmp(PATTERNS[i]->name, pname)) alone = &spies[i];
    if (!alone) { fprintf(stderr, "render: unknown pattern %s\n", pname); return 2; }
  }
  Show show(list, NUM_PATTERNS);

  FILE *fo = fopen(out_path, "wb");
  if (!fo) { fprintf(stderr, "render: cannot write %s\n", out_path); return 1; }
  std::mt19937 rng(seed);
  std::uniform_int_distribution<uint32_t> jit(5, 80);
  static CRGB a[NUM_LEDS], b[NUM_LEDS];
  static uint8_t row[NUM_LEDS * 3];
  const uint64_t total_ms = (uint64_t)(seconds * 1000.0);
  const uint64_t nframes = (uint64_t)(seconds * fps) + 1;
  const double step = 1000.0 / fps;
  uint64_t elapsed = 0;  // jitter mode
  uint32_t alone_t0 = 0;
  for (uint64_t k = 0;; k++) {
    if (jitter ? (k > 0 && elapsed > total_ms) : k >= nframes) break;
    const uint32_t now = start_ms + (jitter ? (uint32_t)elapsed : (uint32_t)(k * step));
    g_now = now;
    if (alone && k == 0) { alone->start(); alone_t0 = now; }
    CRGB *res = a;
    fill_solid(a, NUM_LEDS, CRGB::Black);
    if (!strcmp(layer, "star")) {
      draw_star(now, a);
    } else if (!strcmp(layer, "composite") && !alone) {
      compose(show, now, a);
    } else {
      if (alone) alone->draw(now - alone_t0, a); else show.frame(now, a);
      if (!strcmp(layer, "composite")) { compose_over(now, a, b); res = b; }
    }
    for (int i = 0; i < NUM_LEDS; i++) { row[3 * i] = res[i].r; row[3 * i + 1] = res[i].g; row[3 * i + 2] = res[i].b; }
    fwrite(row, 1, sizeof row, fo);
    if (jitter) elapsed += jit(rng);
  }
  fclose(fo);
  for (auto &e : g_events) printf("start %s %u\n", e.first.c_str(), e.second);
  return 0;
}

int main(int argc, char **argv) {
  if (argc >= 2 && !strcmp(argv[1], "selftest")) return selftest();
  if (argc >= 2 && !strcmp(argv[1], "list")) { for (uint8_t i = 0; i < NUM_PATTERNS; i++) puts(PATTERNS[i]->name); return 0; }
  if (argc >= 2 && !strcmp(argv[1], "render")) return render(argc, argv);
  fprintf(stderr, "usage: patterns_host selftest | list | render --layer L --seconds S --out FILE [...]\n");
  return 2;
}
