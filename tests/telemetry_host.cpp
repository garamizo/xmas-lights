// Host driver for Arduino/music_layered/led_gate.h and telemetry.h. Usage: telemetry_host <scenario>; prints
// key=value lines the pytest parses (spaces inside a value printed as ~).
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "led_gate.h"
#include "telemetry.h"

struct MutexLock {
  std::mutex m;
  void lock() { m.lock(); }
  void unlock() { m.unlock(); }
};

static void print_line(const char* key, const char* line) {  // spaces as ~
  printf("%s=", key);
  for (const char* p = line; *p; p++) putchar(*p == ' ' ? '~' : *p);
  putchar('\n');
}

static tele::Event ev(tele::Ev k, int32_t a = 0, int32_t b = 0, int32_t c = 0, int32_t d = 0, const char* text = "",
                      const char* text2 = "") {
  tele::Event e{};
  e.up_ms = 5000;
  e.ev = k;
  e.a = a, e.b = b, e.c = c, e.d = d;
  snprintf(e.text, sizeof e.text, "%s", text);
  snprintf(e.text2, sizeof e.text2, "%s", text2);
  return e;
}

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL: " __VA_ARGS__); fputc('\n', stderr); return 1; } } while (0)

// Steps a gate every 10 ms over [0, end_ms]; connect/power at the given ms (-1: never). Prints the decision and
// whether the restore window is open at the `win_at` times.
static int run_gate(bool alexa, int64_t connect_ms, int64_t power_ms, int64_t end_ms, const int* win_at, int n_win,
                    const char* const* win_keys) {
  gate::LedGate g;
  int decisions = 0;
  for (int64_t ms = 0; ms <= end_ms; ms += 10) {
    gate::Inputs in{ms * 1000, alexa, connect_ms >= 0 && ms >= connect_ms ? connect_ms * 1000 : -1,
                    power_ms >= 0 && ms >= power_ms ? power_ms * 1000 : -1};
    if (g.step(in)) decisions++;
    for (int i = 0; i < n_win; i++)
      if (ms == win_at[i]) printf("%s=%d\n", win_keys[i], gate::restore_window_open(in) ? 1 : 0);
  }
  return decisions;
}

// The status line's inputs, for status_widest.
struct StatusIn {
  tele::Header h{};
  tele::Now now{};
  tele::Window w{};
  tele::MicNow m{};
};

static int status_len(const StatusIn& in, char (&line)[tele::kMaxLine]) {
  return tele::format_status(line, sizeof line, in.h, in.now, in.w, in.m);
}

// Candidate values per type: the type's extremes (both clamp ends), negatives, -0, NaN and infinities, and every
// power of ten (and just below it) in between, so a clamp limit that prints wider than its neighbours is found.
static std::vector<double> float_cands() {
  std::vector<double> v = {0.0, -0.0, NAN, INFINITY, -INFINITY, FLT_MAX, -FLT_MAX};
  for (int k = -3; k <= 38; k++)  // up to 1e38 (< FLT_MAX: every candidate converts to float exactly enough)
    for (double f : {1.0, 0.99999, 0.5}) v.push_back(pow(10.0, k) * f), v.push_back(-pow(10.0, k) * f);
  return v;
}
static std::vector<long long> int_cands() {
  std::vector<long long> v = {INT32_MIN, INT32_MAX, 0};
  for (long long p = 1; p <= 1000000000; p *= 10) v.push_back(p), v.push_back(p - 1), v.push_back(-p), v.push_back(1 - p);
  return v;
}
static std::vector<unsigned long long> uint_cands(unsigned long long max) {
  std::vector<unsigned long long> v = {0, max};
  for (unsigned long long p = 1; p <= max / 10; p *= 10) v.push_back(p), v.push_back(p * 10 - 1);
  return v;
}

struct FieldTry {
  const char* name;
  int n;                                       // candidates
  std::function<void(StatusIn&, int)> set;     // apply candidate k
};

template <class T, class C, class Ref>
static FieldTry field(const char* name, const std::vector<C>& c, Ref ref) {
  return {name, (int)c.size(), [c, ref](StatusIn& in, int k) { ref(in) = (T)c[k]; }};
}

// The widest status line, measured: every field alone is tried with every candidate on a narrow baseline (the
// fields print independently, so each field's widest candidate is its widest form), then all of them at once.
// Prints each field's widest form gain, the predicted total (baseline + gains) and the measured line.
static int status_widest() {
  const auto F = float_cands();
  const auto I = int_cands();
  const auto U = uint_cands(UINT32_MAX);
  const auto U64 = uint_cands(UINT64_MAX);
  static const char kLong[] = "abcdefghijklmnopqrstuvwxyz0123456789ABCD";  // longer than any name clean() keeps
  const std::vector<const char*> names = {"", "-", "x", kLong};
  std::vector<FieldTry> fs = {
      field<uint32_t>("id", U, [](StatusIn& i) -> uint32_t& { return i.h.id; }),
      field<uint32_t>("b", U, [](StatusIn& i) -> uint32_t& { return i.h.boot; }),
      field<uint64_t>("up", U64, [](StatusIn& i) -> uint64_t& { return i.h.up_ms; }),
      field<uint32_t>("n", U, [](StatusIn& i) -> uint32_t& { return i.h.n; }),
      field<int>("rssi", I, [](StatusIn& i) -> int& { return i.now.rssi; }),
      field<float>("tx", F, [](StatusIn& i) -> float& { return i.now.tx_dbm; }),
      field<int>("sinric", I, [](StatusIn& i) -> int& { return i.now.sinric; }),
      field<int>("power", I, [](StatusIn& i) -> int& { return i.now.power; }),
      field<int>("level", I, [](StatusIn& i) -> int& { return i.now.level; }),
      field<int>("cap", I, [](StatusIn& i) -> int& { return i.now.cap; }),
      field<int>("live", I, [](StatusIn& i) -> int& { return i.now.live; }),
      field<int>("music", I, [](StatusIn& i) -> int& { return i.now.music; }),
      field<float>("bpm", F, [](StatusIn& i) -> float& { return i.now.bpm; }),
      field<const char*>("pat", names, [](StatusIn& i) -> const char*& { return i.now.pattern; }),
      field<uint32_t>("drop", U, [](StatusIn& i) -> uint32_t& { return i.now.dropped; }),
      field<uint32_t>("sendfail", U, [](StatusIn& i) -> uint32_t& { return i.now.send_failed; }),
      field<uint32_t>("heap", U, [](StatusIn& i) -> uint32_t& { return i.w.heap_min_10s; }),
      field<uint32_t>("heapmin", U, [](StatusIn& i) -> uint32_t& { return i.w.heap_min_all; }),
      field<uint32_t>("big", U, [](StatusIn& i) -> uint32_t& { return i.w.largest_min; }),
      field<float>("fps", F, [](StatusIn& i) -> float& { return i.w.fps_mean; }),
      field<float>("fpsmin", F, [](StatusIn& i) -> float& { return i.w.fps_min; }),
      field<float>("fmax", F, [](StatusIn& i) -> float& { return i.w.frame_max_ms; }),
      field<uint32_t>("over", U, [](StatusIn& i) -> uint32_t& { return i.w.overruns; }),
      field<uint32_t>("qpeak", U, [](StatusIn& i) -> uint32_t& { return i.w.queue_peak_max; }),
      field<uint32_t>("bursts", U, [](StatusIn& i) -> uint32_t& { return i.w.bursts; }),
      field<float>("sendms", F, [](StatusIn& i) -> float& { return i.w.send_max_ms; }),
      field<float>("age", F, [](StatusIn& i) -> float& { return i.w.age_p95_max_ms; }),
      field<int>("mic", I, [](StatusIn& i) -> int& { return i.m.mic; }),
      field<float>("lvl", F, [](StatusIn& i) -> float& { return i.m.lvl; }),
      field<float>("gain", F, [](StatusIn& i) -> float& { return i.m.gain; }),
      field<uint32_t>("disc", U, [](StatusIn& i) -> uint32_t& { return i.m.disc; }),
      field<float>("front", F, [](StatusIn& i) -> float& { return i.m.front_ms; }),
      field<float>("back", F, [](StatusIn& i) -> float& { return i.m.back_ms; }),
  };
  char line[tele::kMaxLine];
  StatusIn base;
  base.now.pattern = "x";
  const int base_len = status_len(base, line);
  CHECK(base_len > 0, "baseline does not fit");
  StatusIn worst = base;
  int predicted = base_len;
  for (const FieldTry& f : fs) {
    int best = base_len, best_k = -1;
    for (int k = 0; k < f.n; k++) {
      StatusIn t = base;
      f.set(t, k);
      const int n = status_len(t, line);
      CHECK(n > 0, "field %s candidate %d alone does not fit", f.name, k);
      if (n > best) best = n, best_k = k;
    }
    if (best_k >= 0) f.set(worst, best_k);
    predicted += best - base_len;
    printf("gain_%s=%d\n", f.name, best - base_len);
  }
  const int n = status_len(worst, line);
  printf("predicted=%d\nlen=%d\n", predicted, n);
  if (n > 0) print_line("line", line);
  return 0;
}

int main(int argc, char** argv) {
  CHECK(argc == 2, "usage: telemetry_host <scenario>");
  const char* s = argv[1];
  if (!strcmp(s, "gate_restored")) {
    const int at[] = {4000, 8000};
    const char* keys[] = {"window_at_4s", "window_at_8s"};
    gate::LedGate g;
    run_gate(true, 2000, 2300, 10000, at, 2, keys);
    for (int64_t ms = 0; ms <= 10000; ms += 10)
      if (g.step({ms * 1000, true, ms >= 2000 ? 2000000 : -1, ms >= 2300 ? 2300000 : -1})) break;
    printf("why=%s\ndecided_ms=%lld\n", gate::why_name(g.why), (long long)(g.decided_us / 1000));
  } else if (!strcmp(s, "gate_no_state")) {
    gate::LedGate g;
    for (int64_t ms = 0; ms <= 10000; ms += 10) g.step({ms * 1000, true, ms >= 2000 ? 2000000 : -1, -1});
    printf("why=%s\ndecided_ms=%lld\n", gate::why_name(g.why), (long long)(g.decided_us / 1000));
  } else if (!strcmp(s, "gate_offline")) {
    gate::LedGate g;
    for (int64_t ms = 0; ms <= 70000; ms += 10) {
      const gate::Inputs in{ms * 1000, true, -1, -1};
      g.step(in);
      if (ms == 70000) printf("window_at_70s=%d\n", gate::restore_window_open(in) ? 1 : 0);
    }
    printf("why=%s\ndecided_ms=%lld\n", gate::why_name(g.why), (long long)(g.decided_us / 1000));
  } else if (!strcmp(s, "gate_no_alexa")) {
    gate::LedGate g;
    for (int64_t ms = 0; ms <= 1000; ms += 10) g.step({ms * 1000, false, -1, -1});
    printf("why=%s\ndecided_ms=%lld\n", gate::why_name(g.why), (long long)(g.decided_us / 1000));
  } else if (!strcmp(s, "gate_once")) {
    printf("decisions=%d\n", run_gate(true, 2000, 9000, 80000, nullptr, 0, nullptr));
  } else if (!strcmp(s, "status_line")) {
    tele::Window w;
    for (int i = 0; i < 10; i++) w.add({70000, 52000, 30000, 75.f, 14.f, 0, 2, 3, 0.4f, 38.f});
    const tele::Now now{-61, 19.5f, 1, 1, 100, 64, 1, 1, 121.3f, "rings", 0, 0};
    char line[tele::kMaxLine];
    const int n = tele::format_status(line, sizeof line, {0xdeadbeef, 688, 123456, 7}, now, w,
                                    tele::MicNow{1, -45.3f, 20.0f, 12, 2.5f, 4.25f});
    CHECK(n > 0, "format_status %d", n);
    print_line("line", line);
    printf("len=%d\n", n);
  } else if (!strcmp(s, "status_widest")) {
    return status_widest();
  } else if (!strcmp(s, "mic_events")) {
    const char* steps[] = {"new_channel", "init_std", "pulldown", "callbacks", "enable", "fake"};
    const tele::Event evs[] = {ev(tele::Ev::kMic, 1), ev(tele::Ev::kMic, 0, 259, 0, 0, "callbacks"),
                               ev(tele::Ev::kMic, 2)};
    for (int i = 0; i < 3; i++) {
      char line[tele::kMaxLine], key[8];
      CHECK(tele::format_event(line, sizeof line, {1, 2, 5000, (uint32_t)i}, evs[i]) > 0, "format %d", i);
      snprintf(key, sizeof key, "l%d", i);
      print_line(key, line);
    }
    for (int i = 0; i < 6; i++) {  // every step id, with the widest error number, must come out unclipped
      char line[tele::kMaxLine], key[8];
      CHECK(strlen(steps[i]) <= 12, "step id too long");
      CHECK(tele::format_event(line, sizeof line, {1, 2, 5000, 9}, ev(tele::Ev::kMic, 0, -2147483647 - 1, 0, 0, steps[i])) > 0,
            "format step %d", i);
      snprintf(key, sizeof key, "s%d", i);
      print_line(key, line);
    }
  } else if (!strcmp(s, "mic_dedupe")) {
    tele::MicEventFilter f;
    int sent = 0;
    sent += f.on_failure("callbacks", 259);
    printf("a1=%d\n", sent);
    sent += f.on_failure("callbacks", 259);
    printf("a2=%d\n", sent);
    sent += f.on_failure("callbacks", 258);  // same step, new error
    sent += f.on_failure("enable", 258);     // new step, same error
    printf("b=%d\n", sent);
    f.on_success();
    sent += f.on_failure("enable", 258);
    printf("c=%d\n", sent);
  } else if (!strcmp(s, "window_dip")) {
    tele::Window w;
    for (int i = 0; i < 10; i++)
      w.add(i == 2 ? tele::Second{41000, 40000, 20000, 4.f, 250.f, 0, 1, 0, 0}
                   : tele::Second{60000, 40000, 30000, 75.f, 13.f, 0, 1, 0, 0});
    printf("heap_min_10s=%u\nframe_max=%.1f\nfps_min=%.1f\n", (unsigned)w.heap_min_10s, w.frame_max_ms, w.fps_min);
  } else if (!strcmp(s, "hop_means")) {
    // 3 seconds with hops (front 2/4/6 ms, back 1 ms), 7 without (the mic out: 0 hops, means 0): the window's
    // means count only the 3. A window with no hop at all: 0.
    tele::Window w, none;
    for (int i = 0; i < 10; i++) {
      tele::Second sec{60000, 40000, 30000, 75.f, 13.f, 0, 1, 0, 0};
      if (i < 3) sec.hops = 100, sec.front_ms = 2.f * (i + 1), sec.back_ms = 1.f;
      w.add(sec);
      none.add(tele::Second{60000, 40000, 30000, 75.f, 13.f, 0, 1, 0, 0});
    }
    printf("front=%.2f\nback=%.2f\nnone_front=%.2f\nnone_back=%.2f\n", w.front_mean(), w.back_mean(),
           none.front_mean(), none.back_mean());
    w.reset();
    printf("reset_front=%.2f\n", w.front_mean());
  } else if (!strcmp(s, "ring_overflow")) {
    tele::EventRing<MutexLock> r;
    for (int i = 1; i <= 40; i++) { tele::Event e = ev(tele::Ev::kMusic); e.up_ms = i; r.push(e); }
    tele::Event e;
    int count = 0;
    uint64_t first = 0;
    while (r.pop(&e)) { if (count++ == 0) first = e.up_ms; }
    printf("first_up=%llu\ncount=%d\ndropped=%u\n", (unsigned long long)first, count, (unsigned)r.take_dropped());
  } else if (!strcmp(s, "ring_threads")) {
    static tele::EventRing<MutexLock> r;
    std::vector<std::thread> th;
    for (int p = 0; p < 3; p++)
      th.emplace_back([p] {
        for (int i = 0; i < 10000; i++) { tele::Event e = ev(tele::Ev::kMusic, p); e.up_ms = i; r.push(e); }
      });
    int popped = 0;
    uint32_t dropped = 0;
    int64_t last[3] = {-1, -1, -1};
    bool order_ok = true;
    auto drain = [&] {
      tele::Event e;
      while (r.pop(&e)) {
        popped++;
        if ((int64_t)e.up_ms <= last[e.a]) order_ok = false;
        last[e.a] = (int64_t)e.up_ms;
      }
      dropped += r.take_dropped();
    };
    for (int k = 0; k < 2000; k++) drain();
    for (auto& x : th) x.join();
    drain();
    printf("popped=%d\ndropped=%u\norder_ok=%d\n", popped, (unsigned)dropped, order_ok ? 1 : 0);
  } else if (!strcmp(s, "window_overruns")) {
    tele::Window w;
    const uint32_t readings[] = {5, 6, 6, 6, 6, 6, 6, 6, 6, 6};
    uint32_t last = readings[0];
    for (uint32_t r : readings) w.add({60000, 40000, 30000, 75.f, 13.f, tele::counter_delta(last, r), 1, 0, 0});
    printf("overruns=%u\n", (unsigned)w.overruns);
  } else if (!strcmp(s, "long_uptime")) {
    char line[tele::kMaxLine];
    CHECK(tele::format_event(line, sizeof line, {1, 2, 4320000000ull, 3}, ev(tele::Ev::kMusic, 1)) > 0, "format");
    for (char* tok = strtok(line, " "); tok; tok = strtok(nullptr, " ")) if (strchr(tok, '=')) printf("%s\n", tok);
  } else if (!strcmp(s, "pattern_spaces")) {
    char line[tele::kMaxLine];
    CHECK(tele::format_event(line, sizeof line, {1, 2, 3, 4},
                             ev(tele::Ev::kPattern, 0, 0, 0, 0, "candy cane twist with a very long name")) > 0, "fmt");
    print_line("line", line);
  } else if (!strcmp(s, "event_lines")) {
    const tele::Event evs[] = {
        ev(tele::Ev::kBoot, 43, 0, 0, 0, "power_on", "streaming"),
        ev(tele::Ev::kLed, 0, 80, 310, -1, "restored"),
        ev(tele::Ev::kAlexa, 1, 50, 0),
        ev(tele::Ev::kSinric, 1),
        ev(tele::Ev::kWifi, 0, 201),
        ev(tele::Ev::kServer, 1),
        ev(tele::Ev::kAudio, 1, 3),
        ev(tele::Ev::kMusic, 1),
        ev(tele::Ev::kPattern, 0, 0, 0, 0, "rings"),
    };
    for (int i = 0; i < 9; i++) {
      char line[tele::kMaxLine], key[8];
      CHECK(tele::format_event(line, sizeof line, {1, 2, 5000, (uint32_t)i}, evs[i]) > 0, "format %d", i);
      snprintf(key, sizeof key, "l%d", i);
      print_line(key, line);
    }
  } else if (!strcmp(s, "boot_first")) {
    char line[tele::kMaxLine];
    CHECK(tele::format_event(line, sizeof line, {1, 2, 3, 4}, ev(tele::Ev::kBoot, 0, -1, 0, 0, "power_on")) > 0, "f");
    print_line("line", line);
  } else if (!strcmp(s, "pacer")) {
    // (linked, status due) per one-second tick -> events allowed . status allowed
    struct Tick { bool linked, status_due; };
    const Tick ticks[] = {{false, false}, {false, true}, {true, false}, {true, true}};
    printf("plan=");
    for (const Tick& k : ticks) {
      const tele::SendPlan sp = tele::send_plan(k.linked, k.status_due);
      printf("%s%d.%d", &k == ticks ? "" : ",", sp.events, sp.status ? 1 : 0);
    }
    printf("\n");
  } else if (!strcmp(s, "too_small")) {
    char line[16];
    printf("n=%d\n", tele::format_event(line, sizeof line, {1, 2, 3, 4}, ev(tele::Ev::kPattern, 0, 0, 0, 0, "rings")));
  } else {
    CHECK(false, "unknown scenario %s", s);
  }
  return 0;
}
