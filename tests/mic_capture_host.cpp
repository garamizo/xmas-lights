// Host driver for Arduino/music_layered/mic_capture_core.h: a scripted MicDriver over a fake clock. Usage:
// mic_capture_host [fake_failures] < script. Script lines:
//   dma <samples> <t_us>                  SampleClock::on_dma (the ISR's stamp)
//   drop <samples>                        SampleClock::on_drop (the driver's queue overflowed)
//   read <n> <ok|timeout|error> <elapsed_us>  the next read(): n samples (values of a running sequence), the
//                                         fake clock advances elapsed_us (an empty queue: timeout after 50 ms,
//                                         as a silent channel on the board)
//   init <ok|fail>                        the next start() result (an empty queue: ok)
//   advance <us>                          the fake clock moves on
//   step | steps <k>                      MicCapture::step()
// Each step prints `<step> t_end= gap= lost= init_fail= restarts= yields= read_errors= cap= init= first= last=
// gap_lost= t=` (gap_lost: gap_lost_samples(previous hop end, t_end, lost) on a gap hop, else 0; t: the fake
// clock after the step); start/stop print `start t=<us>` / `stop t=<us>`, the sleeps `sleep <ms|tick>`.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <deque>

#include "mic_capture_core.h"

namespace {

struct Read {
  int n;
  music::MicRead r;
  int64_t elapsed_us;
};

class ScriptDriver : public music::MicDriver {
 public:
  explicit ScriptDriver(music::SampleClock& clock) : clock_(clock) {}
  music::MicInit start() override {
    printf("start t=%lld\n", (long long)t);
    bool ok = true;
    if (!inits.empty()) {
      ok = inits.front();
      inits.pop_front();
    }
    if (!ok) return {false, "i2s_channel_enable", "enable", 259};
    clock_.reset();  // as the board: the clock restarts before enabling
    return {true, "", "", 0};
  }
  void stop() override { printf("stop t=%lld\n", (long long)t); }
  music::MicRead read(int32_t* dst, int samples, int* got, int* err) override {
    Read r{0, music::MicRead::kTimeout, 50000};
    if (!reads.empty()) {
      r = reads.front();
      reads.pop_front();
    }
    if (r.n > samples) {
      fprintf(stderr, "FAIL: script read %d > %d requested\n", r.n, samples);
      exit(1);
    }
    for (int i = 0; i < r.n; i++) dst[i] = seq++;
    *got = r.n;
    *err = r.r == music::MicRead::kOk ? 0 : r.r == music::MicRead::kTimeout ? 263 : 258;
    t += r.elapsed_us;
    return r.r;
  }
  int64_t now_us() override { return t; }
  void sleep_ms(int ms) override {
    printf("sleep %d\n", ms);
    t += (int64_t)ms * 1000;
  }
  void sleep_tick() override {
    printf("sleep tick\n");
    t += 1000;
  }

  int64_t t = 0;
  int32_t seq = 0;
  std::deque<Read> reads;
  std::deque<bool> inits;

 private:
  music::SampleClock& clock_;
};

const char* step_name(music::MicStep s) {
  switch (s) {
    case music::MicStep::kHop: return "hop";
    case music::MicStep::kIdle: return "idle";
    case music::MicStep::kInitOk: return "init_ok";
    case music::MicStep::kInitFailed: return "init_failed";
    case music::MicStep::kUnavailable: return "unavailable";
    case music::MicStep::kRestart: return "restart";
  }
  return "?";
}

}  // namespace

int main(int argc, char** argv) {
  const int fake = argc > 1 ? atoi(argv[1]) : 0;
  music::SampleClock clock;
  ScriptDriver drv(clock);
  music::MicCapture cap(drv, clock, fake);
  bool have_prev = false;
  int64_t prev_end = 0;

  auto do_step = [&]() {
    music::MicHop h{};
    const music::MicStep s = cap.step(&h);
    const bool hop = s == music::MicStep::kHop;
    uint32_t gap_lost = 0;
    if (hop && h.gap && have_prev) gap_lost = music::gap_lost_samples(prev_end, h.t_end_us, h.counted_lost);
    if (hop) {
      have_prev = true;
      prev_end = h.t_end_us;
    }
    const music::MicCounters c = cap.counters();
    printf("%s t_end=%lld gap=%d lost=%u init_fail=%u restarts=%u yields=%u read_errors=%u cap=%d init=%s "
           "first=%d last=%d gap_lost=%u t=%lld\n",
           step_name(s), hop ? (long long)h.t_end_us : 0LL, hop && h.gap ? 1 : 0, hop ? h.counted_lost : 0u,
           c.init_failures, c.restarts, c.yields, c.read_errors, cap.capturing(drv.now_us()) ? 1 : 0,
           cap.last_init().id, hop ? (int)h.raw[0] : 0, hop ? (int)h.raw[music::kHop - 1] : 0, gap_lost,
           (long long)drv.now_us());
  };

  char line[256];
  while (fgets(line, sizeof line, stdin)) {
    char cmd[32] = "", a[32] = "", b[32] = "", d[32] = "";
    const int n = sscanf(line, "%31s %31s %31s %31s", cmd, a, b, d);
    if (n <= 0) continue;
    if (!strcmp(cmd, "dma") && n == 3) {
      clock.on_dma((uint32_t)atoi(a), atoll(b));
    } else if (!strcmp(cmd, "drop") && n == 2) {
      clock.on_drop((uint32_t)atoi(a));
    } else if (!strcmp(cmd, "read") && n == 4) {
      music::MicRead r = music::MicRead::kOk;
      if (!strcmp(b, "timeout")) {
        r = music::MicRead::kTimeout;
      } else if (!strcmp(b, "error")) {
        r = music::MicRead::kError;
      } else if (strcmp(b, "ok")) {
        fprintf(stderr, "FAIL: read kind %s\n", b);
        return 1;
      }
      drv.reads.push_back({atoi(a), r, atoll(d)});
    } else if (!strcmp(cmd, "init") && n == 2) {
      drv.inits.push_back(!strcmp(a, "ok"));
    } else if (!strcmp(cmd, "advance") && n == 2) {
      drv.t += atoll(a);
    } else if (!strcmp(cmd, "step") && n == 1) {
      do_step();
    } else if (!strcmp(cmd, "steps") && n == 2) {
      for (int i = atoi(a); i > 0; i--) do_step();
    } else {
      fprintf(stderr, "FAIL: bad script line: %s", line);
      return 1;
    }
  }
  return 0;
}
