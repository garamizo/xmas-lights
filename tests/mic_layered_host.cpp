// Host driver for Arduino/music_layered/mic_hops.h (and, in Task 4, the other mic glue). Usage:
// mic_layered_host <mode>; key=value lines out, parsed by tests/test_mic_layered.py.
//   hops  stdin lines: "start <pos>" | "hop <t_end_us> <gap> <counted> <raw0>" (raw0 fills the whole hop)
//   json <basic|widest|state|small>  monitor_json into a buffer: prints "len=<n>" then the JSON line
//   stage  streaming_due for all 8 input combinations
//   viewers  the Viewers table through its lifecycle, one "step ..." line per operation
//   gain  100 hops of a -50 dBFS tone through MicHopper -> FrontConsumer (live gen 1)
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "mic_hops.h"
#include "monitor_json.h"
#include "portal_core.h"

static int64_t zero_now() { return 0; }

static int run_hops() {
  layered::MicHopper hopper;
  int32_t raw[music::kHop];
  char cmd[16];
  while (scanf("%15s", cmd) == 1) {
    if (!strcmp(cmd, "start")) {
      unsigned pos;
      if (scanf("%u", &pos) != 1) return 1;
      hopper = layered::MicHopper(pos);
    } else if (!strcmp(cmd, "hop")) {
      long long t;
      int gap;
      unsigned counted;
      long long r0;
      if (scanf("%lld %d %u %lld", &t, &gap, &counted, &r0) != 4) return 1;
      for (int i = 0; i < music::kHop; i++) raw[i] = (int32_t)(uint32_t)r0;
      music::MicHop in{raw, (int64_t)t, gap != 0, counted};
      portal::Hop h;
      hopper.convert(in, &h);
      printf("hop x0=%d xlast=%d gen=%u end_pos=%u lost=%u t_end=%lld arrival=%lld\n", h.x[0], h.x[music::kHop - 1],
             h.gen, h.end_pos, h.lost, (long long)h.t_end_us, (long long)h.arrival_us);
    }
  }
  return 0;
}

static int run_gain() {
  const music::TrackerConfig cfg = layered::tracker_config();
  printf("agc=%d fixed_gain_db=%.1f\n", cfg.agc ? 1 : 0, cfg.fixed_gain_db);
  music::TrackerFront* front = new music::TrackerFront(cfg);
  portal::FrontConsumer fc(front, cfg, zero_now);
  layered::MicHopper hopper;
  const double amp = 32767.0 * pow(10.0, -50.0 / 20.0) * 1.41421356;  // -50 dBFS RMS
  int32_t raw[music::kHop];
  portal::Frame fr{};
  int64_t t = 0;
  for (int n = 0; n < 100; n++) {
    for (int i = 0; i < music::kHop; i++) {
      int s = (int)lrint(amp * sin(2 * M_PI * 440.0 * (n * music::kHop + i) / music::kRate));
      raw[i] = (int32_t)((uint32_t)(int16_t)s << 16);
    }
    t += 10000;
    music::MicHop in{raw, t, false, 0};
    portal::Hop h;
    hopper.convert(in, &h);
    if (!fc.consume(h, 1, &fr)) return 2;
  }
  printf("gain_db=%.2f level_dbfs=%.1f\n", fr.gain_db, fr.level_dbfs);
  return 0;
}

static int run_json(const char* which) {
  portal::Snapshot s{};
  s.gen = 4294967295u, s.processed = 4294967295u, s.level_dbfs = -120.f, s.gain_db = 99.9f, s.contrast = 0.5f,
  s.periodicity = 0.25f, s.strength = 1.f, s.gate = true, s.meter = 3, s.discontinuities = 4294967295u,
  s.full_resets = 4294967295u;
  portal::BoardStats b{};
  b.hop_mean_ms = 9.99f, b.hop_max_ms = 99999.f, b.heap_free = b.heap_min = b.heap_largest = b.stack_free = 4294967295u,
  b.fps = 75.f, b.draw_p99_ms = 999.f, b.draw_max_ms = 99999.f, b.age_p95_ms = 99999.f, b.overruns = 4294967295u,
  b.queue_peak = 4294967295u, b.stale_hops = 4294967295u, b.sends_skipped = 4294967295u,
  b.ring_overflow = 4294967295u, b.rssi = -100, b.lateness_max_ms = 99999.f, b.uptime_s = 4294967295u;
  layered::ShowInfo li{};
  const bool widest = !strcmp(which, "widest");
  if (widest) {
    memset(li.pattern, 'p', sizeof li.pattern);  // no NUL: the whole array is the string
    memset(li.led, 'l', sizeof li.led);
    memset(li.err, 'e', sizeof li.err);
    li.bpm = 999.9f, li.bursts = 4294967295u, li.power = 1, li.level = 100, li.bright = 255;
    li.overruns = li.missed = li.init_failures = li.restarts = 4294967295u;
    li.front_ms = li.back_ms = 9999.99f;
    li.silence_dbfs = -999.9f;
    li.music = li.live = li.sinric = li.capturing = true;
  } else {
    snprintf(li.pattern, sizeof li.pattern, "rin\"gs\\");  // rin"gs\ : escapes must not break the JSON
    snprintf(li.led, sizeof li.led, "restored");
    snprintf(li.err, sizeof li.err, "ESP_ERR_INVALID_STATE");
    li.music = true, li.bpm = 121.3f, li.bursts = 17, li.power = 1, li.level = 80, li.bright = 64;
    li.capturing = true, li.overruns = 2, li.missed = 3, li.init_failures = 4, li.restarts = 5;
    li.front_ms = 2.5f, li.back_ms = 4.25f;
    li.silence_dbfs = -55.5f;
  }
  const int n = !strcmp(which, "state") ? 0 : layered::kMaxRecordsPerSend;
  portal::Record r[layered::kMaxRecordsPerSend];
  for (int i = 0; i < layered::kMaxRecordsPerSend; i++)
    r[i] = portal::Record{4294967295u, 4294967295u - i, widest ? -0.123456f : 0.5f, true, true, 9.9999f, 9.99f};
  static char buf[8192];
  size_t cap = !strcmp(which, "small") ? 200 : 3072;
  memset(buf, 'x', sizeof buf);
  const size_t len = layered::monitor_json(buf, cap, s, r, n, b, li);
  printf("len=%zu strlen=%zu cap=%zu\n%s\n", len, strlen(buf), cap, buf);
  return 0;
}

static int run_stage() {
  for (int m = 0; m < 8; m++) {
    const bool a = m & 1, b = m & 2, c = m & 4;
    printf("stage %d%d%d %d\n", a, b, c, layered::streaming_due(a, b, c) ? 1 : 0);
  }
  return 0;
}

static void vstate(const char* step, const layered::Viewers& v, int ret) {
  printf("step %s ret=%d count=%d fds=", step, ret, v.count());
  for (int i = 0; i < v.count(); i++) printf("%s%d", i ? "," : "", v.at(i));
  printf("\n");
}

static int run_viewers() {
  layered::Viewers v;
  vstate("add5", v, v.add(5));
  vstate("add7", v, v.add(7));
  vstate("add9", v, v.add(9));
  v.remove(5);
  vstate("remove5", v, -1);
  vstate("add9", v, v.add(9));
  v.remove(99);
  vstate("remove99", v, -1);
  v.remove(7);
  vstate("remove7", v, -1);
  vstate("add7", v, v.add(7));
  vstate("add7again", v, v.add(7));
  v.remove(9);
  vstate("remove9", v, -1);
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 2) return 1;
  if (!strcmp(argv[1], "hops")) return run_hops();
  if (!strcmp(argv[1], "gain")) return run_gain();
  if (!strcmp(argv[1], "json") && argc > 2) return run_json(argv[2]);
  if (!strcmp(argv[1], "stage")) return run_stage();
  if (!strcmp(argv[1], "viewers")) return run_viewers();
  return 1;
}
