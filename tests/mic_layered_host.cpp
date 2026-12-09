// Host driver for Arduino/music_layered/mic_hops.h (and, in Task 4, the other mic glue). Usage:
// mic_layered_host <mode>; key=value lines out, parsed by tests/test_mic_layered.py.
//   hops  stdin lines: "start <pos>" | "hop <t_end_us> <gap> <counted> <raw0>" (raw0 fills the whole hop)
//   gain  100 hops of a -50 dBFS tone through MicHopper -> FrontConsumer (live gen 1)
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "mic_hops.h"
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

int main(int argc, char** argv) {
  if (argc < 2) return 1;
  if (!strcmp(argv[1], "hops")) return run_hops();
  if (!strcmp(argv[1], "gain")) return run_gain();
  return 1;
}
