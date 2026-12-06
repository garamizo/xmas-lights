// boot_log.cpp -- see boot_log.h.
#include "boot_log.h"

#include <stdio.h>
#include <string.h>

namespace portal {

const char* reset_reason_name(uint8_t r) {  // esp_reset_reason_t (the sketch static_asserts the values)
  switch (r) {
    case 1: return "power on";
    case 2: return "external pin";
    case 3: return "software restart";
    case 4: return "PANIC (crash)";
    case 5: return "interrupt watchdog";
    case 6: return "task watchdog";
    case 7: return "other watchdog";
    case 8: return "deep sleep";
    case 9: return "BROWNOUT";
    default: return "unknown";
  }
}

static const char* stage_name(uint8_t s) {
  static const char* const kNames[] = {"booted", "WiFi starting", "WiFi connected", "server up", "full brightness",
                                       "streaming"};
  return s < sizeof kNames / sizeof kNames[0] ? kNames[s] : "?";
}

BootRecord& boot_log_start(BootLog& log, uint8_t reason) {
  if (log.next_seq == 0) log.next_seq = 1;
  const uint32_t seq = log.next_seq++;
  BootRecord& r = log.rec[seq % kBootLogDepth];
  r = BootRecord{seq, reason, (uint8_t)BootStage::kBooted, 0};
  return r;
}

size_t boot_log_format(const BootLog& log, char* buf, size_t cap) {
  size_t n = 0;
  if (cap) buf[0] = 0;
  const uint32_t last = log.next_seq ? log.next_seq - 1 : 0;
  const uint32_t first = last >= (uint32_t)kBootLogDepth ? last - kBootLogDepth + 1 : 1;
  for (uint32_t seq = first; seq <= last && seq != 0; seq++) {
    const BootRecord& r = log.rec[seq % kBootLogDepth];
    if (r.seq != seq) continue;  // empty or damaged
    if (n >= cap) break;
    const int w = snprintf(buf + n, cap - n, "boot %u: reset %s, reached %s, ran %u s%s\n", (unsigned)seq,
                           reset_reason_name(r.reason), stage_name(r.stage), (unsigned)r.up_s,
                           seq == last ? " (this boot)" : "");
    if (w < 0) break;
    n += (size_t)w < cap - n ? (size_t)w : cap - n - 1;
  }
  return n;
}

}  // namespace portal
