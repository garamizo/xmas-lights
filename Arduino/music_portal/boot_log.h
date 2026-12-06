// boot_log.h -- a ring of the last boots (reset reason, how far each boot got, how long it ran), kept in NVS by
// the sketch so a board that keeps resetting on the tree's supply can say why after it is plugged into USB.
// Host-compilable (no Arduino/IDF includes); reasons are esp_reset_reason_t values.
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace portal {

enum class BootStage : uint8_t { kBooted, kWifiStarting, kWifiConnected, kServerUp, kFullBrightness, kStreaming };

struct BootRecord {
  uint32_t seq;     // 1, 2, ...; 0: empty
  uint8_t reason;   // esp_reset_reason_t of this boot
  uint8_t stage;    // the furthest BootStage this boot reached
  uint16_t up_s;    // seconds this boot ran, as last saved
};

constexpr int kBootLogDepth = 16;

struct BootLog {  // stored as one NVS blob; rec[seq % kBootLogDepth]
  uint32_t next_seq;
  BootRecord rec[kBootLogDepth];
};

// Starts this boot's record (stage kBooted, 0 s), replacing the oldest. Returns it.
BootRecord& boot_log_start(BootLog& log, uint8_t reason);

// One line per recorded boot, oldest first ("boot 12: reset BROWNOUT, reached server up, ran 37 s"); the newest
// is marked "(this boot)". Records that do not fit their slot (a damaged blob) are skipped. Returns the length.
size_t boot_log_format(const BootLog& log, char* buf, size_t cap);

const char* reset_reason_name(uint8_t reason);

}  // namespace portal
