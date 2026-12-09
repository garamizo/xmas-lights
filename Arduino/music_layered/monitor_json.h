// monitor_json.h -- the monitor page's JSON, the viewer table and the mic streaming stage rule. Host-compilable
// (tests/mic_layered_host.cpp); the stats part is portal::stats_json from portal_core.cpp, unchanged.
#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "portal_core.h"

namespace layered {

// Most records one WebSocket send carries (Task 6's sender batches up to this many; the state alone always fits).
constexpr int kMaxRecordsPerSend = 16;

struct ShowInfo {
  char pattern[24];
  bool music, live;
  float bpm;
  uint32_t bursts;
  int power, level, bright;
  char led[12];
  bool sinric;
  float silence_dbfs;  // the build's SILENCE_DBFS (the page's silence-gate tick)
  bool capturing;
  uint32_t overruns, missed, init_failures, restarts;
  float front_ms, back_ms;
  char err[48];
};

namespace detail {

// A JSON string body from a fixed char array: stops at the NUL or the array's end; '"', '\\' and control or
// non-ASCII bytes become '_', so the result is always valid JSON.
template <size_t N>
inline void clip(char (&dst)[N + 1], const char (&src)[N]) {
  size_t i = 0;
  for (; i < N && src[i]; i++) {
    const unsigned char c = (unsigned char)src[i];
    dst[i] = (c < 0x20 || c > 0x7e || c == '"' || c == '\\') ? '_' : (char)c;
  }
  dst[i] = 0;
}

inline double fin(float v) { return std::isfinite(v) ? (double)v : 0.0; }

}  // namespace detail

// stats_json(...) into buf, then ",\"layered\":{...}}" replacing its final '}'. Returns the length, or 0
// (buf "") if it does not fit.
inline size_t monitor_json(char* buf, size_t cap, const portal::Snapshot& s, const portal::Record* r, int n,
                           const portal::BoardStats& b, const ShowInfo& li) {
  const size_t len = portal::stats_json(buf, cap, s, r, n, b);
  if (len == 0 || buf[len - 1] != '}') {
    if (cap) buf[0] = 0;
    return 0;
  }
  char pat[sizeof li.pattern + 1], led[sizeof li.led + 1], err[sizeof li.err + 1];
  detail::clip(pat, li.pattern);
  detail::clip(led, li.led);
  detail::clip(err, li.err);
  const char* tf[2] = {"false", "true"};
  const int m = snprintf(
      buf + len - 1, cap - (len - 1),
      ",\"layered\":{\"pattern\":\"%s\",\"music\":%s,\"live\":%s,\"bpm\":%.1f,\"bursts\":%u,\"power\":%d,"
      "\"level\":%d,\"bright\":%d,\"led\":\"%s\",\"sinric\":%s,\"silence_dbfs\":%.1f,\"mic\":{\"capturing\":%s,"
      "\"overruns\":%u,\"missed\":%u,\"init_failures\":%u,\"restarts\":%u,\"front_ms\":%.2f,\"back_ms\":%.2f,"
      "\"err\":\"%s\"}}}",
      pat, tf[li.music], tf[li.live], detail::fin(li.bpm), (unsigned)li.bursts, li.power, li.level, li.bright, led,
      tf[li.sinric], detail::fin(li.silence_dbfs), tf[li.capturing], (unsigned)li.overruns, (unsigned)li.missed,
      (unsigned)li.init_failures, (unsigned)li.restarts, detail::fin(li.front_ms), detail::fin(li.back_ms), err);
  if (m < 0 || (size_t)m >= cap - (len - 1)) {
    buf[0] = 0;
    return 0;
  }
  return len - 1 + (size_t)m;
}

// Up to 2 WebSocket viewer fds.
class Viewers {
 public:
  static constexpr int kMax = 2;
  bool add(int fd) {  // false: full (the caller closes it with 1013); a known fd is a no-op true
    for (int i = 0; i < n_; i++)
      if (fd_[i] == fd) return true;
    if (n_ == kMax) return false;
    fd_[n_++] = fd;
    return true;
  }
  void remove(int fd) {  // on close or a failed send; unknown fds ignored
    for (int i = 0; i < n_; i++)
      if (fd_[i] == fd) {
        fd_[i] = fd_[--n_];
        return;
      }
  }
  int count() const { return n_; }
  int at(int i) const { return fd_[i]; }

 private:
  int fd_[kMax] = {};
  int n_ = 0;
};

// True once all three have happened (any order): the server is up, the LEDs reached full brightness and the back
// half processed a mic hop (snapshot.processed != 0). The offline LED gate can ramp at ~63 s without WiFi, so full
// brightness alone does not imply the network stages.
inline bool streaming_due(bool server_up, bool full_bright, bool hop_processed) {
  return server_up && full_bright && hop_processed;
}

}  // namespace layered
