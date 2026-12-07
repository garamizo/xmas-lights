// Telemetry lines for the board relay on the home PC (src/xmas_lights/board_relay.py; spec
// docs/superpowers/specs/2026-12-06-tree-telemetry-design.md). Pure (no Arduino includes), host-tested by
// tests/test_telemetry.py. The sketch owns the socket and the clock; this file formats lines, keeps the 10 s
// window of one-second numbers, and queues events from any task.
//
// One line per UDP datagram, < kMaxLine bytes: a kind letter (s status, e event), then space-separated
// key=value pairs, values never containing spaces. Every line starts id= (random per boot), b= (boot log
// sequence, 0 without NVS), up= (uptime ms, 64-bit), n= (line number within the boot).
#pragma once
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

namespace tele {

constexpr int kMaxLine = 400;

enum class Ev : uint8_t { kBoot, kLed, kAlexa, kSinric, kWifi, kServer, kAudio, kMusic, kPattern };

// What one second's send may contain. lwIP keeps only 3 packets (ARP_QUEUE_LEN) while it looks up the PC's
// hardware address and drops the rest without an error (sendto still succeeds), and the lookup starts again on
// every new link. So the first second of a link (boot, and each reconnect: `link_gen` counts the WiFi "got IP"
// events, so a reconnect between two ticks counts too) sends one line, the status line if due, else one event;
// later seconds send up to kMaxEvents events, then the status line if due.
struct SendPlan {
  int events;
  bool status;
};

struct SendPacer {
  static constexpr int kMaxEvents = 8;
  uint32_t gen = 0;  // the link generation the address lookup has been started for; 0: none

  SendPlan plan(bool linked, uint32_t link_gen, bool status_due) {
    if (!linked) return {0, false};
    if (link_gen != gen) {
      gen = link_gen;
      return {status_due ? 0 : 1, status_due};
    }
    return {kMaxEvents, status_due};
  }
};

// Fields by kind (formatted as):
//   boot     text reset reason, text2 previous boot's furthest stage, a its saved up_s; b = -1: no previous boot
//            (rr= prev_stage= prev_up=)
//   led      text decision, a power 0/1, b level 0..100, c / d power / level callback ms after connect, -1 none
//            (why= power= level= pwr_ms= lvl_ms=)
//   alexa    a power, b level, c in the restore window (power= level= win=)
//   sinric   a connected (link=)
//   wifi     a connected; connected: b RSSI, c channel (link=1 rssi= ch=); lost: b IDF reason (link=0 reason=)
//   server   a started (ok=)
//   audio    a live, b session generation (live= gen=)
//   music    a on (on=)
//   pattern  text name (name=)
struct Event {
  uint64_t up_ms;
  Ev ev;
  int32_t a, b, c, d;
  char text[24], text2[16];
};

// Fixed-size queue of events from any task; full: the oldest is dropped and counted. Every operation holds
// `lock` for its whole body and does nothing but copy inside it. Lock: lock() / unlock().
template <class Lock>
struct EventRing {
  static constexpr int kDepth = 32;
  Lock lock;

  void push(const Event& e) {
    lock.lock();
    if (count_ == kDepth) {
      head_ = (head_ + 1) % kDepth;
      count_--;
      dropped_++;
    }
    buf_[(head_ + count_) % kDepth] = e;
    count_++;
    lock.unlock();
  }

  bool pop(Event* out) {
    lock.lock();
    const bool any = count_ > 0;
    if (any) {
      *out = buf_[head_];
      head_ = (head_ + 1) % kDepth;
      count_--;
    }
    lock.unlock();
    return any;
  }

  uint32_t take_dropped() {
    lock.lock();
    const uint32_t d = dropped_;
    dropped_ = 0;
    lock.unlock();
    return d;
  }

 private:
  Event buf_[kDepth];
  int head_ = 0, count_ = 0;
  uint32_t dropped_ = 0;
};

// The increase of a since-boot counter since the last reading (unsigned: wraps correctly); updates `last`.
inline uint32_t counter_delta(uint32_t& last, uint32_t now) {
  const uint32_t d = now - last;
  last = now;
  return d;
}

// One second of board numbers (overruns: this second's increase; send_ms: time spent sending this second).
struct Second {
  uint32_t heap, heap_min, largest;
  float fps, frame_max_ms;
  uint32_t overruns, queue_peak, bursts;
  float send_ms;
};

// The status line's window: every second of it, not a sample of the last one.
struct Window {
  int n = 0;
  uint32_t heap_min_10s = 0, largest_min = 0, heap_min_all = 0;
  float fps_min = 0, fps_mean = 0, frame_max_ms = 0, send_max_ms = 0;
  uint32_t overruns = 0, queue_peak_max = 0, bursts = 0;

  void add(const Second& s) {
    if (n == 0) {
      heap_min_10s = s.heap, largest_min = s.largest, heap_min_all = s.heap_min, fps_min = s.fps;
    } else {
      if (s.heap < heap_min_10s) heap_min_10s = s.heap;
      if (s.largest < largest_min) largest_min = s.largest;
      if (s.heap_min < heap_min_all) heap_min_all = s.heap_min;
      if (s.fps < fps_min) fps_min = s.fps;
    }
    fps_mean = (fps_mean * n + s.fps) / (n + 1);
    if (s.frame_max_ms > frame_max_ms) frame_max_ms = s.frame_max_ms;
    if (s.send_ms > send_max_ms) send_max_ms = s.send_ms;
    if (s.queue_peak > queue_peak_max) queue_peak_max = s.queue_peak;
    overruns += s.overruns;
    bursts += s.bursts;
    n++;
  }
  void reset() { *this = Window{}; }
};

struct Header {
  uint32_t id, boot;
  uint64_t up_ms;
  uint32_t n;
};

// The board's state at the status line.
struct Now {
  int rssi;
  float tx_dbm;
  int sinric, power, level, cap, live, music;
  float bpm;
  const char* pattern;
  uint32_t dropped, send_failed;
};

namespace detail {

struct Out {  // appends with snprintf; ok turns false for good once anything does not fit
  char* p;
  size_t cap, len = 0;
  bool ok = true;
  void add(const char* fmt, ...) __attribute__((format(printf, 2, 3))) {
    if (!ok) return;
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(p + len, cap - len, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= cap - len) ok = false;
    else len += (size_t)n;
  }
  int done() const { return ok && len < (size_t)kMaxLine ? (int)len : -1; }
};

// A text value: at most 23 characters, anything but printable non-space non-'=' becomes '_', empty is '-'.
inline const char* clean(const char* s, char (&buf)[24]) {
  size_t i = 0;
  for (; s && s[i] && i < sizeof buf - 1; i++) buf[i] = (s[i] > ' ' && s[i] <= '~' && s[i] != '=') ? s[i] : '_';
  buf[i] = 0;
  return i ? buf : "-";
}

inline void header(Out& o, char kind, const Header& h) {
  o.add("%c id=%08x b=%u up=%llu n=%u", kind, (unsigned)h.id, (unsigned)h.boot, (unsigned long long)h.up_ms,
        (unsigned)h.n);
}

inline void ms_or_dash(Out& o, const char* key, int32_t v) {
  if (v < 0) o.add(" %s=-", key);
  else o.add(" %s=%d", key, (int)v);
}

}  // namespace detail

// Return the length, or -1 if the line would not fit in `cap` (or kMaxLine).
inline int format_status(char* out, size_t cap, const Header& h, const Now& s, const Window& w) {
  detail::Out o{out, cap};
  char pat[24];
  detail::header(o, 's', h);
  o.add(" rssi=%d tx=%.1f heap=%u heapmin=%u big=%u sinric=%d power=%d level=%d cap=%d live=%d music=%d bpm=%.1f",
        s.rssi, s.tx_dbm, (unsigned)w.heap_min_10s, (unsigned)w.heap_min_all, (unsigned)w.largest_min, s.sinric,
        s.power, s.level, s.cap, s.live, s.music, s.bpm);
  o.add(" pat=%s fps=%.1f fpsmin=%.1f fmax=%.1f over=%u qpeak=%u bursts=%u sendms=%.1f drop=%u sendfail=%u",
        detail::clean(s.pattern, pat), w.fps_mean, w.fps_min, w.frame_max_ms, (unsigned)w.overruns,
        (unsigned)w.queue_peak_max, (unsigned)w.bursts, w.send_max_ms, (unsigned)s.dropped,
        (unsigned)s.send_failed);
  return o.done();
}

inline int format_event(char* out, size_t cap, const Header& h, const Event& e) {
  detail::Out o{out, cap};
  char t1[24], t2[24];
  detail::header(o, 'e', h);
  switch (e.ev) {
    case Ev::kBoot:
      o.add(" ev=boot rr=%s", detail::clean(e.text, t1));
      if (e.b < 0) o.add(" prev_stage=- prev_up=-");
      else o.add(" prev_stage=%s prev_up=%d", detail::clean(e.text2, t2), (int)e.a);
      break;
    case Ev::kLed:
      o.add(" ev=led why=%s power=%d level=%d", detail::clean(e.text, t1), (int)e.a, (int)e.b);
      detail::ms_or_dash(o, "pwr_ms", e.c);
      detail::ms_or_dash(o, "lvl_ms", e.d);
      break;
    case Ev::kAlexa: o.add(" ev=alexa power=%d level=%d win=%d", (int)e.a, (int)e.b, (int)e.c); break;
    case Ev::kSinric: o.add(" ev=sinric link=%d", (int)e.a); break;
    case Ev::kWifi:
      if (e.a) o.add(" ev=wifi link=1 rssi=%d ch=%d", (int)e.b, (int)e.c);
      else o.add(" ev=wifi link=0 reason=%d", (int)e.b);
      break;
    case Ev::kServer: o.add(" ev=server ok=%d", (int)e.a); break;
    case Ev::kAudio: o.add(" ev=audio live=%d gen=%d", (int)e.a, (int)e.b); break;
    case Ev::kMusic: o.add(" ev=music on=%d", (int)e.a); break;
    case Ev::kPattern: o.add(" ev=pattern name=%s", detail::clean(e.text, t1)); break;
  }
  return o.done();
}

}  // namespace tele
