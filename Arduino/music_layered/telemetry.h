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

enum class Ev : uint8_t { kBoot, kLed, kAlexa, kSinric, kWifi, kServer, kAudio, kMusic, kPattern, kMic, kPowerStore };

// What one second's send may contain: at most kLinesPerTick lines, the status line (when due) among them. While
// lwIP looks up the PC's hardware address (after boot, after each reconnect, or when its entry expires) it holds
// only 3 packets (ARP_QUEUE_LEN) and refuses the rest (sendto fails, counted in sendfail); on a LAN the lookup ends
// within milliseconds, so a second that never sends more than 3 lines loses none to it, whenever it happens. A full
// event ring drains in about 11 s.
struct SendPlan {
  int events;
  bool status;
};

constexpr int kLinesPerTick = 3;

inline SendPlan send_plan(bool linked, bool status_due) {
  if (!linked) return {0, false};
  return {kLinesPerTick - (status_due ? 1 : 0), status_due};
}

// Fields by kind (formatted as):
//   boot     text reset reason, text2 previous boot's furthest stage, a its saved up_s; b = -1: no previous boot
//            (rr= prev_stage= prev_up=)
//   led      text decision, a power 0/1, b level 0..100, c / d power / level callback ms after connect, -1 none
//            (why= power= level= pwr_ms= lvl_ms=)
//   alexa    a power, b level, c in the restore window, text power/level/blocked_on (power= level= win= cmd=)
//   power    text load/save/failed/unavailable, a stored or requested power, -1 unknown (op= power=)
//   sinric   a connected (link=)
//   wifi     a connected; connected: b RSSI, c channel (link=1 rssi= ch=); lost: b IDF reason (link=0 reason=)
//   server   a started (ok=)
//   audio    a live, b session generation (live= gen=)
//   music    a on (on=)
//   pattern  text name (name=)
//   mic      a 1 ok / 0 failed / 2 restart (ok=1 | ok=0 step= err= | restart=1); failed: text a short step id
//            (<= 12 chars: new_channel, init_std, pulldown, callbacks, enable, fake), b the esp_err_t as a number.
//            Event::text (24) and text2 (16) are too short for IDF names such as i2s_channel_register_event_callback
//            or ESP_ERR_INVALID_STATE; the serial line keeps the full names.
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

// One failure event per distinct (step, err) until the next success: a retry loop failing the same way every 5 s
// would otherwise flood the 32-deep event ring.
class MicEventFilter {
 public:
  bool on_failure(const char* step, int err) {
    if (have_ && err == err_ && !strncmp(step, step_, sizeof step_ - 1)) return false;
    snprintf(step_, sizeof step_, "%s", step);
    err_ = err;
    have_ = true;
    return true;
  }
  void on_success() { have_ = false; }

 private:
  char step_[16] = "";
  int err_ = 0;
  bool have_ = false;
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
  float age_p95_ms = 0;  // this second's 95th percentile of the mic hop-to-draw age
  uint32_t hops = 0;                // hops the tracker processed this second
  float front_ms = 0, back_ms = 0;  // this second's mean time of each tracker half per hop (0 without hops)
};

// The status line's window: every second of it, not a sample of the last one.
struct Window {
  int n = 0;
  uint32_t heap_min_10s = 0, largest_min = 0, heap_min_all = 0;
  float fps_min = 0, fps_mean = 0, frame_max_ms = 0, send_max_ms = 0, age_p95_max_ms = 0;
  uint32_t overruns = 0, queue_peak_max = 0, bursts = 0;
  int hop_secs = 0;                   // seconds that saw hops
  float front_sum = 0, back_sum = 0;  // their per-second means, summed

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
    if (s.age_p95_ms > age_p95_max_ms) age_p95_max_ms = s.age_p95_ms;
    if (s.queue_peak > queue_peak_max) queue_peak_max = s.queue_peak;
    overruns += s.overruns;
    bursts += s.bursts;
    if (s.hops) front_sum += s.front_ms, back_sum += s.back_ms, hop_secs++;
    n++;
  }
  // The tracker halves' mean hop times over the seconds that saw hops (a mic dropout does not pull them down);
  // 0 when none did.
  float front_mean() const { return hop_secs ? front_sum / hop_secs : 0.f; }
  float back_mean() const { return hop_secs ? back_sum / hop_secs : 0.f; }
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

// The microphone's numbers at the status line. mic: 1 capturing, 0 not. disc: the window's delta of discontinuities
// (not the since-boot count). front_ms/back_ms: the two tracker halves' means over the window's seconds that saw
// hops (Window::front_mean/back_mean). The line's `age` is the window's worst one-second p95 (Window::age_p95_max_ms).
struct MicNow {
  int mic;
  float lvl, gain;
  uint32_t disc;
  float front_ms, back_ms;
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

namespace detail {

// Status-only numbers are bounded to their field's real domain, so the line provably fits kMaxLine whatever the
// board reports or has accumulated (drop and sendfail grow without bound while the relay is unreachable): counters
// saturate (sat), floats and ints clamp to [lo, hi] (NaN prints as 0, inside every float range below).
inline unsigned sat(uint32_t v, uint32_t max = 99999u) { return v > max ? (unsigned)max : (unsigned)v; }
inline double clampf(float v, float lo, float hi) { return v != v ? 0.0 : (v > hi ? hi : (v < lo ? lo : (double)v)); }
inline int clampi(int v, int lo, int hi) { return v > hi ? hi : (v < lo ? lo : v); }

}  // namespace detail

// Return the length, or -1 if the line would not fit in `cap` (or kMaxLine). Domains: rssi -128..0 dBm, tx -1 (query
// failed)..30 dBm, heap numbers up to 999999 B (the ESP32 has 520 KB of RAM), 0/1 flags, level 0..100, cap 0..255,
// bpm and fps 0..999.9, frame and send times 0..9999.9 ms, counters up to 99999, qpeak up to 99 (the frame queue
// holds 4), lvl -120 (the tracker's floor)..20 dBFS, gain -99.9..99.9 dB, front/back 0..999.99 ms, age 0..99999 ms;
// the pattern name at most 23 characters. With them the widest possible line (UINT64_MAX uptime, UINT32_MAX boot and
// line numbers, every other field at its widest form) is 389 bytes: tests/test_telemetry.py measures it.
inline int format_status(char* out, size_t cap, const Header& h, const Now& s, const Window& w,
                         const MicNow& m) {
  using namespace detail;
  Out o{out, cap};
  char pat[24];
  header(o, 's', h);
  o.add(" rssi=%d tx=%.1f heap=%u heapmin=%u big=%u sinric=%d power=%d level=%d cap=%d live=%d music=%d bpm=%.1f",
        clampi(s.rssi, -128, 0), clampf(s.tx_dbm, -1.f, 30.f), sat(w.heap_min_10s, 999999u),
        sat(w.heap_min_all, 999999u), sat(w.largest_min, 999999u), clampi(s.sinric, 0, 1), clampi(s.power, 0, 1),
        clampi(s.level, 0, 100), clampi(s.cap, 0, 255), clampi(s.live, 0, 1), clampi(s.music, 0, 1),
        clampf(s.bpm, 0.f, 999.9f));
  o.add(" pat=%s fps=%.1f fpsmin=%.1f fmax=%.1f over=%u qpeak=%u bursts=%u sendms=%.1f drop=%u sendfail=%u",
        clean(s.pattern, pat), clampf(w.fps_mean, 0.f, 999.9f), clampf(w.fps_min, 0.f, 999.9f),
        clampf(w.frame_max_ms, 0.f, 9999.9f), sat(w.overruns), sat(w.queue_peak_max, 99u), sat(w.bursts),
        clampf(w.send_max_ms, 0.f, 9999.9f), sat(s.dropped), sat(s.send_failed));
  o.add(" mic=%d lvl=%.1f gain=%.1f disc=%u front=%.2f back=%.2f age=%.0f", clampi(m.mic, 0, 1),
        clampf(m.lvl, -120.f, 20.f), clampf(m.gain, -99.9f, 99.9f), sat(m.disc), clampf(m.front_ms, 0.f, 999.99f),
        clampf(m.back_ms, 0.f, 999.99f), clampf(w.age_p95_max_ms, 0.f, 99999.f));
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
    case Ev::kAlexa:
      o.add(" ev=alexa power=%d level=%d win=%d cmd=%s", (int)e.a, (int)e.b, (int)e.c, detail::clean(e.text, t1));
      break;
    case Ev::kPowerStore:
      o.add(" ev=power op=%s power=%d", detail::clean(e.text, t1), (int)e.a);
      break;
    case Ev::kSinric: o.add(" ev=sinric link=%d", (int)e.a); break;
    case Ev::kWifi:
      if (e.a) o.add(" ev=wifi link=1 rssi=%d ch=%d", (int)e.b, (int)e.c);
      else o.add(" ev=wifi link=0 reason=%d", (int)e.b);
      break;
    case Ev::kServer: o.add(" ev=server ok=%d", (int)e.a); break;
    case Ev::kAudio: o.add(" ev=audio live=%d gen=%d", (int)e.a, (int)e.b); break;
    case Ev::kMusic: o.add(" ev=music on=%d", (int)e.a); break;
    case Ev::kPattern: o.add(" ev=pattern name=%s", detail::clean(e.text, t1)); break;
    case Ev::kMic:
      if (e.a == 1) o.add(" ev=mic ok=1");
      else if (e.a == 2) o.add(" ev=mic restart=1");
      else o.add(" ev=mic ok=0 step=%s err=%d", detail::clean(e.text, t1), (int)e.b);
      break;
  }
  return o.done();
}

}  // namespace tele
