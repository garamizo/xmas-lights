// The Sinric task publishes accepted power changes. The draw loop owns Preferences, including the
// boot log in the same namespace, and saves only the latest value. Never write flash in a callback.
#pragma once
#include <atomic>
#include <stdint.h>

class PowerStore {
 public:
  enum class Result { kIdle, kSaved, kFailed };

  // -1 means no usable value yet. Keep the original first-boot behaviour in that case.
  template <class Prefs>
  int load(Prefs& prefs) {
    const uint8_t value = prefs.getUChar("power", 255);
    saved_ = value <= 1 ? value : -1;
    return saved_;
  }

  void request(bool power) { requested_ = power; }

  template <class Prefs>
  Result flush(Prefs& prefs, int64_t now_us, int& power) {
    power = requested_.load();
    if (power < 0 || power == saved_ || now_us < retry_us_) return Result::kIdle;
    if (prefs.putUChar("power", power) != 1) {
      retry_us_ = now_us + 5000000;
      return Result::kFailed;
    }
    saved_ = power;
    return Result::kSaved;
  }

 private:
  std::atomic<int> requested_{-1};
  int saved_ = -1;
  int64_t retry_us_ = 0;
};
