#pragma once
#include <stdint.h>

inline int64_t sim_now_us = 0;
inline int64_t esp_timer_get_time() { return sim_now_us; }
