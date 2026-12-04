// C++ twin of src/xmas_lights/blinkcode.py (the decoder); tests/test_blinkcode.py compiles this
// file on the host and checks every word against the Python encoder. Change both together.
#pragma once
#include <stdint.h>

#define SLOT_MS 100
#define WORD_SLOTS 24
#define MAX_BULBS 512

// Bit s is slot s (1 = ON; the sketch shows 1 green, 0 red): preamble ON ON ON OFF, then 9 ID bits (LSB first) and an even
// parity bit, each Manchester-coded as two slots (1 = ON OFF, 0 = OFF ON).
inline uint32_t blink_word(uint16_t id) {
  uint32_t w = 0x7;  // slots 0-2 ON, slot 3 OFF
  uint8_t parity = 0;
  for (int k = 0; k < 10; k++) {
    uint8_t b = k < 9 ? (id >> k) & 1 : parity;
    parity ^= b;
    w |= (uint32_t)(b ? 1 : 2) << (4 + 2 * k);
  }
  return w;
}
