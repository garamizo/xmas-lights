"""Binary Manchester blink code: 24 slots = 4 preamble + 10 Manchester bits.

Bits b0..b8 are the bulb ID (LSB first), b9 is even parity. Bit 1 = ON OFF, bit 0 = OFF ON.
The firmware encodes with its C++ twin, Arduino/calibrate_xmas_tree_binary/blinkcode.h.
"""
from collections.abc import Sequence

import numpy as np

SLOT_MS = 100
WORD_SLOTS = 24
PREAMBLE = (1, 1, 1, 0)
MAX_BULBS = 512


def encode(bulb_id: int) -> np.ndarray:
    if not 0 <= bulb_id < MAX_BULBS:
        raise ValueError(f"bulb id {bulb_id} outside 0..{MAX_BULBS - 1}")
    bits = [(bulb_id >> k) & 1 for k in range(9)]
    bits.append(sum(bits) % 2)
    slots = list(PREAMBLE)
    for b in bits:
        slots += [1, 0] if b else [0, 1]
    return np.array(slots, dtype=bool)


def decode(slots: Sequence[bool]) -> int | None:
    s = [int(bool(x)) for x in slots]
    if len(s) != WORD_SLOTS or tuple(s[:4]) != PREAMBLE:
        return None
    bits = []
    for a, b in zip(s[4::2], s[5::2]):
        if a == b:
            return None
        bits.append(a)
    if sum(bits) % 2:
        return None
    return sum(b << k for k, b in enumerate(bits[:9]))
