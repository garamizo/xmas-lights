import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from xmas_lights.blinkcode import MAX_BULBS, SLOT_MS, WORD_SLOTS, decode, encode

FIRMWARE = Path(__file__).parents[1] / "Arduino/calibrate_xmas_tree_binary"


def test_roundtrip_all_ids():
    assert all(decode(encode(i)) == i for i in range(512))


def test_invariants():
    words = [encode(i) for i in range(400)]
    for w in words:
        assert list(w[:4]) == [1, 1, 1, 0]
        assert w.sum() == 13
        ww = np.concatenate([w, w])
        run = longest = 0
        for s in ww:
            run = 0 if s else run + 1
            longest = max(longest, run)
        assert longest <= 2
    assert len({w.tobytes() for w in words}) == 400


def test_bit_layout():
    assert list(encode(1)[4:6]) == [1, 0]
    assert list(encode(0)[4:24]) == [0, 1] * 10
    assert list(encode(3)[22:24]) == [0, 1]


def test_decode_rejects():
    w = encode(5)
    for k in range(4, 24):
        bad = w.copy()
        bad[k] ^= True
        assert decode(bad) is None
    bad = w.copy()
    bad[0] = False
    assert decode(bad) is None


def test_range_errors():
    for f in (lambda: encode(-1), lambda: encode(512)):
        with pytest.raises(ValueError):
            f()


@pytest.mark.skipif(not shutil.which("c++"), reason="needs a host C++ compiler")
def test_firmware_encoder_matches(tmp_path):
    """The sketch's blinkcode.h, compiled on the host, emits the same words as encode()."""
    src = tmp_path / "dump.cpp"
    src.write_text(
        '#include <cstdio>\n#include "blinkcode.h"\n'
        'int main() { printf("%d %d %d\\n", SLOT_MS, WORD_SLOTS, MAX_BULBS);'
        ' for (int i = 0; i < MAX_BULBS; i++) printf("%lu\\n", (unsigned long)blink_word(i)); }\n')
    subprocess.run(["c++", "-std=c++11", "-I", str(FIRMWARE), str(src), "-o", str(tmp_path / "dump")], check=True)
    lines = subprocess.run([str(tmp_path / "dump")], check=True, capture_output=True, text=True).stdout.split("\n")
    assert lines[0].split() == [str(SLOT_MS), str(WORD_SLOTS), str(MAX_BULBS)]
    for i in range(MAX_BULBS):
        assert [(int(lines[1 + i]) >> s) & 1 for s in range(WORD_SLOTS)] == encode(i).astype(int).tolist(), i
