import numpy as np
import pytest
from pathlib import Path

from xmas_lights.blinkcode import code_table_h, decode, encode

TABLE = Path(__file__).parents[1] / "Arduino/calibrate_xmas_tree_binary/code_table.h"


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
    for f in (lambda: encode(-1), lambda: encode(512), lambda: code_table_h(513)):
        with pytest.raises(ValueError):
            f()


def test_committed_table_matches():
    assert TABLE.read_text() == code_table_h(400)
