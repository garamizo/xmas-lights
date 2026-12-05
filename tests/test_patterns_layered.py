import shutil

import pytest

from xmas_lights.firmware_host import build_host, fastled_dir, run


@pytest.fixture(scope="module")
def exe():
    if not shutil.which("c++"):
        pytest.skip("needs a host C++ compiler")
    if not fastled_dir().exists():
        pytest.skip("needs the FastLED source (pio pkg install -d Arduino/patterns_layered)")
    return build_host()


def test_show_selftest(exe):
    assert run(exe, "selftest").strip().endswith("selftest ok")
