"""Regenerates monitor_page.h (generated, gitignored) from monitor.html for the music_layered firmware.

The work is music_portal/gen_page.py's render(), loaded by path (in that module `Import` is undefined -- it is
SCons's, not a builtin -- so its own PlatformIO branch does not run); its text is renamed for the monitor page.
The header is rewritten only when its text changed.

PlatformIO pre-script (`extra_scripts = pre:gen_page.py`) or stand-alone: `python gen_page.py`.
"""
import importlib.util
import sys
from pathlib import Path

try:
    Import("env")  # noqa: F821 -- defined by SCons when PlatformIO runs this as a pre-script
    here = Path(env["PROJECT_DIR"])  # noqa: F821
except NameError:
    here = Path(__file__).resolve().parent

portal = here.parent / "music_portal"
spec = importlib.util.spec_from_file_location("music_portal_gen_page", portal / "gen_page.py")
gen_page = importlib.util.module_from_spec(spec)
dont_write = sys.dont_write_bytecode
sys.dont_write_bytecode = True  # no __pycache__ left in music_portal/
try:
    spec.loader.exec_module(gen_page)
finally:
    sys.dont_write_bytecode = dont_write

text = (gen_page.render((here / "monitor.html").read_bytes())
        .replace("kPortalPage", "kMonitorPage").replace("portal.html", "monitor.html"))
out = here / "monitor_page.h"
if not out.exists() or out.read_text() != text:
    out.write_text(text)

# Task 6 drops this line (with portal_server.cpp, the only user of portal_page.h in this firmware).
gen_page.generate(portal / "portal.html", portal / "portal_page.h")
