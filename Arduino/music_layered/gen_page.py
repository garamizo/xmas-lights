"""Regenerates ../music_portal/portal_page.h (generated, gitignored) for the music_layered firmware.

portal_server.cpp, compiled here through a wrapper, includes "portal_page.h" from its own directory
(music_portal/), so that is the copy this firmware uses: regenerating it before every build keeps a fresh
clone building and a stale page out. The work is music_portal/gen_page.py's generate(), loaded by path: in
that module `Import` is undefined (it is SCons's, not a builtin), so its own PlatformIO branch does not run.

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
gen_page.generate(portal / "portal.html", portal / "portal_page.h")
