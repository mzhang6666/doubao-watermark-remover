"""Entry point used only by PyInstaller (DoubaoWatermarkRemover.spec).

A windowed exe has no console, and the PyInstaller bootloader answers an unhandled exception here with a
message box - invisible in a CI session, so the process just hangs. Everything that goes wrong while
importing or starting the app is therefore written to error.log next to the exe, and the exit code is
passed on (so `DoubaoWatermarkRemover.exe --selftest` reports failure properly).
"""
import os
import sys
import time
import traceback

SELFTEST = "--selftest" in sys.argv[1:]


def _dir():
    """Next to the exe when frozen (sys.executable), else the package folder."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def _trace(msg):
    """Startup time points for --selftest runs; selftest() appends its own lines to the same file."""
    if not SELFTEST:
        return
    try:
        with open(os.path.join(_dir(), "selftest.log"), "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} entry: {msg}\n")
    except OSError:
        pass


code = 1
try:
    if SELFTEST:
        os.environ["DWM_ENTRY_TRACE"] = "1"            # tells selftest() the log was reset already
        with open(os.path.join(_dir(), "selftest.log"), "w", encoding="utf-8"):
            pass
    _trace("start")
    from doubao_wm.app import main
    _trace("imports done")
    code = main()
    _trace(f"main returned {code}")
except Exception:  # noqa: BLE001 - must never reach the bootloader's error dialog
    try:
        with open(os.path.join(_dir(), "error.log"), "w", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S startup error\n") + traceback.format_exc())
    except OSError:
        pass
    code = 1
sys.exit(code)
