"""Keep the screen on while a window is open: no screensaver, no sleep."""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import contextmanager

_CONTINUOUS, _SYSTEM, _DISPLAY = 0x80000000, 1, 2


@contextmanager
def screen_on():
    """Nothing in the system's settings changes, and it ends with the program even if that crashes."""
    if sys.platform == "win32":
        import ctypes

        keep = ctypes.windll.kernel32.SetThreadExecutionState
        keep.argtypes = [ctypes.c_uint]
        keep(_CONTINUOUS | _SYSTEM | _DISPLAY)
        try:
            yield
        finally:
            keep(_CONTINUOUS)
        return
    helper = None
    if sys.platform == "darwin":
        try:
            helper = subprocess.Popen(["/usr/bin/caffeinate", "-di", "-w", str(os.getpid())],
                                      stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as exc:  # a show is better with a screensaver than not at all
            print(f"[screen] can't hold off the screensaver: {exc}")
    try:
        yield
    finally:
        if helper is not None:
            helper.terminate()
            helper.wait()
