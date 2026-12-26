"""Keep the screen on while a window is open: no screensaver, no sleep."""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import contextmanager

_CONTINUOUS, _SYSTEM, _DISPLAY = 0x80000000, 1, 2


def _no_nap():
    """Ask macOS not to slow this program down while its window is hidden behind others."""
    try:
        import ctypes
        from ctypes import c_char_p, c_uint64, c_void_p

        ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        objc.objc_getClass.restype = objc.sel_registerName.restype = c_void_p
        objc.objc_getClass.argtypes = objc.sel_registerName.argtypes = [c_char_p]

        def send(to, name, *args, types=()):
            call = ctypes.CFUNCTYPE(c_void_p, c_void_p, c_void_p, *types)(("objc_msgSend", objc))
            return call(to, objc.sel_registerName(name), *args)

        why = send(objc.objc_getClass(b"NSString"), b"stringWithUTF8String:", b"Driving the lights", types=(c_char_p,))
        info = send(objc.objc_getClass(b"NSProcessInfo"), b"processInfo")
        user_started_and_needs_exact_timing = 0x00FFFFFF | 0xFF00000000
        token = send(info, b"beginActivityWithOptions:reason:", user_started_and_needs_exact_timing, why, types=(c_uint64, c_void_p))
        return send(token, b"retain")
    except Exception as exc:  # noqa: BLE001 - the show can do without
        print(f"[screen] macOS may slow the lights while the window is hidden: {exc}")
        return None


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
        keep = _no_nap()  # noqa: F841 - it lasts as long as this does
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
