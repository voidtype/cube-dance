"""Keeps the real LEDs fed while the show runs.

The window hands over each finished frame and a thread of its own sends the newest one at a
steady rate, each one as soon as it's drawn, so movement is even. So a window that stalls or is minimised leaves the last picture up, and an
unplugged cable is retried until it's back.
"""

from __future__ import annotations

import atexit
import sys
import threading
import time

import numpy as np


def _fine_clock(on: bool) -> None:
    """Windows rounds short waits up to about 16 ms, which makes the lights stutter. Ask it for 1 ms."""
    if sys.platform == "win32":
        import ctypes

        winmm = ctypes.WinDLL("winmm")
        (winmm.timeBeginPeriod if on else winmm.timeEndPeriod)(1)


class LedOutput:
    def __init__(self, sink, fps: float = 40.0, say=print, watch=None) -> None:
        self.sink, self.fps, self._say = sink, fps, say
        self.frames = 0
        self.error = ""
        self.order: np.ndarray | None = None  # from the model's lights to the real strips' (see strip_map)
        self._latest: np.ndarray | None = None
        self.watch = watch  # finds the controller, and says if it goes quiet
        self._stop = threading.Event()
        self._new = threading.Event()  # a picture that hasn't been sent yet
        _fine_clock(True)
        self._thread = threading.Thread(target=self._run, name="led-output", daemon=True)
        self._thread.start()
        if watch:
            watch.start()
        atexit.register(self.close)  # Ctrl-C and crashes skip the window's own close

    def show(self, colors: np.ndarray, *, raw: bool = False) -> None:
        """Send this frame next. Copies it, so the caller can carry on drawing.

        ``raw``: it's already in the real strips' order.
        """
        order = None if raw else self.order
        self._latest = np.array(colors if order is None else colors[order], dtype=np.float32)
        self._new.set()

    def _run(self) -> None:
        said, told = float("-inf"), False
        while not self._stop.is_set():
            began = time.perf_counter()
            self._new.clear()
            frame = self._latest
            if frame is not None:
                try:
                    if self.sink.send_frame(frame):
                        self.frames += 1
                    if told:
                        told = False
                        self._say("[leds] sending again")
                    self.error = self.watch.trouble if self.watch else ""
                except Exception as exc:  # nothing on the network may ever stop the show
                    now = time.monotonic()
                    if now - said > 10:
                        self._say(f"[leds] can't send, still trying: {exc}")
                        said, told = now, True
                    self.error = str(exc) or type(exc).__name__
            # The next picture goes out as it arrives. If none does, send this one again: UDP can lose one.
            self._new.wait(max(0.0, began + 1.5 / self.fps - time.perf_counter()))
            self._stop.wait(max(0.0, began + 0.75 / self.fps - time.perf_counter()))  # never much faster than fps

    def close(self) -> None:
        """Stop, and leave the cube dark."""
        if self._stop.is_set():
            return
        self._stop.set()
        self._new.set()
        _fine_clock(False)
        atexit.unregister(self.close)
        self._thread.join(2.0)
        if self.watch:
            self.watch.close()
        try:
            for _ in range(3):  # UDP can lose one
                self.sink.blackout()
                time.sleep(0.02)
        except Exception:
            pass
        self.sink.close()
