"""Keeps the real LEDs fed while the show runs.

The window hands over each finished frame and a thread of its own sends the newest one at a
steady rate. So a window that stalls or is minimised leaves the last picture up, and an
unplugged cable is retried until it's back.
"""

from __future__ import annotations

import threading
import time

import numpy as np


class LedOutput:
    def __init__(self, sink, fps: float = 40.0, say=print) -> None:
        self.sink, self.fps, self._say = sink, fps, say
        self.frames = 0
        self.error = ""
        self._latest: np.ndarray | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="led-output", daemon=True)
        self._thread.start()

    def show(self, colors: np.ndarray) -> None:
        """Send this frame next. Copies it, so the caller can carry on drawing."""
        self._latest = np.array(colors, dtype=np.float32)

    def _run(self) -> None:
        due, said = time.monotonic(), 0.0
        while not self._stop.is_set():
            frame = self._latest
            if frame is not None:
                try:
                    self.sink.send_frame(frame)
                    self.frames += 1
                    if self.error:
                        self._say("[leds] sending again")
                    self.error = ""
                except Exception as exc:  # nothing on the network may ever stop the show
                    now = time.monotonic()
                    if not self.error or now - said > 10:
                        self._say(f"[leds] can't send, still trying: {exc}")
                        said = now
                    self.error = str(exc) or type(exc).__name__
            due = max(due + 1 / self.fps, time.monotonic())
            self._stop.wait(max(0.0, due - time.monotonic()) if not self.error else 0.25)

    def close(self) -> None:
        """Stop, and leave the cube dark."""
        self._stop.set()
        self._thread.join(2.0)
        try:
            for _ in range(3):  # UDP can lose one
                self.sink.blackout()
                time.sleep(0.02)
        except Exception:
            pass
        self.sink.close()
