"""Supervise the desktop's single PortAudio device off the render thread."""
from __future__ import annotations

import threading
import time
from contextlib import suppress

POLL = .2
TIMEOUT = 1.
START_TIMEOUT = 3.
RETRY = 1.

# PortAudio device discovery is process-wide. Refresh only after our previous
# stream has closed, never under another input or file player's active stream.
_backend = threading.Lock()
_users = set()


class DeviceStream:
    """Retry failed opens and detect silent callback failure, even if active stays true."""

    def __init__(self, connect, lost):
        self.connect = connect
        self.lost = lost
        self.stream = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._deadline = 0.

    def start(self):
        with self._lock:
            if self._thread is not None or self._stop.is_set():
                return
            self._thread = threading.Thread(target=self._run, daemon=True, name="Cube audio device")
            self._thread.start()

    def open(self, factory, callback, *, output=False, **options):
        """Open one candidate. Discard late callbacks from retired device handles."""
        def checked(block, frames, timing, status):
            with self._lock:
                if self.stream is not stream or self._stop.is_set():
                    if output:
                        block.fill(0)
                    return
                self._deadline = time.monotonic() + TIMEOUT
                callback(block, frames, timing, status)

        if self._stop.is_set():
            return
        stream = factory(callback=checked, **options)
        with self._lock:
            self.stream = stream
            self._deadline = time.monotonic() + START_TIMEOUT
        try:
            if not self._stop.is_set():
                stream.start()
        except Exception:
            self._release()
            raise

    @property
    def stopping(self):
        return self._stop.is_set()

    def release(self):
        """Free a stream that opened but never delivered, before trying another."""
        self._release()

    def _release(self, error=None):
        with self._lock:
            stream, self.stream = self.stream, None
            if error is not None and not self._stop.is_set():
                self.lost(error)
        if stream is not None:
            # Even abort can fail after unplug. Always try to free the handle.
            with suppress(Exception):
                stream.abort()
            with suppress(Exception):
                stream.close()

    def _run(self):
        refresh = False
        while not self._stop.is_set():
            failure = None
            try:
                import sounddevice as sd

                with _backend:
                    if refresh and not _users:
                        if getattr(sd, '_initialized', 1):
                            sd._terminate()
                        sd._initialize()
                    _users.add(self)
                self.connect()
                while not self._stop.wait(POLL):
                    if not self.stream.active or time.monotonic() > self._deadline:
                        raise OSError("Audio device stopped responding")
            except Exception as exc:
                failure = str(exc) or type(exc).__name__
            finally:
                self._release(failure)
                with _backend:
                    _users.discard(self)
            if self._stop.wait(RETRY):
                break
            refresh = True

    def close(self):
        self._stop.set()
        if self._thread is None:
            self._release()
        else:
            self._thread.join(timeout=1)
