"""The real show, plus a log of every moment the lights stall. The show looks exactly the same.

    maps\\show_stall_log.cmd

Writes maps/stalls.log. Each line says how long the cube went without a new picture and why:

    PC       a thread that only sleeps was late too: the whole app paused, by itself or because Windows did
    DRAWING  the app took too long over one picture, with the slow part named
    WAITING  the picture was quick, but its thread was kept waiting (the window, or another thread)
    SENDING  pictures were ready but went out late
    MEMORY   Python stopped the whole app to clean up
    SLOW     a whole second with fewer than 34 new pictures (40 is normal), and where the time went
"""
import gc
import os
import queue
import runpy
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ["SD_ENABLE_ASIO"] = "1"  # before sounddevice loads, or there is no S/PDIF

LIMIT = 0.060  # seconds between new pictures. 0.025 is normal
LOG = HERE / "stalls.log"
_lines: queue.SimpleQueue = queue.SimpleQueue()
_naps: list[tuple[float, float]] = []  # when the sleeping thread woke late, and by how much


def _write() -> None:  # on its own thread, so a slow disk can't cause a stall
    while True:
        line = _lines.get()
        try:
            with LOG.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


def say(text: str) -> None:
    _lines.put(f"{time.strftime('%H:%M:%S')}  {text}")


def _nap() -> None:
    while True:
        began = time.perf_counter()
        time.sleep(0.01)
        late = time.perf_counter() - began - 0.01
        if late > 0.03:
            _naps.append((time.perf_counter(), late))
            del _naps[:-50]


def _late_nap(since: float) -> float:
    return max((late for at, late in list(_naps) if at >= since), default=0.0)


def install(window, output) -> None:
    """Time each picture (``window._step``) and each send (``output.sink``), changing neither."""
    step, safely, show = window._step, window._safely, output.show
    parts: dict[str, float] = {}
    second: dict[str, float] = {}
    state = {"step": None, "shown": None}

    def timed_part(self, part, work, *args, **kwargs):
        if threading.current_thread().name != state.get("thread") or part == "lights":
            return safely(self, part, work, *args, **kwargs)
        began = time.perf_counter()
        try:
            return safely(self, part, work, *args, **kwargs)
        finally:
            parts[part] = parts.get(part, 0.0) + time.perf_counter() - began

    def timed_step(self, frame_time):
        state["thread"] = threading.current_thread().name
        began, last = time.perf_counter(), state["step"]
        state["step"] = began
        spent, state["spent"] = state.get("spent", 0.0), 0.0
        slow, state["slow"] = state.get("slow", ""), ""
        if last is not None and began - last > LIMIT:
            nap = _late_nap(last)
            why = ("PC" if nap > 0.03 and nap > (began - last) / 3 else
                   "DRAWING" if spent > (began - last) / 2 else "WAITING")
            say(f"{why:8} {1000 * (began - last):4.0f} ms without a new picture; drawing took {1000 * spent:.0f} ms"
                f" ({slow or 'nothing slow'}); the sleeping thread was {1000 * nap:.0f} ms late;"
                f" looks {list(getattr(self.visual, 'preset_name', []))}")
        for k, v in (*parts.items(), ("all drawing", spent)):
            second[k] = second.get(k, 0.0) + v
        state["n"] = state.get("n", 0) + 1
        since = state.setdefault("since", began)
        if began - since >= 1.0:
            rate = state["n"] / (began - since)
            if rate < 34:
                most = ", ".join(f"{k} {1000 * v / state['n']:.0f} ms" for k, v in sorted(second.items(), key=lambda kv: -kv[1])[:5])
                say(f"SLOW     {rate:4.0f} new pictures a second; each took: {most}")
            second.clear()
            state["n"], state["since"] = 0, began
        parts.clear()
        try:
            return step(self, frame_time)
        finally:
            state["spent"] = time.perf_counter() - began
            state["slow"] = ", ".join(f"{k} {1000 * v:.0f} ms" for k, v in
                                      sorted(parts.items(), key=lambda kv: -kv[1])[:3] if v > 0.005)

    def timed_show(self, *args, **kwargs):
        result = show(self, *args, **kwargs)
        self._ready_at = time.perf_counter()
        if not hasattr(self, "_stall_sink"):
            self._stall_sink, send = True, self.sink.send_frame

            def send_frame(frame):
                late = time.perf_counter() - getattr(self, "_ready_at", time.perf_counter())
                sent = send(frame)
                now, last = time.perf_counter(), state["shown"]
                state["shown"] = now
                if last is not None and now - last > LIMIT:
                    say(f"SENDING  {1000 * (now - last):4.0f} ms between sends; the picture had waited {1000 * late:.0f} ms")
                return sent

            self.sink.send_frame = send_frame
        return result

    def cleaned(phase, info):
        if phase == "start":
            state["gc"] = time.perf_counter()
        elif (took := time.perf_counter() - state.get("gc", time.perf_counter())) > 0.02:
            say(f"MEMORY   clean-up stopped the app for {1000 * took:.0f} ms")

    gc.callbacks.append(cleaned)
    window._step, window._safely, output.show = timed_step, timed_part, timed_show
    for work, name in ((_write, "stall-write"), (_nap, "stall-nap")):
        threading.Thread(target=work, name=name, daemon=True).start()
    say("--- show starting")


if __name__ == "__main__":
    from cube_dance.app import CubeWindow
    from cube_dance.hardware.live import LedOutput

    install(CubeWindow, LedOutput)
    runpy.run_path(str(HERE / "run_spdif.py"), run_name="__main__")
