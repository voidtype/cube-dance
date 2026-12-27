"""Live audio input: capture a `sounddevice` input stream into a rolling ring
buffer and expose the same windowed contract as :class:`AudioFile`.

The whole analysis path is streaming (a window at the playhead), so a live source
just needs to answer ``window_at(t, win)`` with the **latest** ``win`` samples.
The device opens on a background thread (PortAudio can block for seconds) and
degrades to silence if it is unavailable. Mono inputs are presented as stereo so
the L/R features are unchanged.
"""

from __future__ import annotations

import re
import threading
import time

import numpy as np

from .device import DeviceStream


FIRST_BLOCK = 1.5  # seconds an input may take to deliver sound before the next is tried


def matching_inputs(sd, name: str) -> list[int]:
    """The same input under each audio system (Windows lists every device several times).

    Empty when sounddevice can pick for itself. Names covering different devices
    raise its usual "Multiple input devices" error rather than guess.
    """
    try:
        sd.query_devices(name, "input")
        return []
    except ValueError:
        apis = sd.query_hostapis()
        pattern = re.compile(".*".join(map(re.escape, name.lower().split())))
        found = [(i, d) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0
                 and pattern.search(f"{d['name']}, {apis[d['hostapi']]['name']}".lower())]
        names = {}
        for _, d in found:
            names.setdefault(d["hostapi"], set()).add(d["name"])
        if any(len(n) > 1 for n in names.values()):
            raise
        return [i for i, _ in found]


def list_input_devices() -> list[str]:
    """Human-readable lines for the available input devices (best effort)."""
    try:
        import sounddevice as sd

        out = []
        apis = sd.query_hostapis()
        for i, d in enumerate(sd.query_devices()):
            if d.get("max_input_channels", 0) > 0:
                api = f", {apis[d['hostapi']]['name']}" if len(apis) > 1 else ""
                out.append(f"[{i}] {d['name']}{api}  ({d['max_input_channels']} ch, "
                           f"{int(d.get('default_samplerate', 0))} Hz)")
        return out
    except Exception as exc:  # noqa: BLE001 - no backend / no devices
        return [f"(could not query input devices: {exc})"]


class _Resampler:
    """Streaming linear resampler, continuous across blocks. Plenty for light analysis."""

    def __init__(self, source: int, target: int) -> None:
        self.step = source / target
        self.at = 1.  # position of the next output frame; 0 is the previous block's last
        self.last = None

    def __call__(self, block) -> np.ndarray:
        x = np.asarray(block, np.float32)
        if not len(x):
            return x
        x = np.concatenate((x[:1] if self.last is None else self.last, x))
        self.last = x[-1:].copy()
        end = len(x) - 1
        count = max(0, int(np.ceil((end - self.at) / self.step)))
        at = self.at + np.arange(count) * self.step
        self.at += count * self.step - end
        i = at.astype(int)
        f = (at - i)[:, None].astype(np.float32)
        return x[i] * (1 - f) + x[i + 1] * f


class _Fewer:
    """Bring 88.2, 96 or 192 kHz down to about 48, by averaging ``each`` samples into one.

    Everything that listens looks at a set number of samples, so at 96 kHz it would hear half
    as much time and take a bass line for something an octave or more away.
    """

    def __init__(self, each: int) -> None:
        self.each, self.left = each, None

    def __call__(self, block) -> np.ndarray:
        x = np.asarray(block, np.float32)
        if self.left is not None and len(self.left):
            x = np.concatenate((self.left, x))
        whole = len(x) // self.each * self.each
        self.left = x[whole:].copy()
        return x[:whole].reshape(-1, self.each, x.shape[1]).mean(axis=1)


def parse_channels(text: str) -> tuple[int, ...]:
    """``"7-8"``, ``"7,8"`` or ``"7"``, counted from 1 as on the interface, to positions from 0."""
    try:
        found = tuple(int(part) for part in re.split(r"[-,]", text.strip()))
    except ValueError:
        found = ()
    if len(found) not in (1, 2) or min(found) < 1 or len(set(found)) != len(found):
        raise ValueError(f"{text!r} isn't one input or a pair, like 7-8")
    return tuple(n - 1 for n in found)


class LiveAudioInput:
    """A capture-only audio source with the :class:`AudioFile` windowed interface."""

    is_live = True

    def __init__(self, sr: int | None = None, device=None, gain: float = 1.0,
                 buffer_seconds: float = 4.0, request_channels: int = 2,
                 pick: tuple[int, ...] | None = None) -> None:
        self.device = device
        self.name = "input"  # what the computer calls it, once open
        if sr is None:  # match the device's native rate (e.g. 48 kHz) -> no silent mismatch
            sr = self._query_default_sr(device)
        self.each = max(1, round(sr / 48000))
        self.device_rate = int(sr)
        self.sr = int(sr) // self.each
        self.pick = pick  # which of the interface's inputs to hear, from 0. None: the first ones
        self.gain = float(gain)
        self.channels = 2  # always present stereo (mono is duplicated)
        self._req = max(pick) + 1 if pick else int(request_channels)
        self.input_channels = self._req
        self.capture_time = 0.
        self.cap = max(1, int(self.sr * buffer_seconds))
        self._buf = np.zeros((self.cap, self.channels), dtype=np.float32)
        self._w = 0
        self._captured = 0
        self.overflows = 0
        self._lock = threading.Lock()
        self._device = DeviceStream(self._open, self._lost)
        self._identity = None
        self.disconnects = 0
        self.duration = float(buffer_seconds)  # rolling window length (no real length)
        self.active = False
        self.error: str | None = None
        self._rec: list | None = None  # while recording: accumulates every captured block

    @staticmethod
    def _query_default_sr(device) -> int:
        try:
            import sounddevice as sd

            if isinstance(device, str):
                matches = matching_inputs(sd, device)
                device = matches[0] if matches else device
            info = sd.query_devices(device, "input") if device is not None else sd.query_devices(kind="input")
            sr = int(info.get("default_samplerate") or 0)
            return sr if sr > 0 else 44100
        except Exception:  # noqa: BLE001
            return 44100

    # --- Lifecycle -----------------------------------------------------------
    def start(self) -> None:
        self._device.start()

    def _lost(self, error: str) -> None:
        with self._lock:
            if self.active:
                self.disconnects += 1
            self.active = False
            self.error = error
            self._buf.fill(0)  # never analyse a frozen block after device loss

    def _input_device(self, sd):
        # PortAudio indices can be reused by a different microphone after replug.
        if not isinstance(self.device, int):
            return self.device
        if self._identity is None:
            info = sd.query_devices(self.device, "input")
            self._identity = (info["name"], info["hostapi"])
            return self.device
        matches = [i for i, d in enumerate(sd.query_devices())
                   if d["max_input_channels"] and (d["name"], d["hostapi"]) == self._identity]
        if len(matches) != 1:
            raise OSError("Waiting for the selected input device")
        return matches[0]

    def _open(self) -> None:
        import sounddevice as sd

        def callback(indata, frames, time_info, status) -> None:
            if status.input_overflow:
                self.overflows += 1
            self._write(indata, captured=True)

        device = self._input_device(sd)
        matches = matching_inputs(sd, device) if isinstance(device, str) else []
        if not matches:
            fewer = _Fewer(self.each) if self.each > 1 else None

            def slower(indata, frames, time_info, status) -> None:
                callback(fewer(self._picked(indata)) if fewer else self._picked(indata), frames, time_info, status)

            self._open_one(sd, slower, device, self.device_rate)
            return
        # One audio system can refuse a device, or open it and stay silent, while
        # another works. Keep the first that delivers sound.
        problems = []
        for index in matches:
            info = sd.query_devices(index)
            rate = int(info["default_samplerate"]) or self.sr
            each = max(1, round(rate / 48000))
            fewer = _Fewer(each) if each > 1 else None
            resample = _Resampler(rate / each, self.sr) if rate / each != self.sr else None

            def convert(indata, frames, time_info, status, resample=resample, fewer=fewer) -> None:
                indata = self._picked(indata)
                indata = fewer(indata) if fewer else indata
                callback(resample(indata) if resample else indata, frames, time_info, status)

            try:
                self._open_one(sd, convert, index, rate)
                end = time.monotonic() + FIRST_BLOCK
                while time.monotonic() < end and not self._device.stopping:
                    if self.active:
                        return
                    time.sleep(.01)
                if self._device.stopping:
                    return
                raise OSError("no sound arrived")
            except Exception as exc:  # noqa: BLE001 - try the next audio system
                self._device.release()
                problems.append(f"{sd.query_hostapis(info['hostapi'])['name']}: {exc}")
        raise OSError("; ".join(problems))

    def _picked(self, block):
        return block[:, list(self.pick)] if self.pick else block

    def _open_one(self, sd, callback, device, rate) -> None:
        for ch in dict.fromkeys((self._req,) if self.pick else (self._req, 1)):
            try:
                self._device.open(sd.InputStream, callback, samplerate=rate, channels=ch,
                                  dtype="float32", device=device, latency="low")
                try:
                    name = sd.query_devices(self._device.stream.device)["name"]
                except Exception:  # noqa: BLE001 - only a label
                    name = str(device if device is not None else "default input")
                if name != self.name:
                    self.name = name
                    print(f"[audio] listening to {name}")
                return
            except Exception:
                if ch == 1 or self.pick:
                    raise

    def close(self) -> None:
        self._device.close()
        self.active = False

    # --- Capture -------------------------------------------------------------
    def advance_silence(self, dt: float) -> None:
        # Keep the visual timeline and a recording moving without inventing
        # capture samples or feeding stale blocks into the onset detector.
        with self._lock:
            if self.error and not self.active:
                self.capture_time += dt
                if self._rec is not None:
                    self._rec.append(np.zeros((round(dt * self.sr), self.channels), np.float32))

    def _write(self, indata, *, captured=False) -> None:
        x = np.asarray(indata, dtype=np.float32)
        if x.ndim == 1:
            x = x[:, None]
        self.input_channels = x.shape[1]
        if x.shape[1] == 1:  # mono -> stereo
            x = np.repeat(x, 2, axis=1)
        elif x.shape[1] != self.channels:
            x = x[:, : self.channels]
        if self.gain != 1.0:
            x = x * self.gain
        if captured:  # one bad sample from a driver would stick in the levels
            x = np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -4.0, 4.0)
        n = x.shape[0]
        if n == 0:
            return
        with self._lock:
            if captured:
                self.active, self.error = True, None
            w = self._w
            self.capture_time += n/self.sr
            end = w + n
            if end <= self.cap:
                self._buf[w:end] = x
            else:
                first = self.cap - w
                self._buf[w:] = x[:first]
                self._buf[: n - first] = x[first:]
            self._w = (w + n) % self.cap
            self._captured += n
            if self._rec is not None:  # tap the full stream while recording
                self._rec.append(x.copy())

    # --- Windowed access (same contract as AudioFile) ------------------------
    def window_at(self, t: float, win: int) -> np.ndarray:
        """The latest ``(win, channels)`` block of captured audio (``t`` ignored)."""
        return self.latest_window(win)[1]

    def latest_window(self, win: int) -> tuple[int, np.ndarray]:
        """Return a window and the matching end frame on the capture clock."""
        captured, window, _, _ = self.timed_window(win)
        return captured, window

    def timed_window(self, win: int) -> tuple[int, np.ndarray, float, int]:
        """Latch PCM, sample count, visual time and device generation together.

        The visual clock includes silence recorded while disconnected. Only real
        samples count towards the detector's onset spacing.
        """
        out = np.zeros((win, self.channels), dtype=np.float32)
        with self._lock:
            captured, stamp, disconnects = self._captured, self.capture_time, self.disconnects
            w = self._w
            take = min(win, self.cap)
            start = (w - take) % self.cap
            if start + take <= self.cap:
                seg = self._buf[start:start + take].copy()
            else:
                first = self.cap - start
                seg = np.empty((take, self.channels), dtype=np.float32)
                seg[:first] = self._buf[start:]
                seg[first:] = self._buf[: take - first]
        out[win - take:] = seg  # front-pad if win > cap
        return captured, out, stamp, disconnects

    def level_at(self, t: float, win: int = 2048) -> float:
        w = self.window_at(t, win)
        return float(min(1.0, np.sqrt(np.mean(w.mean(axis=1) ** 2))))

    # --- Recording tap (for capturing the live input into a video) -----------
    def start_record(self) -> None:
        """Begin accumulating every captured block (for muxing into a recording)."""
        with self._lock:
            self._rec = []

    def stop_record(self) -> np.ndarray:
        """Stop accumulating and return the captured ``(m, 2)`` samples."""
        with self._lock:
            chunks = self._rec or []
            self._rec = None
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, self.channels), np.float32)
