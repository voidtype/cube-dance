"""Two looping stereo players, with one output clock for sound, lighting and recording."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from functools import lru_cache
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .file import AudioFile
from .source import AudioSource


@lru_cache(maxsize=1)
def _scratch_bank():
    """Windowed sinc coefficients indexed by playback speed, then phase."""
    x = np.arange(-15, 17) - np.arange(128)[:, None] / 128
    cutoff = 1 / (1 + np.arange(25)[:, None, None] * .25)
    w = np.pi * x / 16
    coeff = np.sinc(x * cutoff) * (.42 + .5 * np.cos(w) + .08 * np.cos(2*w))
    return (coeff / coeff.sum(axis=2, keepdims=True)).astype("f4")


class KeyLock:
    """Plays a song faster or slower at its own pitch, as MASTER TEMPO does on a CDJ.

    It plays short runs at normal speed and hops along the song between them, landing where
    the waves line up best so the joins aren't heard.
    """

    RUN, JOIN, SEEK = .050, .012, .010  # seconds

    def __init__(self, samples, unit: float, sr: int):
        self.samples, self.unit = samples, unit  # unit: song samples for each one played
        self.run, self.join, self.seek = (int(t * sr) // 4 * 4 for t in (self.RUN, self.JOIN, self.SEEK))
        self.fade = np.linspace(0, 1, self.join, dtype="f4")[:, None]
        self.at = None  # where the song should be after the last block
        self.spliced = np.zeros((0, 2), "f4")

    def _take(self, start: float, n: int):
        at = start + np.arange(n) * self.unit
        i = np.floor(at).astype(np.int64)
        a = self.samples[i % len(self.samples)]
        if self.unit == 1 and start == int(start):
            return a
        return a + (self.samples[(i + 1) % len(self.samples)] - a) * (at - i).astype("f4")[:, None]

    def _hop(self, wanted: float) -> None:
        old = self._take(self.pos, self.join)
        near = self._take(wanted - self.seek * self.unit, self.join + 2 * self.seek)
        have, there = old.mean(axis=1), near.mean(axis=1)
        # Coarse on every fourth sample, then exact around the best
        a, b = have[::4], there[::4]
        size = np.sqrt(np.convolve(b * b, np.ones(len(a), "f4"), "valid")) + 1e-3
        best = 4 * int(np.argmax(np.correlate(b, a, "valid") / size))
        tries = range(max(0, best - 3), min(2 * self.seek, best + 3) + 1)
        best = max(tries, key=lambda k: float(have @ there[k:k + self.join])
                   / (float(np.linalg.norm(there[k:k + self.join])) + 1e-3))
        self.spliced = old + (near[best:best + self.join] - old) * self.fade
        self.pos = wanted + (best - self.seek + self.join) * self.unit
        self.left = self.run

    def read(self, frame: float, frames: int, step: float):
        """``frames`` samples from ``frame`` on, moving ``step`` song samples for each."""
        if self.at is None or abs(frame - self.at) > 1:  # the start, or somebody moved the song
            self.pos, self.left, self.spliced = frame, self.run, self.spliced[:0]
        out, done = np.empty((frames, 2), "f4"), 0
        while done < frames:
            if len(self.spliced):
                n = min(frames - done, len(self.spliced))
                out[done:done + n], self.spliced = self.spliced[:n], self.spliced[n:]
            elif self.left:
                n = min(frames - done, self.left)
                out[done:done + n] = self._take(self.pos, n)
                self.pos += n * self.unit
                self.left -= n
            else:  # aim so that it's right in the middle of the run
                self._hop(frame + done * step + (step - self.unit) * (self.join + self.run) / 2)
                continue
            done += n
        self.at = (frame + frames * step) % len(self.samples)
        return out


@dataclass
class Player:
    track: AudioFile
    name: str
    playing: bool = False
    frame: float = 0.
    level: float = 1.
    rate: float = 1.
    low_cut: bool = False
    key_lock: bool = False  # keep the pitch when the tempo changes

    def __post_init__(self):
        if not self.track.duration:
            raise ValueError(f"Empty track: {self.name}")
        from scipy.signal import lfilter

        self.lock = None
        self.scratch_target = None
        self.strokes = deque()
        self.bank = _scratch_bank()
        self.speed = 0.
        self.cues = [None] * 8
        self.filter = lfilter
        self._b = np.array([1, -1], "f4")
        self._a = np.array([1., -math.exp(-math.tau * 240 / DeckMix.sr)], "f4")
        self.gain = 0.
        self.filter_state = np.zeros((1, 2), dtype="f4")

    @property
    def fraction(self):
        return self.frame / len(self.track.samples)

    def stroke(self, frames, sr):
        # Convert timestamped drags to a continuous speed curve. The audio
        # callback consumes the curve even when the GUI misses a frame.
        velocity = np.zeros(frames)
        i = 0
        while self.strokes and i < frames:
            n, rate = self.strokes[0]
            take = min(frames-i, n)
            velocity[i:i+take] = rate
            i += take
            if n == take:
                self.strokes.popleft()
            else:
                self.strokes[0] = (n-take, rate)
        pole = math.exp(-1 / (.0025*sr))
        speed, _ = self.filter([1-pole], [1, -pole], velocity, zi=[self.speed*pole])
        self.speed = speed[-1]
        at = self.frame + np.cumsum(speed)
        self.frame = at[-1] % len(self.track.samples)
        base = np.floor(at).astype(np.int64)
        phase = ((at-base)*128).astype(np.int64)
        band = np.clip(np.rint((np.abs(speed)-1)*4), 0, 24).astype(np.int64)
        indices = (base[:, None] + np.arange(-15, 17)) % len(self.track.samples)
        samples = self.track.samples[indices, :2]
        block = np.einsum("nt,ntc->nc", self.bank[band, phase], samples)
        block *= np.minimum(1., np.abs(speed)*18)[:, None]
        return block

    def read(self, frames, sr, weight):
        samples = self.track.samples[:, :2]
        if self.scratch_target is not None:
            block = self.stroke(frames, sr)
            self.lock = None
        elif self.key_lock and (self.rate != 1 or self.lock):
            unit = self.track.sr / sr
            if self.lock is None:
                self.lock = KeyLock(samples if samples.shape[1] == 2 else np.repeat(samples, 2, axis=1), unit, sr)
            block = self.lock.read(self.frame, frames, self.rate * unit)
            self.frame = (self.frame + frames * self.rate * unit) % len(samples)
        else:
            self.lock = None
            step = self.rate * self.track.sr / sr
            offsets = self.frame + np.arange(frames) * step
            indices = offsets.astype(np.int64)
            frac = (offsets - indices).astype("f4")[:, None]
            a = samples[indices % len(samples)]
            b = samples[(indices + 1) % len(samples)]
            block = a + (b - a) * frac
            self.frame = (self.frame + frames * step) % len(samples)
        if block.shape[1] == 1:
            block = np.repeat(block, 2, axis=1)
        if self.low_cut:
            block, self.filter_state = self.filter(self._b, self._a, block, axis=0, zi=self.filter_state)
        # Interpolate fader changes over a short block, without delaying output.
        target = weight * self.level
        if target != self.gain:
            n = min(frames, int(sr * .008))
            block[:n] *= np.linspace(self.gain, target, n, dtype="f4")[:, None]
            block[n:] *= target
            self.gain = target
        else:
            block *= target
        return block


def fader(x: float) -> float:
    """How much of a song the crossfader lets through, from its own end (1) to the other (0).

    Like a DJM, both are at full in the middle.
    """
    return math.sin(math.pi * min(.5, max(0., x)))


class DeckMix:
    is_live = True  # continuous post-fader feed for the existing analysis and recorder
    sr = 48000
    duration = float("inf")

    def __init__(self, a: Player, b: Player):
        self.decks = [a, b]
        self.crossfade = 0.
        self.limit = 1.  # turned down for a moment when two loud songs add up to too much
        self.frames = 0
        self.error = None
        self.active = False
        self.overflows = 0
        self._lock = threading.Lock()
        self._recent = np.zeros((8192, 2), "f4")
        self._record = None
        self._stream = None
        self._beat = 0.
        self._stop = threading.Event()

    @classmethod
    def load(cls, paths):
        if not paths:
            root = Path(__file__).resolve().parents[2]
            paths = [root / "web/anchorite.mp3", root / "showcase/assets/moondance.mp3"]
            if not all(p.exists() for p in paths):
                from .demo import make_demo

                return cls(Player(make_demo(), "Demo 120", True), Player(make_demo(bpm=126), "Demo 126"))
        return cls(*(Player(AudioFile.load(str(path)), Path(path).stem, i == 0)
                     for i, path in enumerate(paths)))

    def control(self, index, action, value=0.):
        """UI changes are atomic with respect to rendering a device block."""
        with self._lock:
            d = self.decks[index]
            if action == "grab":
                d.strokes.clear()
                d.speed = 0.
                d.last_move = time.monotonic()
                d.scratch_target = d.frame
                return
            if action == "scratch":
                if d.scratch_target is not None:
                    now = time.monotonic()
                    elapsed = max(.001, min(.04, now - d.last_move))
                    d.last_move = now
                    distance = max(-.35, min(.35, value)) * d.track.sr
                    d.scratch_target += distance
                    steps = max(round(self.sr * elapsed), math.ceil(abs(distance) / 5))
                    if len(d.strokes) < 32:
                        d.strokes.append((steps, distance / steps))
                return
            if action == "release":
                if d.scratch_target is not None:
                    d.frame = d.scratch_target % len(d.track.samples)
                    d.scratch_target = None
                    d.gain = 0.
                return
            if action in ("hot", "clear"):
                slot = int(value)
                if action == "clear":
                    d.cues[slot] = None
                elif d.cues[slot] is None:
                    d.cues[slot] = d.frame
                else:
                    d.frame = d.cues[slot]
                    d.playing = True
                    d.scratch_target = None
                    d.filter_state.fill(0.)
                    d.gain = 0.
                return
            value = max(0., min(1., value))
            if action == "play":
                d.playing = not d.playing
                d.gain = 0.
            elif action in ("cue", "seek"):
                if action == "cue":
                    d.playing = False
                    value = 0.
                d.scratch_target = None
                d.frame = min(len(d.track.samples) - 1, value * len(d.track.samples))
                d.gain = 0.
                d.filter_state.fill(0.)
            elif action == "cut":
                d.low_cut = not d.low_cut
                d.filter_state.fill(0.)
            elif action == "key":
                d.key_lock = not d.key_lock
                d.gain = 0.
            elif action == "level":
                d.level = value
            elif action == "tempo":
                d.rate = .88 + .24 * value
            elif action == "crossfade":
                self.crossfade = value

    def render(self, out):
        """The callback is the only clock when connected to a device."""
        with self._lock:
            x = self.crossfade
            out.fill(0)
            for d, f in zip(self.decks, (1 - x, x)):
                if d.playing or d.scratch_target is not None:
                    out += d.read(len(out), self.sr, fader(f))
            self._keep_under(out)
            np.clip(out, -1., 1., out=out)
            n = min(len(out), len(self._recent))
            self._recent[:-n] = self._recent[n:]
            self._recent[-n:] = out[-n:]
            self.frames += len(out)
            if self._record is not None:
                self._record.append(out.copy())

    def _keep_under(self, out):
        """Turn the whole mix down while its peaks are too high, then let it back up."""
        peak = float(np.abs(out).max(initial=0.))
        before = self.limit
        self.limit = min(1 / max(1., peak), 1 - (1 - before) * math.exp(-len(out) / (.12 * self.sr)))
        if self.limit > .9999:
            self.limit = 1.
        if self.limit != 1. or before != 1.:
            n = min(len(out), 64 if self.limit < before else len(out))
            out[:n] *= np.linspace(before, self.limit, n, dtype="f4")[:, None]
            out[n:] *= self.limit

    def latest_window(self, win):
        with self._lock:
            return self.frames, self._recent[-win:].copy()

    def window_at(self, t, win):
        return self.latest_window(win)[1]

    def start_record(self):
        with self._lock:
            self._record = []

    def stop_record(self):
        with self._lock:
            blocks, self._record = self._record, None
        return np.concatenate(blocks) if blocks else None

    def start(self):
        threading.Thread(target=self._keep_output, daemon=True).start()

    def _callback(self, out, frames, timing, status):
        self._beat = time.monotonic()
        if status.output_underflow:
            self.overflows += 1
        self.render(out)

    def _keep_output(self):
        """Hold the default output open, and open it again if the device goes away.

        A vanished device rarely reports an error: its callbacks just stop. While
        ``error`` is set, MixSource runs the clock so the lights carry on.
        """
        import sounddevice as sd

        while not self._stop.is_set():
            stream, shared = None, False
            try:
                stream = sd.OutputStream(samplerate=self.sr, channels=2, blocksize=512,
                                         dtype="float32", latency="low", callback=self._callback)
                self._beat = time.monotonic() + 2  # allow for a slow first callback
                stream.start()
                with self._lock:
                    if self._stop.is_set():  # closed while opening
                        raise OSError("closed")
                    self._stream, self.active, self.error = stream, True, None
                    shared = True
                while not self._stop.wait(.25):
                    if not stream.active or time.monotonic() - self._beat > 1:
                        raise OSError("output device lost, reconnecting")
                return  # close() owns the stream now
            except Exception as exc:
                with self._lock:
                    published, self._stream, self.active = self._stream, None, False
                    if shared and published is None:
                        return  # close() already has it
                if stream is not None:  # abort can fail after an unplug; still free it
                    with suppress(Exception):
                        stream.abort()
                    with suppress(Exception):
                        stream.close()
                self.error = str(exc) or type(exc).__name__
            if self._stop.wait(1):
                return
            try:  # PortAudio lists devices once, so a replugged one needs a fresh start
                if getattr(sd, "_initialized", 1):
                    sd._terminate()
                sd._initialize()
            except Exception as exc:
                self.error = str(exc)

    def close(self):
        with self._lock:
            self._stop.set()
            stream, self._stream = self._stream, None
            self.active = False
        if stream is not None:
            with suppress(Exception):  # it may already be unplugged
                stream.stop()
            with suppress(Exception):
                stream.close()


class MixSource(AudioSource):
    """Normal AudioSource feature extraction, clocked from the rendered stereo mix."""

    def start(self):
        self.playing = True
        self._paused = []
        self._fraction = 0.
        if not self.mute:
            self.audio.start()

    def update(self, dt):
        if self.mute or self.audio.error:
            frames = max(0., dt) * self.audio.sr + self._fraction
            self._fraction = frames % 1
            remaining = int(frames)
            while remaining:
                n = min(remaining, 512)
                self.audio.render(np.empty((n, 2), "f4"))
                remaining -= n
        self._pos = self.audio.frames / self.audio.sr

    def toggle(self):
        active = [i for i, d in enumerate(self.audio.decks) if d.playing]
        for i in active or self._paused or [int(self.audio.crossfade > .5)]:
            self.audio.control(i, "play")
        self._paused = active

    def restart(self):
        for i in range(2):
            self.audio.control(i, "seek", 0.)
