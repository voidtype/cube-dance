"""Two looping stereo players, with one output clock for sound, lighting and recording."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .file import AudioFile
from .source import AudioSource


@dataclass
class Player:
    track: AudioFile
    name: str
    playing: bool = False
    frame: float = 0.
    level: float = 1.
    rate: float = 1.
    low_cut: bool = False

    def __post_init__(self):
        if not self.track.duration:
            raise ValueError(f"Empty track: {self.name}")
        from scipy.signal import lfilter

        self.filter = lfilter
        self._b = np.array([1, -1], "f4")
        self._a = np.array([1., -math.exp(-math.tau * 240 / DeckMix.sr)], "f4")
        self.gain = 0.
        self.filter_state = np.zeros((1, 2), dtype="f4")

    @property
    def fraction(self):
        return self.frame / len(self.track.samples)

    def read(self, frames, sr, weight):
        samples = self.track.samples[:, :2]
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


class DeckMix:
    is_live = True  # continuous post-fader feed for the existing analysis and recorder
    sr = 48000
    duration = float("inf")

    def __init__(self, a: Player, b: Player):
        self.decks = [a, b]
        self.crossfade = 0.
        self.frames = 0
        self.error = None
        self.active = False
        self.overflows = 0
        self._lock = threading.Lock()
        self._recent = np.zeros((8192, 2), "f4")
        self._record = None
        self._stream = None
        self._closed = False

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
            value = max(0., min(1., value))
            if action == "play":
                d.playing = not d.playing
                d.gain = 0.
            elif action in ("cue", "seek"):
                if action == "cue":
                    d.playing = False
                    value = 0.
                d.frame = min(len(d.track.samples) - 1, value * len(d.track.samples))
                d.gain = 0.
                d.filter_state.fill(0.)
            elif action == "cut":
                d.low_cut = not d.low_cut
                d.filter_state.fill(0.)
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
            headroom = 1 + .35 * math.sin(math.pi * x)
            out.fill(0)
            for d, f in zip(self.decks, (1 - x, x)):
                if d.playing:
                    out += d.read(len(out), self.sr, math.sin(math.pi * f / 2) / headroom)
            np.clip(out, -1., 1., out=out)
            n = min(len(out), len(self._recent))
            self._recent[:-n] = self._recent[n:]
            self._recent[-n:] = out[-n:]
            self.frames += len(out)
            if self._record is not None:
                self._record.append(out.copy())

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
        def callback(out, frames, timing, status):
            if status.output_underflow:
                self.overflows += 1
            self.render(out)

        def open_device():
            try:
                import sounddevice as sd

                stream = sd.OutputStream(samplerate=self.sr, channels=2, blocksize=512,
                                         dtype="float32", latency="low", callback=callback)
                stream.start()
                with self._lock:
                    if not self._closed:
                        self._stream, self.active = stream, True
                        return
                stream.close()
            except Exception as exc:
                self.error = str(exc)

        threading.Thread(target=open_device, daemon=True).start()

    def close(self):
        with self._lock:
            self._closed = True
            stream, self._stream = self._stream, None
            self.active = False
        if stream is not None:
            stream.stop()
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
        if self.mute:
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
