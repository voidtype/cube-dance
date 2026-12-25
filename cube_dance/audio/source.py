"""Transport + (optional) synced playback for an :class:`AudioFile`.

The audio output device is opened on a **background thread** so the window never
blocks waiting for CoreAudio/PortAudio (which can take seconds). Until the device
stream is live, the position is advanced by the caller's per-frame ``dt`` (a
silent virtual clock); once the stream is live the position follows the audio
stream's frame counter, so visuals and sound can't drift.
"""

from __future__ import annotations

import threading

import numpy as np

from .analysis import SpectrumAnalyzer
from .beat import BeatClock
from .device import DeviceStream
from .events import EventDetector
from .file import AudioFile
from .processor import AgcParams, FeatureProcessor


class AudioSource:
    def __init__(
        self,
        audio: AudioFile,
        mute: bool = False,
        loop: bool = False,
        n_buckets: int = 8,
        agc: AgcParams | None = None,
    ) -> None:
        self.audio = audio
        self.mute = mute
        self.loop = loop
        self.analyzer = SpectrumAnalyzer(audio.sr, n_buckets=n_buckets)
        self.processor = FeatureProcessor(self.analyzer, agc)
        self.events = EventDetector(audio.sr, win=self.analyzer.win)
        self._dead_for = 0.0  # seconds without a single sample of sound
        self.beat = BeatClock(audio.sr)
        self.playing = False
        self._silent_for = float("inf")  # seconds since sound was last heard
        self._pos = 0.0  # seconds, advanced by the callback or silent clock, never both
        self._live = False  # output stream is live (file playback)
        self._is_live = bool(getattr(audio, "is_live", False))  # source is a live input
        self._analyzed_frame = 0
        self.accept_deck_updates = False
        self._forecast = self._track = None
        self._disconnects = 0
        self.error = None
        self._device = DeviceStream(self._open_stream, self._lost)
        self._lock = threading.Lock()

    # --- Position / state ----------------------------------------------------
    @property
    def duration(self) -> float:
        return self.audio.duration

    @property
    def position(self) -> float:
        return self._pos

    @property
    def finished(self) -> bool:
        if self._is_live:
            return False  # a live feed never ends
        return (not self.loop) and self.position >= self.duration - 1e-3

    @property
    def sound_live(self) -> bool:
        """Sound was heard in the last 2 s. Deck data may only help while this is true."""
        return self._silent_for < 2.0

    def features(self, dt: float):
        """Stream-analyse the window at the current position -> dynamic Features."""
        return self.visual_frame(dt)[1]

    def visual_frame(self, dt: float, *, forecast=None, track=None, tempo=None):
        """Return the audio timestamp and features of the very same window.

        An optional LINK forecast and song are sampled *after* the audio analysis. They
        cannot supply time, events or audio samples. ``tempo`` returns the heard deck's BPM
        and place in the beat, or ``None``. It leads the beat clock, but only while there is
        sound, and the sound can overrule it.
        """
        frame_dt = dt
        if self._is_live and hasattr(self.audio, "latest_window"):
            # Rendering can race ahead of capture or miss several callbacks.
            # Measure onset spacing from the samples consumed by this frame.
            if hasattr(self.audio, "timed_window"):
                end, window, stamp, disconnects = self.audio.timed_window(self.analyzer.win)
            else:  # the post-fader mix uses its rendered sample count
                end, window = self.audio.latest_window(self.analyzer.win)
                stamp, disconnects = end / self.audio.sr, getattr(self.audio, "disconnects", 0)
            if self._disconnects != disconnects:
                # Never infer a tempo from onsets on opposite sides of an outage.
                self._disconnects = disconnects
                self._silent_for = float("inf")
                self._forecast = self._track = None
                self.events = EventDetector(self.audio.sr, win=self.analyzer.win)
                self.beat.reset()
                # A quieter replacement device must not inherit the last
                # input's peak levels. Retain the operator's gain settings.
                self.processor = FeatureProcessor(self.analyzer, self.processor.p)
            dt = (end - self._analyzed_frame) / self.audio.sr
        else:
            stamp = self.position
            window = self.audio.window_at(stamp, self.analyzer.win)
            end = round(stamp * self.audio.sr)
        new, self._analyzed_frame = end - self._analyzed_frame, end
        feats = self.processor.process(window, dt)
        # A lost input repeats its last samples (dt 0), which isn't new sound.
        heard = feats.level > 0.25 and dt > 0
        self._silent_for = 0.0 if heard else self._silent_for + frame_dt
        if self._is_live and dt == 0:
            feats.events = []
        else:
            feats.events = self.events.process(window, dt)
        if not 0 <= new < 2 * self.audio.sr:  # a seek or a loop
            self.beat.reset()
        # With no sound there's nothing to follow, so don't let the deck run the lights.
        # ``sound_live`` allows pauses in the music. Dead silence stops the beat much sooner,
        # though not at once: sparse tracks have nothing at all between two kicks. The
        # clock keeps its place underneath in case the sound comes back.
        if new > 0:
            loud = np.abs(window[-new:]).max(initial=0.0) > 1e-5
            self._dead_for = 0.0 if loud else self._dead_for + dt
        sounding = self.playing and self.sound_live and self._dead_for < 0.4
        self.beat.process(window, new, tempo() if tempo and sounding else None)
        feats.beat, feats.beat_hit = self.beat.phase, self.beat.hit and sounding
        feats.beats, feats.bpm = self.beat.beats, self.beat.bpm
        w = np.asarray(window, dtype=np.float32)  # short stereo waveform for oscilloscope visuals
        if w.ndim == 1:
            w = w[:, None]
        if w.shape[1] == 1:
            w = np.repeat(w, 2, axis=1)
        step = max(1, w.shape[0] // 192)
        feats.beat_confidence = self.beat.confidence if sounding else 0.0
        feats.mono = getattr(self.audio, "input_channels", getattr(self.audio, "channels", 2)) == 1
        feats.wave = w[::step, :2][:192]
        # A second draw of the same captured block must not move a cue or
        # generate another hit, even if a burst of deck packets just arrived.
        enabled = self.playing and self.sound_live and feats.level > 0
        self.accept_deck_updates = enabled and dt > 0
        if forecast is None or not enabled:
            self._forecast = None
        elif self.accept_deck_updates:
            self._forecast = forecast()
        if track is None or not enabled:
            self._track = None
        elif self.accept_deck_updates:
            self._track = track()
        feats.lookahead = self._forecast
        feats.track = self._track
        return stamp, feats

    # --- Lifecycle / transport ----------------------------------------------
    def start(self) -> None:
        """Begin playback/capture. Returns immediately; devices open in the background."""
        self.playing = True
        if self._is_live:
            self.audio.start()  # open the live input stream (no output monitoring)
            return
        if not self.mute:
            self._device.start()

    def _lost(self, error: str) -> None:
        with self._lock:
            self.error = error
            self._live = False

    def _open_stream(self) -> None:
        import sounddevice as sd

        self._device.open(sd.OutputStream, self._play_block, output=True,
                          samplerate=self.audio.sr, channels=self.audio.channels, dtype="float32")

    def _play_block(self, outdata, frames, time_info, status) -> None:
        # First callback takes over at the *current* silent position, even if
        # opening the device took seconds. Pause and seek never touch PortAudio.
        data, sr = self.audio.samples, self.audio.sr
        with self._lock:
            self._live, self.error = True, None
            if not self.playing or not len(data):
                outdata.fill(0)
                return
            start = min(len(data), round(self._pos * sr))
            written = 0
            while written < frames:
                n = min(frames - written, len(data) - start)
                outdata[written:written+n] = data[start:start+n]
                written += n
                start += n
                if start == len(data):
                    if not self.loop:
                        outdata[written:] = 0
                        self.playing = False
                        break
                    start = 0
            self._pos = start / sr

    def update(self, dt: float) -> None:
        """Advance only the silent clock while waiting for a device callback."""
        dt = max(dt, 0.0)
        if self._is_live:
            if self.playing:
                self._pos += dt
                if getattr(self.audio, "error", None) and hasattr(self.audio, "advance_silence"):
                    self.audio.advance_silence(dt)
            return
        with self._lock:
            if self.playing and not self._live:
                self._pos += dt
                if self._pos >= self.duration:
                    if self.loop and self.duration:
                        self._pos %= self.duration
                    else:
                        self._pos = self.duration
                        self.playing = False

    def play(self) -> None:
        if self.finished:
            self.seek(0.0)
        self.playing = True
        if not self._is_live and not self.mute:
            self._device.start()

    def pause(self) -> None:
        self.playing = False

    def toggle(self) -> None:
        self.pause() if self.playing else self.play()

    def restart(self) -> None:
        self.seek(0.0)

    def seek(self, t: float) -> None:
        if self._is_live:
            return  # a live feed cannot be repositioned
        t = min(max(t, 0.0), self.duration)
        with self._lock:
            self._pos = t

    def close(self) -> None:
        self.playing = False
        if self._is_live:
            self.audio.close()
        else:
            self._device.close()
        self._live = False
