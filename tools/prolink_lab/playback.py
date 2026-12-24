"""Sample-clock playback for the Lumi bench. No rendering, device input or analysis."""

from __future__ import annotations

import json
import math
import queue
import time
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path

import numpy as np
import soundfile as sf

from cube_dance.dj_link import DEFAULT_PORT, _get

ROOT = Path.home() / "Library/Application Support/Cube Dance/ProLink"
BLOCK = 512
GAIN = 0.32


@dataclass(frozen=True)
class Transport:
    number: int
    key: int
    playing: bool
    on_air: bool
    master: bool
    speed: float
    position: float  # seconds into the unpitched track
    stamp: float     # monotonic time the position was observed
    sequence: int

    def at(self, now):
        return self.position + (now - self.stamp) * self.speed if self.playing else self.position


def decode(players, tracks, now):
    result = {}
    for number, deck in players.items():
        if not deck["name"].startswith("LUMI-SIM-") or not deck.get("is-track-loaded", True):
            continue
        key = deck.get("track", {}).get("id")
        if key not in tracks or not deck.get("time-played"):
            continue
        speed = float(deck["pitch-multiplier"])
        position = deck["time-played"]["raw-milliseconds"] / 1000
        if not (0 < speed <= 2 and 0 <= position <= 3600):
            continue
        n = int(number)
        result[n] = Transport(n, key, deck["is-playing"], deck["is-on-air"],
                              deck["is-tempo-master"], speed, position,
                              now - deck.get("position-age-ms", 0) / 1000,
                              deck["position-packets"])
    return result


def load_tracks(sr):
    """Convert to the device rate once, outside the audio callback."""
    from scipy.signal import resample_poly

    tracks = {}
    for key, path in json.loads((ROOT / "audio.json").read_text()).items():
        data, rate = sf.read(path, dtype="float32", always_2d=True)
        if data.shape[1] != 2:
            raise ValueError(f"Expected a stereo track for deck library ID {key}")
        if rate != sr:
            divisor = math.gcd(sr, rate)
            data = resample_poly(data, sr // divisor, rate // divisor, axis=0, window=("kaiser", 8.6))
        tracks[int(key)] = np.ascontiguousarray(data)
    return tracks


class Mixer:
    """Always advance by rendered samples. Confirm seeks across distinct packets."""

    def __init__(self, tracks, sr):
        self.tracks = tracks
        self.sr = sr
        self.targets = {}
        self.cursors = {}
        self.pending = {}
        self.underflows = self.seeks = self.dropped = 0
        self.ramp = np.linspace(0, 1, max(2, int(sr * .004)), dtype=np.float32)[:, None]
        self.indices = np.arange(BLOCK)

    def _start(self, target, when):
        number = target.number
        expected = max(0, round(target.at(when) * self.sr))
        prior = self.cursors.get(number)
        if not prior or prior[0].key != target.key or not prior[0].playing or not target.playing:
            self.pending.pop(number, None)
            return expected, True
        old, cursor = prior
        if target.sequence != old.sequence:
            error = expected - cursor
            if abs(error) < self.sr * .075:
                self.pending.pop(number, None)
            elif number in self.pending and abs(error - self.pending[number]) < self.sr * .045:
                self.pending.pop(number)
                self.seeks += 1
                return expected, True
            else:
                self.pending[number] = error
        return cursor, not old.on_air

    def mix(self, out, when):
        """Render the block scheduled for DAC time 'when'."""
        out.fill(0)
        frames = len(out)
        next_cursors = {}
        for n, deck in self.targets.items():
            data = self.tracks[deck.key]
            start, fade = self._start(deck, when)
            end = start + frames * deck.speed if deck.playing else start
            next_cursors[n] = deck, end
            if not (deck.playing and deck.on_air) or start >= len(data):
                continue
            # The normal-speed path is an uninterrupted copy of successive frames.
            if deck.speed == 1 and float(start).is_integer():
                block = data[int(start):int(start) + frames] * GAIN
            else:
                index = start + self.indices[:frames] * deck.speed
                index = index[index < len(data) - 1]
                left = index.astype(np.int64)
                frac = (index - left).astype(np.float32)[:, None]
                block = (data[left] + frac * (data[left + 1] - data[left])) * GAIN
            if fade:
                count = min(len(block), len(self.ramp))
                block[:count] *= self.ramp[:count]
            out[:len(block)] += block
        self.cursors = next_cursors

    def update(self, players, now):
        observations = decode(players, self.tracks, now)
        # A network outage is not a transport command. Continue the current
        # local mix to EOF, but respect a received stop even without a position.
        for n, old in self.targets.items():
            raw = players.get(str(n))
            if n in observations:
                continue
            if raw is None or (raw.get("is-track-loaded") is not False
                               and raw.get("is-playing", old.playing) == old.playing
                               and raw.get("is-on-air", old.on_air) == old.on_air
                               and (raw.get("track") or {}).get("id", old.key) == old.key):
                observations[n] = old
        self.targets = observations


def output(sr, blocks, stop):
    """Own CoreAudio in a separate process so a slow visual frame cannot stall it."""
    import sounddevice as sd

    try:
        mixer = Mixer(load_tracks(sr), sr)
        clock_offset = None

        def callback(out, frames, timing, status):
            nonlocal clock_offset
            if status.output_underflow:
                mixer.underflows += 1
            # Map PortAudio to the monotonic clock once. Callback scheduling
            # jitter must not move the reported start of an already queued block.
            if clock_offset is None:
                clock_offset = time.monotonic() - timing.currentTime
            when = clock_offset + timing.outputBufferDacTime
            mixer.mix(out, when)
            try:
                blocks.put_nowait((when, out.tobytes(),
                                   (mixer.underflows, mixer.dropped, mixer.seeks)))
            except queue.Full:
                mixer.dropped += 1  # Never block speaker output on a slow consumer.

        with sd.OutputStream(samplerate=sr, channels=2, dtype="float32", blocksize=BLOCK,
                             latency="low", callback=callback) as stream:
            while not stop.is_set() and stream.active:
                try:
                    begin = time.monotonic()
                    players = json.loads(_get(DEFAULT_PORT, "/params.json"))["players"]
                    mixer.update(players, (begin + time.monotonic()) / 2)
                except (OSError, HTTPException, ValueError, KeyError, TypeError):
                    # Keep the sample clock going through short network stalls.
                    pass
                stop.wait(.016)
            if not stop.is_set():
                raise RuntimeError("Audio output stopped unexpectedly")
    except Exception as exc:
        blocks.put(str(exc), timeout=1)
        raise
