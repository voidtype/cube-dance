"""A steadier ear for programs: one hit per beat, and whether the music is up or down.

``f.audio.events`` reports every onset, which on a full mix is several a beat. A program
that wants to move *with* the beat needs fewer, surer hits. This listens only to the live
sound. The deck, when there is one, adds ``lift``: how close the next chorus is.

    def setup(cube):
        return {"ear": Listener()}

    def render(f, rgb):
        ear = f.state["ear"].hear(f)
        if ear.kick: ...
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np


def halfway(wave):
    """Left and right as one: ``wave.mean(axis=1)``, which numpy is slow at for just two."""
    if wave.ndim == 2 and wave.shape[1] == 2 and wave.dtype.char in "fd":
        return (wave[:, 0] + wave[:, 1]) / 2
    return wave.mean(axis=1)


class _Rise:
    """Fires when a band climbs quickly by a good share of its recent peak."""

    def __init__(self, share: float, gap: float) -> None:
        self.share, self.gap = share, gap
        self.reset()

    def reset(self) -> None:
        self.recent = deque(maxlen=5)  # (time, level) of the last few frames
        self.peak = 0.0
        self.since = 9.0
        self.last = 9.0  # seconds between the last two hits

    def step(self, x: float, dt: float, t: float) -> bool:
        self.peak = max(x, self.peak * math.exp(-dt / 1.5))
        self.since += dt
        low = min((v for at, v in self.recent if t - at < 0.09), default=x)
        self.recent.append((t, x))
        if self.peak < 0.05 or x - low < self.share * self.peak or self.since < self.gap:
            return False
        self.last, self.since = self.since, 0.0
        return True


class Listener:
    """Call ``hear(f)`` once a frame. It returns itself, with these filled in.

    ``kick``, ``snap``  True on the frame of a low hit, or of a sharp mid and high one.
    ``thump``, ``crack``  The same as envelopes, 1 on the hit and falling away.
    ``beat``  True on each beat while the sound has a steady one, otherwise on each kick.
    ``beats``  Those counted so far, to step a pattern along.
    ``rumble``, ``voice``, ``air``  Smooth low, middle and high levels, 0 to 1.
    ``drive``  0 in a breakdown, 1 when the track is at full weight.
    ``drop``  True on the frame the weight comes back after a quieter stretch.
    ``burst``  The same as an envelope that takes about two seconds to fall.
    ``lift``  0 to 1 over the last bars before a chorus. Needs a deck, otherwise 0.
    """

    def __init__(self, gap: float = 0.22, lift_bars: float = 8.0) -> None:
        self.lift_bars = lift_bars
        self._low = _Rise(0.45, gap)
        self._sharp = _Rise(0.40, gap)
        self.reset()

    def reset(self) -> None:
        self._low.reset()
        self._sharp.reset()
        self.kick = self.snap = self.beat = self.drop = False
        self.thump = self.crack = self.burst = 0.0
        self.rumble = self.voice = self.air = 0.0
        self.drive = self.lift = 0.0
        self.beats = 0
        self._loud = self._slow = self._full = 0.0
        self._quiet = 0.0  # seconds spent below full weight
        self._song = None  # the deck's track, to weigh each one afresh
        self._fresh = 0.0  # seconds left of getting used to a new track
        self._due = 0.0  # seconds left for a kick to confirm the deck's chorus
        self._since_drop = 9.0
        self._maybe = None  # [seconds, kicks] since something that may have been a drop
        self._booms = 0  # big single hits in this quiet stretch

    def hear(self, f) -> "Listener":
        a, dt = f.audio, f.dt
        if f.discontinuity:
            self.reset()
        self.kick = self.snap = self.beat = self.drop = False
        if dt <= 0:
            return self
        if a.buckets_l is not None and len(a.buckets_l) >= 8:
            b = 0.5 * (np.asarray(a.buckets_l) + np.asarray(a.buckets_r))
            low, body, sharp = float(b[0]), float(b[:2].max()), float(b[4:7].mean())
            voice, air = float(b[2:5].mean()), float(b[6:].mean())
        else:
            low = body = a.bass
            sharp = air = a.treble
            voice = a.mid

        self.kick = self._low.step(low, dt, f.t)
        self.snap = self._sharp.step(sharp, dt, f.t)
        steady = getattr(a, "beat_confidence", 0.0) > 0.4
        self.beat = bool(getattr(a, "beat_hit", False)) if steady else self.kick
        self.beats += self.beat
        self.thump = 1.0 if self.kick else self.thump * math.exp(-dt / 0.16)
        self.crack = 1.0 if self.snap else self.crack * math.exp(-dt / 0.13)

        def ease(value, target, up, down):
            return value + (target - value) * (1 - math.exp(-dt / (up if target > value else down)))

        self.rumble = ease(self.rumble, body, 0.02, 0.12)
        self.voice = ease(self.voice, voice, 0.05, 0.25)
        self.air = ease(self.air, air, 0.02, 0.10)

        # From here on, count in the track's own seconds, so pitching it up or down doesn't
        # change what counts as a breakdown or a drop.
        song = getattr(f, "track", None)
        if song is not None and 0.5 < (getattr(song, "rate", 1.0) or 1.0) < 2.0:
            dt *= song.rate

        # The waveform isn't auto-levelled, so it still knows a breakdown from a drop. What
        # goes missing in a breakdown is the low end, so average the rest of it away.
        loud = a.bass * 0.3
        if a.wave is not None and len(a.wave) >= 32:
            total = np.cumsum(halfway(np.asarray(a.wave, dtype=np.float64)))
            n = len(total) // 16
            loud = float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))
        self._loud = ease(self._loud, loud, 0.25, 0.5)
        self._slow = ease(self._slow, loud, 1.5, 1.5)
        name = getattr(song, "id", None)
        if name and name != self._song:  # another song may be mastered much quieter
            self._fresh = 60.0 if self._song else 0.0  # so forget the last one's weight sooner
            self._song = name
        self._fresh = max(0.0, self._fresh - dt)
        self._full = max(self._slow, self._full * math.exp(-dt / (25 if self._fresh else 300)))
        weight = self._loud / self._full if self._full > 1e-3 else 0.0
        self.drive = min(1.0, max(0.0, (weight - 0.45) / 0.30))
        self.lift = 0.0
        phrase = song.phrase if song else None
        coming = song.next_phrase_in if song else None
        near = coming is not None and song.next_phrase.kind == "chorus"
        chorus = phrase is not None and phrase.kind == "chorus"
        if near and not chorus:
            self.lift = max(0.0, 1.0 - coming * (song.bpm or 125) / 240 / self.lift_bars)
            if coming < 0.3:
                self._due = 0.7
        self._due = max(0.0, self._due - dt)

        back = False
        if self.drive < 0.5:
            self._quiet += dt
            if self._maybe is not None or self._since_drop < 2.0:
                self._booms += 1  # it was one big hit, not the kick coming back
                self._maybe, self._since_drop = None, 9.0
        elif self.drive > 0.85:
            if self._quiet > 4.0:
                expected = phrase is None or chorus or near and coming < 4.5 or self._due > 0
                if self._booms or not expected:
                    self._maybe = [0.0, 0 if expected else -6]
                else:
                    back = True
            self._quiet = 0.0
        if self._maybe is not None:  # two more kicks settle it, or eight if the deck disagrees
            self._maybe[0] += dt
            self._maybe[1] += self.kick
            if self._maybe[1] >= 2 and self._maybe[0] > 0.6 and self.drive > 0.85:
                back, self._maybe = True, None

        # Some drops follow a build that's just as heavy. The deck can say one is due, but
        # only a hit we hear lets it go.
        self._since_drop += dt
        if self._due and (self.kick or self.beat) and self.lift < 0.95 and self.drive > 0.5:
            back, self._due, self._maybe = True, 0.0, None
        self.drop = back and self._since_drop > 4.0  # one drop, however we noticed it
        if self.drop:
            self._since_drop, self._booms = 0.0, 0
        self.burst = 1.0 if self.drop else self.burst * math.exp(-dt / 0.9)
        return self
