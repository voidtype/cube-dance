"""Ears and timing for a program made for one song. What it looks like is up to the program.

``Hero`` hears the sound a song is known for, ``Score`` knows where the song is (intro, breakdown,
blackout, drop, storm) and ``Place`` describes where each light is. Everything is in beats, so it
holds at any pitch, and nothing fires unless it's heard. See docs/programs.md for programs.

    def setup(cube):
        return {"hero": Hero("lead"), "score": Score(), "at": Place(cube)}

    def render(f, rgb):
        s = f.state["score"].follow(f, f.state["hero"])
        ...draw the world, the kick and s.storm...
        rgb *= s.light
        ...draw the hero, times s.hero_light, last so it stays on top...
"""

from __future__ import annotations

import numpy as np

from .listen import Listener

TAU = 2 * np.pi


class Hero:
    """Hears the sound a song is known for. ``note`` is True as each one starts.

    ``lead``   a clear tone with gaps, like a synth riff. ``low`` and ``high`` in Hz.
    ``voice``  a singer or a long line: ``level`` follows it, ``note`` marks the syllables.
    ``bass``   a growling or bouncing bass. ``pitch`` is how open it sounds.
    ``stab``   chords, pianos and brass: sudden, wide and mid-range.
    ``drums``  the break itself: kicks, snares and hats.
    """

    RANGES = {"lead": (300, 1500), "voice": (250, 1400), "bass": (45, 260), "stab": (300, 2000), "drums": (0, 2000)}

    def __init__(self, kind="lead", low=None, high=None):
        self.kind = kind
        lo, hi = self.RANGES[kind]
        self.low, self.high = low or lo, high or hi
        self.on = self.note = False
        self.level = self.pitch = self.held = self.shine = 0.0
        self.since = 9.0
        self.full, self.loudest, self._dip, self._smooth = 1e-3, 1e-3, 9.0, 0.0

    def hear(self, audio, ear, dt, span=0.46):
        self.since += dt
        self.note = False
        wave = audio.wave
        if dt <= 0:
            return self
        if self.kind == "drums" or wave is None or len(wave) < 64:
            self.note = ear.kick or ear.snap
            self.pitch = 0.85 if ear.snap else 0.15 if ear.kick else self.pitch
            level = max(ear.thump, ear.crack, 0.6 * ear.air)
            self.on = level > 0.5
        else:
            mono = np.asarray(wave).mean(axis=1)
            # 192 points at about 4.4 kHz, so a bin is 4.3 Hz wide
            spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono)
            a, b = int(self.low / 4.31), max(int(self.low / 4.31) + 4, min(505, int(self.high / 4.31)))
            part = spec[a:b]
            loud = float(np.sqrt(np.square(mono).mean()))
            self.loudest = max(self.loudest * np.exp(-dt / 300),
                               self.loudest + (loud - self.loudest) * (1 - np.exp(-dt)), 1e-3)
            top = int(part.argmax())
            if self.kind in ("lead", "voice"):
                rest = np.sort(spec[max(0, a - 20):min(512, b + 200)])
                clear = float(part[top] / (rest[:len(rest) * 3 // 5].mean() + 1e-4))
                now, floor = float(part[top]), 0.05
                self.pitch += (np.log2((a + top) / a) / np.log2(b / a) - self.pitch) * (0.6 if clear > 4 else 0)
            else:
                now, clear = float(np.sqrt(np.square(part).sum())), 9.0
                floor = 0.25 if self.kind == "bass" else 0.2
                wide = spec[14:460]
                centre = float((wide * np.arange(14, 460)).sum() / (wide.sum() + 1e-6)) * 4.31
                self.pitch += (np.clip((centre - 150) / 750, 0, 1) - self.pitch) * 0.4
            # Loud for this song lately, but never less than a real part of the mix
            self.full = max(now, self.full * np.exp(-dt / 25), floor * self.loudest)
            level = min(1.0, now / (0.75 * self.full))
            # The lead must stand clear of the noise. A voice may be breathy.
            need = {"lead": 5.0, "voice": 3.2}.get(self.kind, 0)
            was, self.on = self.on, level > (0.42 if self.on else 0.6) and clear > need * (0.7 if self.on else 1)
            jump = {"lead": 1.8, "voice": 1.9, "bass": 1.5, "stab": 1.5}[self.kind]
            again = was and level > 0.6 and level > jump * self._dip + 0.1
            self.note = self.since > (0.06 if self.kind == "lead" else 0.10) and self.on and (not was or again)
            if self.note:
                self._dip = level
            elif self.on:
                self._dip = min(self._dip * np.exp(dt / 0.5), level)
            else:
                level *= 0.3 if self.kind in ("lead", "voice") else 1
        if self.note:
            self.since = 0.0
        self.level += (level - self.level) * (1 - np.exp(-dt / (0.025 if level > self.level else 0.09)))
        self.shine += (self.on - self.shine) * (1 - np.exp(-dt / (0.10 if self.on else 0.4)))
        self.held += (self.on - self.held) * (1 - np.exp(-dt / (4.5 * span)))
        return self


class Place:
    """Where every light is, in the terms the shapes use."""

    def __init__(self, cube):
        self.n = cube.n
        self.x, self.y, self.z = (cube.xyz / np.abs(cube.xyz).max(axis=0)).T
        self.up = cube.xyz01[:, 1]
        self.around = np.arctan2(self.z, self.x) / TAU % 1.0
        self.post = np.zeros(cube.n, bool)
        self.post[np.flatnonzero(cube.posts)] = True
        self.corner = np.zeros(cube.n, bool)
        self.corner[np.flatnonzero(cube.corners)] = True
        self.quarter = (np.arctan2(self.z, self.x) / (np.pi / 2) % 4).astype(int)
        run = np.zeros(cube.n, int)
        for i, part in enumerate(cube.runs):
            run[part] = i
        self.run, self.lane = run, cube.rng.random(len(cube.runs))[run]
        self.grain = cube.rng.random(cube.n).astype(np.float32)
        gaps = np.linalg.norm(cube.xyz[:, None] - cube.corner_xyz[None], axis=2)
        self.gaps = gaps / 2.6  # to each corner, 1 is one edge
        self.arm = self.gaps.min(axis=1) * 2  # 0 in a corner, 1 in the middle of an edge
        self.near = gaps.argmin(axis=1)
        # The twelve edges in an order where each one touches the next where it can
        flat = np.abs(np.stack((self.x, self.y, self.z), 1))
        axis = flat.argmin(axis=1)
        walk = {(1, 1, 1): 0, (0, -1, 1): 1, (1, -1, 1): 2, (2, 1, 1): 3, (1, 1, -1): 4, (0, 1, -1): 5,
                (1, -1, -1): 6, (2, -1, -1): 7, (0, -1, -1): 8, (2, 1, -1): 9, (0, 1, 1): 10, (2, -1, 1): 11}
        s = np.where(np.stack((self.x, self.y, self.z), 1) >= 0, 1, -1)
        self.edge = np.array([walk[(a, *(int(v) for j, v in enumerate(p) if j != a))] for a, p in zip(axis, s)])
        self.across = (self.x + self.z) / 2
        self.radius = np.sqrt(self.x**2 + self.y**2 + self.z**2) / np.sqrt(3)


class Score:
    """Where the song is, from what's heard and from the deck if there is one.

    ``ear``     the Listener: ``ear.beat``, ``ear.thump`` and so on
    ``span``    seconds in a beat
    ``drive``   0-1, how much of the beat is there. Low in a breakdown.
    ``storm``   0-1, the chorus or drop section
    ``opened``  beats with a kick so far, so ``opened // 32`` counts the acts of an intro
    ``calm``    beats since the drive went away
    ``togo``    beats to the next chorus if the deck knows, else 99
    ``drop``    True on the frame a drop lands
    ``since``   beats since the last drop, 999 before the first
    ``drops``   how many so far
    ``scene``   goes up every eight bars, counted from the drop
    ``light``, ``hero_light``   multiply by these: they fade to black before a drop, the hero last
    """

    def __init__(self, fade=True):
        self.fade, self.ear = fade, Listener()
        self._clear()
        self.light = self.hero_light = 1.0
        self.drive = 0.0
        self.span = 0.46

    def _clear(self):
        self.storm = self.calm = self._steady = self._wait = 0.0
        self.opened = self.drops = self._began = 0
        self.since, self.togo = 999.0, 99.0
        self.drop = self._raging = self._rested = self._ready = self._verse = False
        self._late = 0.0

    def follow(self, f, hero=None):
        a, dt = f.audio, f.dt
        ear = self.ear.hear(f)
        if f.discontinuity:
            self._clear()
        self.span = span = 60 / a.bpm if a.bpm else 0.46
        if hero is not None:
            hero.hear(a, ear, dt, span)
        beats = dt / span
        self.since = min(999.0, self.since + beats)
        settled = self.since > 20 and self.opened >= 8
        self._steady = self._steady + beats if ear.drive > 0.8 else 0.0
        if self._steady > 5 or self.opened < 8 and ear.beat and ear.rumble > 0.4:
            self._raging = True
        elif ear.drive < 0.4 and settled:
            self._raging = False
        self.drive = (ear.drive if settled else max(ear.drive, 0.85)) * (1.0 if self._raging else 0.2)
        self.calm = self.calm + beats if self.drive < 0.5 else 0.0
        self._rested = self._rested or self.calm > 10
        if ear.beat and self.drive > 0.4:
            self.opened += 1
        song = f.track if f.track and f.track.phrase else None
        chorus = bool(song and song.phrase.kind == "chorus")
        nearly = song and not chorus and song.next_phrase and song.next_phrase.kind == "chorus"
        self.togo = togo = song.next_phrase_in / span if nearly and song.next_phrase_in is not None else 99.0
        if self._rested and self.since > 20 and (ear.drop or self._steady > 3) and (chorus or togo < 8 or not song):
            self._ready = True  # the weight is back. Land it on a beat, the deck's if it's close.
        heard = f.energy > 0.15 and (max(ear.thump, ear.rumble, ear.drive) > 0.5 or hero is not None and hero.held > 0.25)
        # The deck says a chorus just started, and there's a beat under it
        came = bool(chorus and self._verse and self.since > 20 and a.beat < 0.4 and heard)
        self.drop = bool(came or self._ready and ear.beat and (togo > 90 or togo < 0.3)
                         or self._wait > 0 and (togo < 0.15 or togo > 90 and a.beat < 0.4) and heard)
        if self.drop:
            self._ready = self._rested = self._verse = False
            self._wait = 0.0
            self._raging, self.since, self._began, self.storm = True, 0.0, ear.beats, 1.0
            self.drops += 1
        if song and not chorus:
            self._verse, self._late = True, 0.0
        elif self._verse:
            self._late += beats
            self._verse = self._late < 2.5
        full = self.drive * (1.0 if chorus or not song else 0.55 if self.drops else 0.35)
        full = 1.0 if self.since < 20 else full
        self.storm += (full - self.storm) * (1 - np.exp(-dt / (1.0 if full > self.storm else 2.0)))
        self.scene = (ear.beats - self._began) // 32
        # Out of a breakdown: down to black over eight beats, the hero last. A loop puts it back.
        if self.fade and self.calm > 10 and togo < 8 and self.since > 2:
            self._wait = 2.5
            to, hero_to = np.clip((togo - 1) / 6, 0, 1) ** 1.5, np.clip((togo - 1) / 2.5, 0, 1)
        else:
            self._wait = self._wait - beats if togo > 90 and not self.drop else 0.0
            to = hero_to = 0.0 if self._wait > 0 else 1.0
        for name, goal in (("light", to), ("hero_light", hero_to)):
            now = getattr(self, name)
            slow = 0.03 if self.since < 3 or goal < now else 0.5
            setattr(self, name, float(now + (goal - now) * (1 - np.exp(-dt / slow))))
        return self
