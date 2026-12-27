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

import functools
import zlib

import numpy as np

from .fast import minus, most, total
from .listen import Listener, halfway

TAU = 2 * np.pi
_BINS = np.arange(14, 460)


@functools.lru_cache(maxsize=8)
def _hanning(count):
    return np.hanning(count)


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
            mono = halfway(np.asarray(wave))
            # 192 points at about 4.4 kHz, so a bin is 4.3 Hz wide
            spec = np.abs(np.fft.rfft(mono * _hanning(len(mono)), 1024)) / len(mono)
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
                centre = float((wide * _BINS).sum() / (wide.sum() + 1e-6)) * 4.31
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
        self.storm = self.calm = self._steady = self._even = self._wait = 0.0
        self.opened = self.drops = self._began = 0
        self.since, self.togo = 999.0, 99.0
        self.drop = self._raging = self._rested = self._ready = self._verse = False
        self._late = 0.0
        self._fresh = True  # nothing but a chorus heard of so far
        self._here = self._before = None
        self._looped = False
        self._hop = 99.0  # beats since the deck last went back
        self._left = self._in = 0.0
        self._weight = self._heaviest = 0.0  # of the low end: now, and the most before this phrase
        self._start = self._name = None  # the phrase and the song being heard
        self._early = False  # the drop came before the chorus the deck has marked

    def _landed_early(self, a, song, chorus, here, span, dt) -> bool:
        """Whether the drop just landed on a phrase the deck doesn't call a chorus.

        That takes a breakdown, then a low end well above anything heard in the song so far,
        right as a phrase starts.
        """
        wave = getattr(a, "wave", None)
        if wave is None or len(wave) < 32 or not song or here is None:
            return False
        total = np.cumsum(np.mean(wave, axis=1, dtype=np.float64))
        n = len(total) // 16  # average away all but the low end, which isn't auto-levelled
        loud = float(np.sqrt(np.mean(np.square((total[n:] - total[:-n]) / n))))
        self._weight += (loud - self._weight) * (1 - np.exp(-dt / 0.12))
        if self._name != getattr(song, "id", None):
            self._name, self._heaviest = getattr(song, "id", None), 0.0
        gone = here - song.phrase.time  # seconds since the phrase began
        if gone > 1.5 * span:
            self._heaviest = max(self._heaviest, self._weight)
        return bool(0 <= gone < 1.5 * span and not chorus and not self._looped and self._rested and self.since > 20
                    and self.opened >= 16 and self._weight > 1.5 * self._heaviest > 0)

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
        self._even += (ear.drive - self._even) * (1 - np.exp(-beats / 4))  # bouncy music dips on most beats
        if self._even > 0.8 or self.opened < 8 and ear.beat and ear.rumble > 0.4:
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
        here = getattr(song, "elapsed", None)
        self._hop += beats
        if here is not None:
            if self._here is not None and here < self._here - 0.09 and not chorus:
                self._looped = True  # the deck went back: a loop or a cue
                self._hop = 0.0
                self._wait = 0.0
                if self.drops and self.since < 2 and self._before:  # that was the end of a loop, not the drop
                    (self._raging, self._rested, self.calm, self.since, self._began, self.drops, self.storm) = self._before
                    self._verse = True
            self._here = here
        self._in = self._in + beats if chorus else 0.0
        early = self._landed_early(a, song, chorus, here, span, dt)
        nearly = song and not chorus and song.next_phrase and song.next_phrase.kind == "chorus"
        self.togo = togo = song.next_phrase_in / span if nearly and not self._early and song.next_phrase_in is not None else 99.0
        self._left = togo if togo < 90 else self._left - beats  # counts on if the deck's data stops
        self._looped = self._looped and (chorus or togo < 17)
        soon = togo < (0.0 if self._looped else 0.15)
        # A beat that only thinned out inside a chorus creeps back too late to be a drop.
        back = self._steady > 3 and not (chorus and not self._verse)
        if self._rested and self.since > 20 and (ear.drop or back) and (chorus or togo < 8 or not song):
            self._ready = True  # the weight is back. Land it on a beat, the deck's if it's close.
        heard = f.energy > 0.15 and (max(ear.thump, ear.rumble, ear.drive) > 0.5 or hero is not None and hero.held > 0.25)
        # The deck says a chorus just started, and there's a beat under it
        came = bool(chorus and self._verse and self.since > 20 and a.beat < (0.6 if self._looped else 0.4) and heard
                    and (not self._looped or self._in > 0.2))
        if self._early and (self._rested or self.since > 72 or not song):
            self._early = False
        if self._early:
            came = False  # it's the same drop still going
        came = came or early or bool(chorus and self._fresh and ear.beat and heard and (song.next_phrase_in or 0) > 16 * span and max(ear.drive, ear.rumble) > 0.5)
        if song and not chorus:
            self._fresh = False
        self.drop = bool(came or self._ready and ear.beat and (togo > 90 and (song or not 0.3 < self._left < 32) and not (chorus and self._looped and self._in < 0.2) or togo < 0.3 and not self._looped)
                         or self._wait > 0 and (soon or not song and self._left < 0.15 and a.beat < 0.4) and heard)
        if self.drop:
            self._before = (self._raging, self._rested, self.calm, self.since, self._began, self.drops, self.storm)
            self._looped = self._fresh = False
            self._ready = self._rested = self._verse = False
            self._wait = 0.0
            self._raging, self.since, self._began, self.storm = True, 0.0, ear.beats, 1.0
            self.drops += 1
            self._early = early
        if song and not chorus:
            self._verse, self._late = True, 0.0
        elif self._verse:
            self._late += beats
            self._verse = self._late < 2.5
        full = (max(self.drive, self._even) if self._raging else self.drive) * (1.0 if chorus or self._early or not song else 0.55 if self.drops else 0.35)
        full = 1.0 if self.since < 20 else full
        self.storm += (full - self.storm) * (1 - np.exp(-dt / (1.0 if full > self.storm else 2.0)))
        self.scene = (ear.beats - self._began) // 32
        # Out of a breakdown: down to black over eight beats, the hero last. A loop puts it back.
        if self.fade and self.calm > 10 and togo < 8 and self.since > 2:
            self._wait = 2.5
            to, hero_to = np.clip((togo - 1) / 6, 0, 1) ** 1.5, np.clip((togo - 1) / 2.5, 0, 1)
        else:
            self._wait = self._wait - beats if togo > 90 and not song and not self.drop else 0.0
            to = hero_to = 0.0 if self._wait > 0 else 1.0
            if self.fade and togo < 1 and self.since > 19 and not self._looped:  # no breakdown first: one dark beat, then the drop
                to, hero_to = 0.1, 0.4
        if self._hop < 4.5 and togo < 8:  # a short loop held before the drop: keep going, don't sit in the dark
            self.togo = 8.0
            to, hero_to = max(to, 0.6), 1.0
        for name, goal in (("light", to), ("hero_light", hero_to)):
            now = getattr(self, name)
            slow = 0.03 if self.since < 3 or goal < now else 0.5
            setattr(self, name, float(now + (goal - now) * (1 - np.exp(-dt / slow))))
        return self


# --- Solids. Each gives metres from every light to a surface, negative inside, so they can be
# cut with each other: max(a, b) is where both are, min(a, b) either, max(a, -b) one without the other.
def turned(xyz, yaw=0.0, pitch=0.0, roll=0.0, at=(0.0, 0.0, 0.0)):
    """The lights as seen by a solid that has been moved and turned (radians)."""
    (a, b), (c, d), (e, g) = ((np.cos(v), np.sin(v)) for v in (yaw, pitch, roll))
    about_y = np.array([[a, 0, -b], [0, 1, 0], [b, 0, a]])
    about_x = np.array([[1, 0, 0], [0, c, d], [0, -d, c]])
    about_z = np.array([[e, g, 0], [-g, e, 0], [0, 0, 1]])
    return (minus(xyz, np.asarray(at)) @ (about_z @ about_x @ about_y).T).astype(np.float32)


def slab(p, half=0.1):
    """A flat sheet across y."""
    return np.abs(p[:, 1]) - half


def ball(p, r=0.8):
    return np.sqrt(total(np.square(p))) - r


def box(p, x=0.6, y=0.6, z=0.6):
    q = minus(np.abs(p), np.array([x, y, z], np.float32))
    return np.sqrt(total(np.square(np.maximum(q, 0)))) + np.minimum(most(q), 0)


def tube(p, r=0.4):
    """An endless pipe along y."""
    return np.hypot(p[:, 0], p[:, 2]) - r


def cone(p, spread=0.5):
    """A beam from the origin along +y that widens as it goes."""
    return np.where(p[:, 1] > 0, np.hypot(p[:, 0], p[:, 2]) - spread * p[:, 1], 9.0)


def donut(p, r=0.9, thick=0.2):
    return np.hypot(np.hypot(p[:, 0], p[:, 2]) - r, p[:, 1]) - thick


def inside(d, edge=0.02):
    """Light the solid itself, with a hard side."""
    return np.clip(0.5 - d / (2 * edge), 0, 1)


def skin(d, width=0.05):
    """Light only where the frame passes through its surface."""
    return np.clip(1.5 - 1.5 * np.abs(d) / width, 0, 1)


class Walkers:
    """Dots that walk along the frame and pick a way at each corner. ``move`` then ``light``."""

    def __init__(self, cube, count=6):
        self.xyz, self.rng, self.count = cube.xyz, cube.rng, count
        self.corner = np.asarray(cube.corner_xyz)
        self.start = self.rng.integers(0, 8, count)
        self.axis = self.rng.integers(0, 3, count)
        self.along = self.rng.random(count)

    def move(self, edges):
        """Go forward by this many edges, one number or one for each dot."""
        self.along = self.along + np.abs(edges)
        for i in np.flatnonzero(self.along >= 1):
            self.start[i] ^= (4, 2, 1)[self.axis[i]]
            self.axis[i] = (self.axis[i] + self.rng.integers(1, 3)) % 3  # never straight back
            self.along[i] %= 1.0

    @property
    def at(self):
        """Where each dot is, in metres."""
        there = self.corner[self.start ^ np.array([4, 2, 1])[self.axis]]
        here = self.corner[self.start]
        return here + (there - here) * self.along[:, None]

    def light(self, size=0.12):
        """Brightness of every light for every dot, shape (lights, dots)."""
        gap = np.zeros((len(self.xyz), self.count), np.float32)
        for k, there in enumerate(self.at.T.astype(np.float32)):
            off = np.subtract.outer(self.xyz[:, k].astype(np.float32), there)
            gap += off * off
        np.sqrt(gap, out=gap)
        gap *= (-1.5 / np.maximum(size, 1e-3)).astype(np.float32) if np.ndim(size) else -1.5 / max(size, 1e-3)
        gap += 1.5
        return np.clip(gap, 0, 1, out=gap)


def flavour(f, count: int) -> int:
    """A number below ``count`` that belongs to this song, so a shared program can wear different colours."""
    song = f.track
    name = f"{song.title}{song.artist}" if song is not None else ""
    return zlib.crc32(name.encode()) % count
