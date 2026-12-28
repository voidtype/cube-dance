"""Automix for the Simple CDJ app: picks songs from the open list and mixes them, as a DJ would.

The next song comes in underneath without its bass, in time, so that its drop lands as the last one
gives up its own. That's also when the lights go over to it. Moving the crossfader takes it back.
"""

from __future__ import annotations

import random
import threading
import time

import numpy as np

BLEND, TAIL = 64, 16  # beats: the next song under this one, then this one leaving
HOLD = .47  # both heard, and still plainly this side's
PLAIN = 8.  # seconds, for songs that can't be put in time
_NOTES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def wheel(key: str) -> tuple[int, bool] | None:
    """A key as its place on the circle of fifths, with minors at their relative major's."""
    key = (key or "").strip()
    if key[:-1].isdigit() and key[-1:].upper() in ("A", "B"):  # Camelot, such as 8A
        return (int(key[:-1]) - 8) % 12, key[-1].upper() == "A"
    if key[:1].upper() not in _NOTES:
        return None
    note = _NOTES[key[0].upper()] + (key[1:2] in ("#", "♯")) - (key[1:2] in ("b", "♭"))
    minor = "m" in key[1:] and "maj" not in key.lower()
    return (note + 3 * minor) * 7 % 12, minor


def in_key(a: str, b: str) -> bool:
    a, b = wheel(a), wheel(b)
    return bool(a and b) and (a[0] - b[0] + 1) % 12 <= (2 if a[1] == b[1] else 1) and (a[1] == b[1] or a[0] == b[0])


def stretch(own, theirs) -> float | None:
    """The speed that puts a song in time with another, or ``None`` if they're too far apart."""
    if not own or not theirs:
        return None
    rate = min((theirs / own * k for k in (1, 2, .5)), key=lambda r: abs(r - 1))
    return rate if .92 <= rate <= 1.08 else None


def way_in(deck) -> tuple[float, float]:
    """``(where to start it, where it takes over)`` in seconds: its first drop, with a run-up."""
    grid = deck.bundle.grid
    if grid is None or len(grid.downbeats) < BLEND // 2:
        return deck.cue_at / deck.track.sr, deck.cue_at / deck.track.sr + PLAIN
    first = int(np.argmax(grid.beats == 1))
    drop = first + BLEND
    parts = deck.bundle.structure.phrases(grid) if deck.bundle.structure else ()
    for part in parts:
        at = int(np.searchsorted(grid.times, part.time))
        if part.kind == "chorus" and at >= first + BLEND // 2:
            drop = at
            break
    drop = min(drop, len(grid.times) - 1)
    start = max(first, drop - (BLEND if drop - first >= BLEND else BLEND // 2))
    return float(grid.times[start]), float(grid.times[drop])


def way_out(deck, needs: float) -> float:
    """Where the next song should come in, in seconds: after a late chorus, with ``needs`` seconds left."""
    now, end = deck.seconds + .5, deck.track.duration
    grid = deck.bundle.grid
    if grid is None or not len(grid.downbeats):
        return max(now, end - needs)
    latest = min(end, float(grid.times[-1])) - needs
    parts = deck.bundle.structure.phrases(grid) if deck.bundle.structure else ()
    late = [b.time for a, b in zip(parts, parts[1:]) if a.kind == "chorus" != b.kind and b.time > .5 * end]
    late += [p.time for p in parts if p.kind == "outro"]
    ahead = [t for t in late if now <= t <= latest]
    if ahead:
        return min(ahead)
    if parts and now > .5 * end:  # joined late: the next change of any kind
        ahead = [p.time for p in parts if now <= p.time <= latest]
        if ahead:
            return min(ahead)
    bars = grid.downbeats[::4] if now <= latest - 10 else grid.downbeats
    ahead = bars[(bars >= now) & (bars <= latest)]
    return float(ahead[-1]) if len(ahead) else now


class AutoMix:
    def __init__(self, mix, songs, stars=frozenset(), rng=random):
        self.mix, self.songs, self.stars, self.rng = mix, songs, stars, rng
        self.on = False
        self.line = ""  # what it's up to, for the window
        self._played = []  # song ids, latest last
        self._gone = [None, None]  # the player last mixed out of each deck
        self._bad = set()
        self._fresh = False  # just turned on, or a song it chose is to start by itself
        self._out = None  # (this player, next player, where to start, when it takes over, when to go)
        self._blend = None  # (from, to, start, takeover, end) in the next song's seconds
        self._set = None  # where it last put the crossfader
        self._asked = None
        self._wait = 0.
        self._thread = None

    def toggle(self) -> None:
        self.on = not self.on
        self._blend = self._out = self._asked = self._set = None
        self._fresh, self._wait, self.line = self.on, 0., ""
        if self.on and (self._thread is None or not self._thread.is_alive()):
            self._thread = threading.Thread(target=self._run, name="cdj-automix", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while self.on and not self.mix._stop.is_set():
            try:
                self.tick()
            except Exception as exc:  # the song that's on carries on
                self.on, self.mix.problem = False, f"Automix stopped: {exc}"
            time.sleep(.01)

    # --- One look at the decks -------------------------------------------------
    def tick(self) -> None:
        mix = self.mix
        if self._set is not None and mix.crossfade != self._set:
            self.on, self.line = False, ""  # somebody took the crossfader
            return
        if self._blend:
            return self._carry_on()
        decks = mix.decks
        live = [i for i in (0, 1) if decks[i].playing]
        if not live:
            return self._begin()
        lead = max(live, key=mix.volume)
        self._fresh = False
        this, other = decks[lead], decks[1 - lead]
        if this.song and (not self._played or self._played[-1] != this.song.id):
            self._played.append(this.song.id)
        if other.playing:  # it was turned on part way through somebody's own mix: finish that
            now = this.seconds
            self._blend = other, this, now, now, now + PLAIN
            return
        if self._asked is this.song:
            self._asked = None  # it arrived
        self._move(float(lead), .01)
        self._ease(this)
        if other.song is None or other is self._gone[1 - lead]:
            self.line = "Finding the next song"
            return self._fetch(1 - lead, this)
        self._asked = None
        if self._out is None or self._out[0] is not this or self._out[1] is not other or this.seconds > self._out[4] + .3:
            start, takeover = way_in(other)
            rate = stretch(other.track_bpm, this.bpm) or 1.
            needs = (takeover - start) / rate * this.rate + TAIL * 60 / (this.track_bpm or 120)
            self._out = this, other, start, takeover, way_out(this, needs)
        left = max(0, self._out[4] - this.seconds) / this.rate
        self.line = f"Next: {other.song.title[:40]} in {int(left) // 60}:{int(left) % 60:02d}"
        if left <= 0:
            self._bring_in(1 - lead)

    def _begin(self) -> None:
        """Nothing is playing: start a song, unless somebody paused one."""
        mix = self.mix
        near = int(mix.crossfade > .5)
        d = mix.decks[near]
        ended = d.song is not None and d.frame >= len(d.track.samples) - 2
        if d.song and not ended and d is not self._gone[near]:
            if self._fresh:
                self._fresh = False
                self._press(near, "play")
            else:
                self.line = "Paused"
            return
        self._fresh = True
        self.line = "Finding a song"
        self._fetch(near, None)

    def _fetch(self, i: int, after) -> None:
        mix = self.mix
        if mix.loading[i] or time.monotonic() < self._wait:
            return
        if self._asked:  # the last one never arrived
            self._bad.add(self._asked.id)
            self._asked, self._wait = None, time.monotonic() + 2
            return
        self._asked = self.choose(after)
        if self._asked is None:
            self.line, self._wait = "No songs to mix in this list", time.monotonic() + 2
            return
        chosen = mix.selected
        mix.load(i, self._asked)
        mix.selected = chosen

    def choose(self, after):
        """The next song: not heard lately, close in speed, with a beat grid and its own look, and in key if possible."""
        songs = [s for s in self.songs() if s.bpm and (s.seconds or 0) >= 90 and s.id not in self._bad]
        fresh = [s for s in songs if s.id not in set(self._played)]
        if not fresh and songs:  # all heard: go round again, but not with one from just now
            self._played = self._played[-min(len(songs) - 1, 10):] if len(songs) > 1 else self._played[-1:]
            fresh = [s for s in songs if s.id not in set(self._played)]
        if not fresh:
            return None
        if after is None or not after.bpm:
            speed, key = None, ""  # the first one: any speed will do
        else:
            speed, key = after.bpm, after.song.key if after.song else ""

        def rank(s):
            rate = stretch(s.bpm, speed) if speed else 1.
            return rate is None, not (s.analysis and s.analysis.exists()), s.id not in self.stars, rate is not None and abs(rate - 1) > .04, bool(key) and not in_key(key, s.key)

        best = min(map(rank, fresh))
        return self.rng.choice([s for s in fresh if rank(s) == best])

    # --- The mix itself --------------------------------------------------------
    def _bring_in(self, i: int) -> None:
        mix = self.mix
        this, other, start, takeover, _ = self._out
        rate = stretch(other.track_bpm, this.bpm)
        in_time = rate is not None and other.bundle.grid is not None and this.bundle.grid is not None
        with mix._lock:
            other.move(start)
            other.rate = rate if in_time else 1.
            other.key_lock = abs(other.rate - 1) > .06  # a small bend sounds better than the splicing
            other.level, other.low_cut = this.level, in_time
        self._set = mix.crossfade = float(1 - i)
        self._press(i, "play")
        if in_time:
            self._press(i, "sync")
        else:
            takeover = start + PLAIN
        tail = TAIL * 60 / (other.track_bpm or 120) if in_time else PLAIN
        self._blend = this, other, start, takeover, takeover + tail
        self._out = None

    def _carry_on(self) -> None:
        mix = self.mix
        old, new, start, takeover, end = self._blend
        i = next((i for i in (0, 1) if mix.decks[i] is new and mix.decks[1 - i] is old), None)
        if i is None:  # another song was loaded over one of them
            self._blend = None
            return
        if not new.playing:
            if new.frame < len(new.track.samples) - 2:
                return  # paused: so is the mix
            end = new.seconds
        now = new.seconds
        self.line = f"Mixing in {new.song.title[:40]}" if new.song else ""
        if now < takeover and old.playing:
            self._place(i, HOLD * min(1., (now - start) / max(.01, (takeover - start) / 2)))
            return
        if new.low_cut or not old.low_cut:
            with mix._lock:
                new.low_cut, old.low_cut = False, True
                new.filter_state.fill(0.)
                old.filter_state.fill(0.)
        done = 1. if not old.playing or end <= takeover else min(1., (now - takeover) / (end - takeover))
        self._place(i, 1 - HOLD + HOLD * done)
        if done >= 1:
            with mix._lock:
                old.playing = old.low_cut = False
            self._gone[1 - i] = old
            self._blend = None

    def _place(self, i: int, across: float) -> None:
        """Put the crossfader ``across`` the way to deck ``i``, never back."""
        x = self.mix.crossfade
        across = max(across, x if i else 1 - x)
        self._set = self.mix.crossfade = across if i else 1 - across

    def _move(self, to: float, by: float) -> None:
        x = self.mix.crossfade
        self._set = self.mix.crossfade = to if abs(to - x) <= by else x + (by if to > x else -by)

    def _ease(self, d) -> None:
        """Bring a song back to its own speed, too slowly to notice."""
        if d.rate != 1 and self._played and len(self._played) > 1:
            step = 3e-5
            d.rate = 1. if abs(d.rate - 1) <= step else d.rate + (step if d.rate < 1 else -step)

    def _press(self, i: int, button: str) -> None:
        chosen = self.mix.selected
        self.mix.control(i, button)
        self.mix.selected = chosen
