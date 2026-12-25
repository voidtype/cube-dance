"""What the deck knows about the song that's playing, for programs to read as ``f.track``.

Everything here is information to prepare with. It never supplies time, beats or events
to the lights; those come from the live sound. The binary layouts follow Deep Symmetry's
Beat Link (BeatGrid, CueList, Util.phraseLabel) and Crate Digger (rekordbox_anlz.ksy).
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from functools import cached_property
import struct

import numpy as np


@dataclass(frozen=True)
class Cue:
    """A hot cue, memory point or saved loop. Times are seconds into the track."""

    time: float
    name: str = ""
    hot: str = ""  # "A" to "H" for a hot cue, empty for a memory point
    colour: tuple[float, float, float] | None = None
    loop_end: float | None = None


@dataclass(frozen=True)
class Phrase:
    """A section found by rekordbox's phrase analysis, such as "Up 1" or "Chorus 2"."""

    time: float
    name: str
    end: float
    fill: float | None = None  # when the fill at the end of the section starts

    @property
    def kind(self) -> str:
        """The name without its number: intro, verse, bridge, up, down, chorus or outro."""
        return self.name.split(" ")[0].lower()


@dataclass(frozen=True, eq=False)
class BeatGrid:
    times: np.ndarray  # (N,) seconds
    beats: np.ndarray  # (N,) 1 to 4

    @cached_property
    def bars(self) -> np.ndarray:
        """Bar number of each beat. Beats before the first downbeat are bar 0."""
        return np.cumsum(self.beats == 1)

    @cached_property
    def downbeats(self) -> np.ndarray:
        return self.times[self.beats == 1]

    def time_of(self, beat: int) -> float:
        """Seconds of a rekordbox beat number, which counts from one."""
        return float(self.times[min(max(beat, 1), len(self.times)) - 1])


@dataclass(frozen=True)
class Structure:
    mood: str  # "high", "mid" or "low"
    end_beat: int
    entries: tuple[tuple[int, str, int], ...]  # (first beat, name, first beat of the fill or 0)

    def phrases(self, grid: BeatGrid | None) -> tuple[Phrase, ...]:
        if grid is None:
            return ()  # rekordbox stores beat numbers, which mean nothing without the grid
        starts = [e[0] for e in self.entries] + [self.end_beat]
        return tuple(
            Phrase(grid.time_of(beat), name, grid.time_of(max(beat, end)),
                   grid.time_of(fill) if beat < fill < end else None)
            for (beat, name, fill), end in zip(self.entries, starts[1:])
        )


def parse_beat_grid(blob: bytes) -> BeatGrid | None:
    """A 0x4602 reply: 20 header bytes, then 16 little-endian bytes for each beat."""
    n = (len(blob) - 20) // 16
    if n <= 0:
        return None
    rows = np.frombuffer(blob, np.dtype([("beat", "<u2"), ("bpm", "<u2"), ("ms", "<u4"), ("_", "V8")]), n, 20)
    times = rows["ms"].astype(np.float64) / 1000
    beats = rows["beat"].astype(np.int64)
    if (np.diff(times) < 0).any() or not ((beats >= 1) & (beats <= 4)).all():
        raise ValueError("Implausible beat grid")
    return BeatGrid(times, beats)


# Memory points store one of rekordbox's eight colour numbers. 0 is no colour.
_MEMORY_COLOURS = {
    1: (1.0, 0.686, 0.686), 2: (1.0, 0.0, 0.0), 3: (1.0, 0.784, 0.0), 4: (1.0, 1.0, 0.0),
    5: (0.0, 1.0, 0.0), 6: (0.0, 1.0, 1.0), 7: (0.0, 0.0, 1.0), 8: (0.502, 0.0, 0.502),
}


def _hot(number: int) -> str:
    return chr(64 + number) if 0 < number <= 26 else ""


def _sorted(cues) -> tuple[Cue, ...]:
    return tuple(sorted(cues, key=lambda c: (c.time, c.hot)))


def parse_cues(blob: bytes) -> tuple[Cue, ...]:
    """An original 0x4702 reply: 36 bytes for each cue, times in 1/150 s."""
    cues = []
    for at in range(0, len(blob) - 35, 36):
        loop, flag, number = blob[at:at + 3]
        if flag or number:
            start, end = struct.unpack_from("<II", blob, at + 12)
            cues.append(Cue(start / 150, hot=_hot(number), loop_end=end / 150 if loop else None))
    return _sorted(cues)


def parse_extended_cues(blob: bytes, count: int) -> tuple[Cue, ...]:
    """A 0x4e02 reply: variable-length entries with names and colours, times in ms."""
    cues, at = [], 0
    for _ in range(count):
        size = struct.unpack_from("<I", blob, at)[0]
        entry = blob[at:at + size]
        if size < 20 or len(entry) < size:
            raise ValueError("Truncated cue list")
        at += size
        number, flag = entry[4], entry[6]
        if not (flag or number):
            continue
        start, end = struct.unpack_from("<II", entry, 12)
        length = struct.unpack_from("<H", entry, 0x48)[0] if size > 0x49 else 0
        name = entry[0x4A:0x4A + max(0, length - 2)].decode("utf-16-le", "replace").strip()
        if number:
            rgb = entry[length + 0x4F:length + 0x52]
            colour = tuple(v / 255 for v in rgb) if len(rgb) == 3 and any(rgb) else None
        else:
            colour = _MEMORY_COLOURS.get(entry[0x22]) if size > 0x22 else None
        cues.append(Cue(start / 1000, name, _hot(number), colour, end / 1000 if flag == 2 else None))
    return _sorted(cues)


_MASK = bytes.fromhex("cbe1eefae5eeadeee9d2e9ebe1e9f3e8e9f4e1")
_VERSES = {1: "Intro", 8: "Bridge", 9: "Chorus", 10: "Outro"}
_LOW = {**_VERSES, **dict.fromkeys((2, 3, 4), "Verse 1"), **dict.fromkeys((5, 6, 7), "Verse 2")}
_MID = {**_VERSES, **{i: f"Verse {i - 1}" for i in range(2, 8)}}


def _phrase_name(mood: int, kind: int, k1: int, k2: int, k3: int) -> str:
    if mood == 1:
        if kind in (1, 5, 6):
            return f"{({1: 'Intro', 5: 'Chorus', 6: 'Outro'}[kind])} {1 if k1 == 1 else 2}"
        if kind == 2:
            return "Up 3" if k2 else "Up 2" if k3 else "Up 1"
        return "Down" if kind == 3 else "Unknown"
    return (_LOW if mood == 3 else _MID).get(kind, "Unknown")


def parse_structure(blob: bytes) -> Structure | None:
    """A PSSI tag from a 0x4f02 reply: 4 length bytes, the tag header, then the phrases."""
    tag = blob[4:]
    if tag[:4] != b"PSSI":
        raise ValueError("Not a song structure tag")
    size, count = struct.unpack_from(">IH", tag, 12)
    body = tag[18:struct.unpack_from(">I", tag, 8)[0]]
    if not count:
        return None
    if size < 24 or len(body) < 14 + count * size:
        raise ValueError("Truncated song structure")
    if struct.unpack_from(">H", body)[0] > 20:  # exports to USB scramble everything from here on
        body = bytes(b ^ ((_MASK[i % len(_MASK)] + count) & 0xFF) for i, b in enumerate(body))
    mood, end_beat = struct.unpack_from(">H6xH", body)
    entries = []
    for at in range(14, 14 + count * size, size):
        beat, kind = struct.unpack_from(">2xHH", body, at)
        k1, k2, k3, fill = (body[at + i] for i in (7, 9, 19, 21))
        fill_at = struct.unpack_from(">H", body, at + 22)[0] if fill else 0
        entries.append((beat, _phrase_name(mood, kind, k1, k2, k3), fill_at))
    if [e[0] for e in entries] != sorted(e[0] for e in entries):
        raise ValueError("Implausible song structure")
    return Structure({1: "high", 3: "low"}.get(mood, "mid"), end_beat, tuple(entries))


@dataclass(frozen=True, eq=False)
class Track:
    """The song on the deck the audience hears, read by programs as ``f.track``.

    Times such as ``elapsed`` are seconds into the track. Everything ending in ``_in`` is
    real seconds from now at the deck's current pitch, or None if there's nothing ahead.
    """

    id: str = ""  # stays the same until another track is loaded
    title: str = ""
    artist: str = ""
    album: str = ""
    genre: str = ""
    key: str = ""
    label: str = ""
    comment: str = ""
    year: int | None = None
    bpm: float | None = None  # as playing now, pitch included
    duration: float | None = None
    elapsed: float | None = None
    rate: float = 1.0  # playback speed, 1.0 at normal pitch. 0 if not moving forwards
    grid: BeatGrid | None = None
    cues: tuple[Cue, ...] = ()
    phrases: tuple[Phrase, ...] = ()
    mood: str = ""  # rekordbox's "high", "mid" or "low"

    def _until(self, time: float | None) -> float | None:
        if time is None or self.elapsed is None or self.rate <= 0:
            return None
        return max(0.0, time - self.elapsed) / self.rate

    @property
    def remaining(self) -> float | None:
        """Seconds of the track left, not adjusted for pitch, as the deck shows it."""
        if self.duration is None or self.elapsed is None:
            return None
        return max(0.0, self.duration - self.elapsed)

    @property
    def progress(self) -> float | None:
        """How far through the track, 0 to 1."""
        if not self.duration or self.elapsed is None:
            return None
        return min(1.0, self.elapsed / self.duration)

    # --- Beats and bars ---

    @cached_property
    def _beat(self) -> int:
        """Index of the current beat in the grid, or -1 before it starts or without one."""
        if self.grid is None or self.elapsed is None:
            return -1
        return int(np.searchsorted(self.grid.times, self.elapsed + 1e-6, side="right")) - 1

    @property
    def beat(self) -> int | None:
        """Beat of the bar, 1 to 4."""
        return int(self.grid.beats[self._beat]) if self._beat >= 0 else None

    @property
    def bar(self) -> int | None:
        """Bar of the track, counting from 1. A pickup before the first downbeat is 0."""
        return int(self.grid.bars[self._beat]) if self._beat >= 0 else None

    def _next(self, times) -> float | None:
        if times is None or self.elapsed is None:
            return None
        i = int(np.searchsorted(times, self.elapsed + 1e-6, side="right"))
        return self._until(float(times[i])) if i < len(times) else None

    @property
    def next_beat_in(self) -> float | None:
        return self._next(self.grid.times) if self.grid else None

    @property
    def next_bar_in(self) -> float | None:
        return self._next(self.grid.downbeats) if self.grid else None

    # --- Phrases ---

    @cached_property
    def _phrase(self) -> int:
        if self.elapsed is None:
            return -1
        return bisect_right([p.time for p in self.phrases], self.elapsed + 1e-6) - 1

    @property
    def phrase(self) -> Phrase | None:
        p = self.phrases[self._phrase] if self._phrase >= 0 else None
        return p if p and self.elapsed < p.end else None

    @property
    def next_phrase(self) -> Phrase | None:
        i = self._phrase + 1
        return self.phrases[i] if self.elapsed is not None and i < len(self.phrases) else None

    @property
    def next_phrase_in(self) -> float | None:
        return self._until(self.next_phrase.time) if self.next_phrase else None

    @property
    def phrase_progress(self) -> float:
        """How far through the current phrase, 0 to 1."""
        p = self.phrase
        return (self.elapsed - p.time) / (p.end - p.time) if p else 0.0

    @property
    def in_fill(self) -> bool:
        p = self.phrase
        return bool(p and p.fill is not None and self.elapsed >= p.fill)

    # --- Cues ---

    @property
    def next_cue(self) -> Cue | None:
        if self.elapsed is None:
            return None
        return next((c for c in self.cues if c.time > self.elapsed + 1e-6), None)

    @property
    def next_cue_in(self) -> float | None:
        return self._until(self.next_cue.time) if self.next_cue else None
