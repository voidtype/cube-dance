"""Finds the program made for the song that's playing.

A program says which song it is for with a plain ``SONG`` dictionary:

    SONG = {"title": "Night Swim (Late Remix)", "artist": "Luke", "bpm": 124, "seconds": 312}

Only ``title`` is needed. Tags are rarely spelled the same twice ("01 - Luke - Night Swim",
"Night Swim feat. Someone [320]"), so songs are compared by the three-letter pieces they share.
Pieces that few songs have count for more and word order doesn't matter. The best score wins,
but only if it's a good one: no match is better than another song's show.
"""

from __future__ import annotations

import ast
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .track_controls import _EXT_RE, _LEADING_NUM_RE, _strip_accents

# How sure a match has to be, by tolerance. 0 takes the same version of the song only, 0.5 also takes
# remixes and other edits, and 1 takes anything that looks like it.
TOLERANCE = 0.5
_STRICT, _LOOSE = 0.90, 0.58
NO_ARTIST = 0.9  # a bare title has to be nearly the same, and the length has to agree if it's known
_REMIX = {"remix", "rmx", "vip", "rework", "bootleg", "flip", "refix", "remake", "mashup", "acapella", "instrumental"}
# Words that say nothing about which song it is. "remix" and a remixer's name do.
_NOISE = set("the a and feat ft featuring original mix extended version edit radio club clean dirty explicit "
             "remaster remastered master vinyl web www com net free download kbps wav mp3 flac aiff aif".split())


def words(text: str) -> list[str]:
    text = _strip_accents(_EXT_RE.sub("", str(text or "").strip())).lower().replace("'", "").replace("’", "")
    text = _LEADING_NUM_RE.sub("", text.replace("_", " "))
    found = "".join(ch if ch.isalnum() else " " for ch in text).split()
    return [w for w in found if w not in _NOISE] or found


_VERSION = "|".join(sorted(_REMIX | {"mix", "edit", "version", "dub"}))
_VERSION_RE = re.compile(rf"[(\[][^)\]]*\b(?:{_VERSION})\b[^)\]]*[)\]]?", re.I)
_DASHED_RE = re.compile(rf"(?<=\S)\s-\s[^-]*\b(?:{_VERSION})\b[^-]*$", re.I)
_GUEST_RE = re.compile(r"[(\[]?\b(?:feat|ft|featuring)\b\.?(?:(?!\s-\s)[^)\]])*[)\]]?", re.I)  # stops at " - "


def typed(text: str) -> list[str]:
    """Every word, lower case and without accents or apostrophes, as someone would type it."""
    text = _strip_accents(str(text or "")).lower().replace("'", "").replace("’", "")
    return "".join(ch if ch.isalnum() else " " for ch in text).split()


def plain(title: str, artist: str = "") -> str:
    """The song's name without which version it is or who guests on it."""
    title = str(title or "")
    name = _GUEST_RE.sub(" ", _VERSION_RE.sub(" ", title))
    if artist or name.count(" - ") > 1:  # else "Luke - Swim Remix" would lose its name
        name = _DASHED_RE.sub(" ", name)
    return name.strip() or title


def grams(text: str) -> set[str]:
    """Three-letter pieces of each word, with its start and end marked."""
    return {f" {w} "[i:i + 3] for w in words(text) for i in range(max(1, len(w)))}


@dataclass(frozen=True)
class SongProgram:
    title: str
    artist: str = ""
    bpm: float | None = None
    seconds: float | None = None
    path: Path | None = None
    preset: str | None = None  # a built-in program, by name

    @property
    def name(self) -> str:
        return self.preset or self.path.stem


_READ = {}  # path: (when it was written, how long it is, its song or what's wrong with it)


def read_song(path: Path) -> SongProgram | None:
    """The ``SONG`` in a program file, read without running the file. A file that hasn't changed isn't read again."""
    path = Path(path)
    stat = path.stat()
    written = stat.st_mtime_ns, stat.st_size
    known = _READ.get(path)
    if known is None or known[0] != written:
        try:
            found = _read_song(path)
        except (ValueError, SyntaxError) as exc:
            found = exc
        known = _READ[path] = written, found
    if isinstance(known[1], Exception):
        raise known[1]
    return known[1]


def _read_song(path: Path) -> SongProgram | None:
    text = path.read_text(encoding="utf-8")
    compile_all = True
    start = re.search(r"^SONG[ \t]*=", text, re.M)
    if start and start.start() == text.find("SONG"):  # not some other mention of it first
        end = start.start()
        for _ in range(40):  # up to where the statement is complete
            end = text.find("\n", end + 1)
            if end < 0:
                break
            try:
                found = ast.parse(text[start.start():end], str(path))
            except SyntaxError:
                continue
            compile_all = False
            break
    for node in (ast.parse(text, str(path)) if compile_all else found).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "SONG" for t in node.targets):
            song = ast.literal_eval(node.value)
            if not isinstance(song, dict) or not str(song.get("title") or "").strip():
                raise ValueError("SONG needs a title")
            number = lambda key: float(song[key]) if song.get(key) else None
            return SongProgram(str(song["title"]), str(song.get("artist") or ""),
                               number("bpm"), number("seconds"), Path(path))
    return None


class SongPrograms:
    """Every program with a ``SONG`` in a folder, plus the built-in ones."""

    def __init__(self, folder: str | Path | None = None, built_in: bool = True, tolerance: float = TOLERANCE):
        if not 0 <= tolerance <= 1:
            raise ValueError("Match tolerance goes from 0 (exact) to 1 (loose)")
        self.tolerance = tolerance
        self.enough = _STRICT + (_LOOSE - _STRICT) * tolerance
        self.programs: list[SongProgram] = []
        self.problems: list[str] = []
        if built_in:
            from .presets import SONG_LOOKS
            self.programs += [SongProgram(t, a, preset=p) for (t, a), p in SONG_LOOKS.items()]
        if folder is not None:
            folder = Path(folder).expanduser()
            if not folder.is_dir():
                raise ValueError(f"No song folder at {folder}")
            for path in sorted(folder.glob("*.py")):
                try:
                    song = read_song(path)
                except (ValueError, SyntaxError, OSError) as exc:
                    self.problems.append(f"{path.name}: {exc}")
                    continue
                if song:
                    self.programs.append(song)
        self._read()

    def drop(self, names) -> None:
        """Leave out the programs with these names."""
        self.programs = [s for s in self.programs if s.name not in names]
        self._read()

    def joined(self, others: "SongPrograms") -> "SongPrograms":
        """These programs and then the others', to search as one."""
        both = SongPrograms(built_in=False, tolerance=self.tolerance)
        both.programs = self.programs + others.programs
        both._read()
        return both

    def _read(self) -> None:
        self._index = [(grams(s.title), grams(s.title) | grams(s.artist)) for s in self.programs]
        self._plain = [(grams(plain(s.title, s.artist)), grams(plain(s.title, s.artist)) | grams(_GUEST_RE.sub("", s.artist)))
                       for s in self.programs]
        self._typed = [(typed(s.title), typed(s.artist)) for s in self.programs]
        self._found = {}  # the last few searches
        self._seen = Counter(g for _, both in self._index for g in both)
        self._worth = {}  # filled in as it's needed
        # Which programs have each piece in their title, to rule nearly all of them out at once
        self._where = [{}, {}]
        self._whole = [np.zeros(len(self.programs)) for _ in range(2)]
        for where, whole, index in zip(self._where, self._whole, (self._index, self._plain)):
            for i, (title, _) in enumerate(index):
                whole[i] = self._weight(title) or 1.0
                for g in title:
                    where.setdefault(g, []).append(i)
            for g, found in where.items():
                where[g] = np.array(found)

    def _weight(self, pieces) -> float:
        n, worth = len(self.programs) + 1, self._worth
        total = 0.0
        for g in pieces:
            if g not in worth:
                worth[g] = math.log(1 + n / (1 + self._seen[g]))
            total += worth[g]
        return total

    def _possible(self, title: str, artist: str) -> list[int]:
        """The programs that could score anything: most of their title has to be there."""
        asked, there = grams(title) | grams(artist), np.zeros(len(self.programs))
        for where, whole in zip(self._where, self._whole):
            found = np.zeros(len(self.programs))
            for g in asked & where.keys():
                found[where[g]] += self._weight((g,))
            np.maximum(there, found / whole, out=there)
        return np.flatnonzero(there > 0.299).tolist()

    def _alike(self, a: set, b: set) -> float:
        both = self._weight(a) + self._weight(b)
        return 2 * self._weight(a & b) / both if both else 0.0

    def score(self, i: int, title: str, artist: str = "", bpm=None, duration_s=None) -> float:
        song, (its_title, its_all) = self.programs[i], self._index[i]
        title_text = title
        title, asked = grams(title), grams(title) | grams(artist)
        if not title & its_title:
            return 0.0
        # The artist is often missing, or sitting in the title, so look at it both ways
        text = self._alike(asked, its_all)
        if not song.artist or not artist:
            text = max(text, 0.96 * self._alike(asked, its_title), 0.96 * self._alike(title, its_all))
        # Another version of it: same name and artist once the version is left out
        base, its_base = grams(plain(title_text, artist)) | grams(_GUEST_RE.sub("", artist)), self._plain[i][1]
        if self.tolerance >= 0.3:
            text = max(text, 0.88 * self._alike(base, its_base))
            if self._plain[i][0] <= asked:
                its_title = self._plain[i][0]
        # All of its title has to be there: the same artist's next song isn't this one
        there = self._weight(its_title & asked) / (self._weight(its_title) or 1.0)
        text *= min(1.0, max(0.0, there - 0.3) / 0.5)
        timed = bool(duration_s and song.seconds)
        near = timed and abs(duration_s - song.seconds) < 3
        # Is any of the artist there, wherever it was written?
        names = grams(song.artist) - self._index[i][0] if song.artist else set()
        known = bool(song.artist) and self._weight(names & asked) >= 0.3 * self._weight(names)
        dashed = not song.artist and len(words(song.title)) > 3  # "Artist - Title" in one
        bare = not (known or dashed) and self.tolerance < 0.9
        if bare and not (near if timed else text >= NO_ARTIST) or artist and song.artist and not known:
            return 0.0
        # A remix gets the original's show, unless we're being strict. Its own show scores higher.
        if self.tolerance < 0.3 and (_REMIX & set(words(title_text))) != (_REMIX & set(words(song.title))) and not (near and text > 0.88):
            return 0.0
        # Two versions of a song read much the same. Length and speed say which.
        if duration_s and song.seconds:
            text += 0.04 * max(0.0, 1 - abs(duration_s - song.seconds) / 8)
        if bpm and song.bpm:
            text += 0.02 * max(0.0, 1 - abs(bpm / song.bpm - 1) / 0.03)
        return text

    def search(self, text: str, limit: int = 8) -> list[SongProgram]:
        """The songs whose title or artist has every piece of ``text``, best first.

        Letters found anywhere will do ("sand", "dar sto"). If nothing has them, the nearest
        spellings come up instead.
        """
        if (text, limit) in self._found:
            return list(self._found[text, limit])
        asked = typed(text)
        ranked = []
        for i, (title, artist) in enumerate(self._typed):
            both = title + artist
            if all(any(piece in word for word in both) for piece in asked):
                starts = sum(any(word.startswith(piece) for word in both) for piece in asked)
                ranked.append((not " ".join(title).startswith(" ".join(asked)), -starts,
                               not all(any(p in w for w in title) for p in asked), title, i))
        if not ranked and asked:
            wanted = grams(" ".join(asked))
            near = [(len(wanted & both) / len(wanted), i) for i, (_, both) in enumerate(self._index)]
            ranked = [(-score, i) for score, i in near if score >= 0.4]
        if len(self._found) > 50:
            self._found = {}
        self._found[text, limit] = [self.programs[found[-1]] for found in sorted(ranked)[:limit]]
        return list(self._found[text, limit])

    def best(self, title: str = "", artist: str = "", bpm=None, duration_s=None, **_):
        """``(program, score)`` for the closest song, or ``None`` if none is close."""
        if not title or not self.programs:
            return None
        scores = {i: self.score(i, title, artist, bpm, duration_s) for i in self._possible(title, artist)}
        # The same song can be in a library twice under two names: on a tie, the exact name wins
        named = lambda i: (self.programs[i].title == title, self.programs[i].artist == artist)
        top = max(scores, key=lambda i: (round(scores[i], 6), *named(i)), default=None)
        return (self.programs[top], scores[top]) if top is not None and scores[top] >= self.enough else None
