"""Reads the rekordbox library on this computer: songs, beat grids, waveforms, phrases and cues.

Nothing here writes. The library is read once at the start and closed again, and a song's
analysis comes from the files rekordbox keeps beside it. Both hold what a CDJ would send, so
they go through the same parsers.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio.file import AudioFile
from .dj_link_db import TrackBundle, TrackMeta, WaveformData
from .song import BeatGrid, Cue, parse_structure
from .songmatch import typed

_SONGS = """
SELECT c.ID, c.Title, a.Name, al.Name, g.Name, k.ScaleName, l.Name, c.Commnt, c.ReleaseYear,
       c.BPM, c.Length, c.FolderPath, c.AnalysisDataPath, c.FileNameL
FROM djmdContent c
LEFT JOIN djmdArtist a ON a.ID = c.ArtistID
LEFT JOIN djmdAlbum al ON al.ID = c.AlbumID
LEFT JOIN djmdGenre g ON g.ID = c.GenreID
LEFT JOIN djmdKey k ON k.ID = c.KeyID
LEFT JOIN djmdLabel l ON l.ID = c.LabelID
WHERE c.rb_local_deleted = 0"""
_CUES = "SELECT ContentID, InMsec, OutMsec, Kind, Comment FROM djmdCue WHERE rb_local_deleted = 0"
# Attribute: 0 a playlist, 1 a folder. Smart ones (4) are a search with no songs of their own, so they're left out.
_PLAYLISTS = "SELECT ID, Name, ParentID, Attribute FROM djmdPlaylist WHERE rb_local_deleted = 0 AND Attribute IN (0, 1) ORDER BY Seq"
_ENTRIES = "SELECT PlaylistID, ContentID FROM djmdSongPlaylist WHERE rb_local_deleted = 0 ORDER BY TrackNo"
# Hot cues are numbered 1 to 3, then on from 5: rekordbox once used 4 for loops.
_HOT = {1: "A", 2: "B", 3: "C", **{5 + i: "DEFGH"[i] for i in range(5)}}
_LOSSLESS = {".wav", ".aiff", ".aif", ".flac"}


@dataclass(frozen=True)
class LibrarySong:
    id: str
    title: str
    path: Path
    artist: str = ""
    album: str = ""
    genre: str = ""
    key: str = ""
    label: str = ""
    comment: str = ""
    year: int | None = None
    bpm: float | None = None
    seconds: float | None = None
    analysis: Path | None = None
    cues: tuple[Cue, ...] = ()
    words: str = field(default="", repr=False, compare=False)

    def tags(self) -> dict[str, bytes]:
        """The parts of its analysis files by name."""
        tags = {}
        if self.analysis is not None:
            for path in (self.analysis, self.analysis.with_suffix(".EXT")):
                try:
                    tags |= read_tags(path.read_bytes())
                except (OSError, ValueError):
                    continue
        return tags

    def bundle(self) -> TrackBundle:
        """What a CDJ would send about this song. Missing or damaged analysis is left out."""
        meta = TrackMeta(title=self.title, artist=self.artist, album=self.album, genre=self.genre, key=self.key,
                         label=self.label, comment=self.comment, year=self.year,
                         duration=round(self.seconds) if self.seconds else None, tempo=self.bpm)
        tags = self.tags()
        wave = lambda tag, detail: WaveformData(tags[tag][24:], True, detail) if len(tags.get(tag, b"")) > 24 else None
        return TrackBundle(meta, wave("PWV4", False), wave("PWV5", True), _try(_grid, tags.get("PQTZ")), self.cues,
                           _try(lambda tag: parse_structure(bytes(4) + tag), tags.get("PSSI")))


@dataclass(frozen=True)
class Playlist:
    id: str
    name: str
    folders: tuple[str, ...] = ()  # the ids of the folders it's in, outermost first
    is_folder: bool = False
    songs: tuple[LibrarySong, ...] = ()


def _try(parse, tag):
    try:
        return parse(tag) if tag else None
    except Exception:  # one damaged part mustn't lose the rest of the song
        return None


def read_tags(data: bytes) -> dict[str, bytes]:
    """The parts of an ANLZ file by name, each with its own header."""
    if data[:4] != b"PMAI":
        raise ValueError("Not a rekordbox analysis file")
    tags, at = {}, int.from_bytes(data[4:8], "big")
    while at + 12 <= len(data):
        size = int.from_bytes(data[at + 8:at + 12], "big")
        if size < 12:
            raise ValueError("Damaged analysis file")
        tags.setdefault(data[at:at + 4].decode("latin-1"), data[at:at + size])
        at += size
    return tags


def _grid(tag: bytes) -> BeatGrid | None:
    """A PQTZ part: 24 header bytes, then beat in the bar, BPM x 100 and ms for each beat."""
    n = (len(tag) - 24) // 8
    if n < 2:
        return None
    rows = np.frombuffer(tag, np.dtype([("beat", ">u2"), ("bpm", ">u2"), ("ms", ">u4")]), n, 24)
    times, beats = rows["ms"].astype(np.float64) / 1000, rows["beat"].astype(np.int64)
    if (np.diff(times) < 0).any() or not ((beats >= 1) & (beats <= 4)).all():
        raise ValueError("Implausible beat grid")
    return BeatGrid(times, beats)


def load_audio(path: Path) -> AudioFile:
    """Any file rekordbox plays. ffmpeg handles the ones soundfile can't, such as M4A."""
    try:
        return AudioFile.load(str(path))
    except ValueError:
        import imageio_ffmpeg

        run = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-nostdin", "-i", str(path), "-vn", "-f", "f32le",
                              "-ac", "2", "-ar", "44100", "-"], capture_output=True)
        if run.returncode or not run.stdout:
            raise ValueError(f"Could not decode {path.name}") from None
        return AudioFile(np.frombuffer(run.stdout, "<f4").reshape(-1, 2), 44100)


class Library:
    def __init__(self, songs, playlists=()):
        self.songs = list(songs)
        self.playlists = list(playlists)  # as rekordbox shows them, each folder followed by what's in it
        self._ordered = sorted(self.songs, key=lambda s: (s.words, s.path.suffix.lower() not in _LOSSLESS))
        self._last = None

    @classmethod
    def open(cls) -> "Library":
        """Read the whole library. Raises ``RuntimeError`` with what to do if it can't."""
        try:
            from pyrekordbox import Rekordbox6Database
        except ImportError:
            raise RuntimeError("Reading rekordbox needs one more package: uv sync --extra rekordbox") from None
        from sqlalchemy import text

        try:
            db = Rekordbox6Database()
        except Exception as exc:
            raise RuntimeError(f"Couldn't open the rekordbox library: {exc}") from exc
        try:
            db.session.execute(text("PRAGMA query_only = 1"))
            return cls.from_rows(Path(db.db_directory) / "share", db.session.execute(text(_SONGS)).all(),
                                 *(db.session.execute(text(q)).all() for q in (_CUES, _PLAYLISTS, _ENTRIES)))
        finally:
            db.close()

    @classmethod
    def from_rows(cls, share: Path, songs, cues, playlists=(), entries=()) -> "Library":
        found = {}
        for song, start, end, kind, name in cues:
            if start is not None and (not kind or kind in _HOT):
                found.setdefault(str(song), []).append(
                    Cue(start / 1000, name or "", _HOT.get(kind, ""), None, end / 1000 if end and end > start else None))
        songs = [cls._song(row, share, found) for row in songs if row[11]]
        by_id, held, inside = {s.id: s for s in songs}, {}, {}
        for playlist, song in entries:
            if str(song) in by_id:
                held.setdefault(str(playlist), []).append(by_id[str(song)])
        for id, name, parent, kind in playlists:
            inside.setdefault(str(parent), []).append((str(id), (name or "").strip() or "Untitled", kind == 1))

        def walk(parent, folders):
            for id, name, is_folder in inside.pop(parent, ()):  # pop, so a damaged tree can't go round for ever
                yield Playlist(id, name, folders, is_folder, tuple(held.get(id, ())))
                yield from walk(id, folders + (id,))

        return cls(songs, walk("root", ()))

    @staticmethod
    def _song(row, share, cues) -> LibrarySong:
        id, title, artist, album, genre, key, label, comment, year, bpm, length, path, analysis, file = row
        title = title or Path(file or path).stem
        return LibrarySong(
            str(id), title, Path(path), artist or "", album or "", genre or "", key or "", label or "", comment or "",
            year or None, bpm / 100 if bpm else None, float(length) if length else None,
            share / analysis.lstrip("/\\") if analysis else None,
            tuple(sorted(cues.get(str(id), ()), key=lambda c: (c.time, c.hot))), " ".join(typed(f"{title} {artist or ''}")))

    def search(self, text: str, limit: int = 8) -> list[LibrarySong]:
        """Songs with every typed piece in their title or artist, whole analysed songs first."""
        if self._last and self._last[0] == (text, limit):
            return self._last[1]
        asked = typed(text)
        # Sorting thousands of songs on each key press would make the music skip, so they're kept in order
        start, ranks = " ".join(asked), {}
        for s in self._ordered if asked else ():
            words = s.words
            if all([piece in words for piece in asked]):
                rank = (not s.bpm or (s.seconds or 0) < 60,  # samples and loops are in the library too
                        not words.startswith(start), sum([f" {piece}" not in f" {words}" for piece in asked]))
                ranks.setdefault(rank, []).append(s)
        found = (s for rank in sorted(ranks) for s in ranks[rank])
        same, shown = set(), []
        for s in found:  # the same song from two folders takes one line
            if (s.words, round((s.seconds or 0) / 3)) not in same:
                same.add((s.words, round((s.seconds or 0) / 3)))
                shown.append(s)
            if len(shown) == limit:
                break
        self._last = ((text, limit), shown)
        return shown
