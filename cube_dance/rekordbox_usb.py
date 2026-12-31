"""Reads the library rekordbox exports to a USB stick or SD card, the one a CDJ plays from.

It's ``PIONEER/rekordbox/export.pdb``: numbered pages, each holding rows of one table. The layout is the one
worked out at https://djl-analysis.deepsymmetry.org. Nothing here writes.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from .rekordbox import Library, LibrarySong
from .song import Cue

FILE = Path("PIONEER/rekordbox/export.pdb")
_TRACKS, _GENRES, _ARTISTS, _ALBUMS, _LABELS, _KEYS, _TREE, _ENTRIES = 0, 1, 2, 3, 4, 5, 7, 8


@dataclass(frozen=True)
class UsbSong(LibrarySong):
    """Its cues are in its analysis files, so they're read when it's loaded, not for the whole stick at the start."""

    def bundle(self):
        return replace(super().bundle(), cues=read_cues(self.analysis) if self.analysis else ())


def find() -> Path | None:
    """The first drive with a rekordbox export on it."""
    import sys

    roots = [Path(f"{c}:/") for c in "DEFGHIJKLMNOPQRSTUVWXYZ"] if sys.platform == "win32" else sorted(Path("/Volumes").glob("*"))
    for root in roots:
        try:
            if (root / FILE).is_file():
                return root
        except OSError:  # an empty card reader
            continue
    return None


def _u(data: bytes, at: int, size: int = 4) -> int:
    return int.from_bytes(data[at:at + size], "little")


def _text(row: bytes, at: int) -> str:
    kind = row[at]
    if kind & 1:
        return row[at + 1:at + (kind >> 1)].decode("latin-1")
    end = at + _u(row, at + 1, 2)
    return row[at + 4:end].decode("utf-16-le" if kind & 0x10 else "latin-1", "replace").rstrip("\0")


def rows(data: bytes, table: int):
    """Each live row of a table, as the bytes from its start to the end of its page."""
    size = _u(data, 4)
    if not 512 <= size <= 1 << 16:
        raise ValueError("Not a rekordbox export")
    for i in range(_u(data, 8)):
        kind, _, page, last = (_u(data, 28 + 16 * i + 4 * j) for j in range(4))
        if kind != table:
            continue
        seen = set()
        while page not in seen and (page + 1) * size <= len(data):  # a damaged file can't go round for ever
            seen.add(page)
            block = data[page * size:(page + 1) * size]
            if _u(block, 8) == table and not block[27] & 0x40:
                for n in range(_u(block, 24, 3) & 0x1FFF):
                    base = size - (n // 16) * 0x24
                    if _u(block, base - 4, 2) >> (n % 16) & 1:
                        yield block[40 + _u(block, base - 6 - 2 * (n % 16), 2):]
            if page == last:
                break
            page = _u(block, 12)


def read_cues(analysis: Path) -> tuple[Cue, ...]:
    """Hot and memory cues from the PCOB parts of an analysis file."""
    try:
        data = analysis.read_bytes()
    except OSError:
        return ()
    found, at = [], _u(data[4:8][::-1], 0)
    big = lambda at, size=4: int.from_bytes(data[at:at + size], "big")
    while at + 12 <= len(data) and (size := big(at + 8)) >= 12:
        if data[at:at + 4] == b"PCOB":
            c, end = at + big(at + 4), min(at + size, len(data))
            while c + 40 <= end and data[c:c + 4] == b"PCPT" and big(c + 8) >= 40:
                hot, start, stop = big(c + 12), big(c + 32), big(c + 36)
                loop = data[c + 28] == 2 and start < stop < 0xFFFFFFFF
                if hot <= 8:
                    found.append(Cue(start / 1000, "", " ABCDEFGH"[hot].strip(), None, stop / 1000 if loop else None))
                c += big(c + 8)
        at += size
    return tuple(sorted(found, key=lambda c: (c.time, c.hot)))


def open_usb(root: Path) -> Library:
    """The library on the stick. Raises ``RuntimeError`` with what's wrong if it can't."""
    try:
        data = (root / FILE).read_bytes()
        names = {t: {_u(r, 0): _text(r, at) for r in rows(data, t)} for t, at in ((_GENRES, 4), (_LABELS, 4), (_KEYS, 8))}
        artists = {_u(r, 4): _text(r, _u(r, 10, 2) if _u(r, 0, 2) & 4 else r[9]) for r in rows(data, _ARTISTS)}
        albums = {_u(r, 12): _text(r, _u(r, 22, 2) if _u(r, 0, 2) & 4 else r[21]) for r in rows(data, _ALBUMS)}
        songs = []
        for r in rows(data, _TRACKS):
            word = lambda i: _text(r, _u(r, 94 + 2 * i, 2))
            path, analysis = word(20), word(14)
            songs.append((_u(r, 72), word(17), artists.get(_u(r, 68)), albums.get(_u(r, 64)), names[_GENRES].get(_u(r, 60)),
                          names[_KEYS].get(_u(r, 32)), names[_LABELS].get(_u(r, 40)), word(16), _u(r, 80, 2), _u(r, 56),
                          _u(r, 84, 2), str(root / path.lstrip("/")) if path else "", analysis, word(19)))
        tree = sorted((_u(r, 0), _u(r, 8), _u(r, 12), _text(r, 20), int(_u(r, 16) != 0)) for r in rows(data, _TREE))
        entries = sorted((_u(r, 8), _u(r, 0), _u(r, 4)) for r in rows(data, _ENTRIES))
    except (OSError, ValueError, IndexError) as exc:
        raise RuntimeError(f"Couldn't read the rekordbox export on {root}: {exc}") from exc
    library = Library.from_rows(root, songs, (), [(i, name, parent or "root", folder) for parent, _, i, name, folder in tree],
                                [(playlist, song) for playlist, _, song in entries])
    usb = {s.id: UsbSong(**{k: getattr(s, k) for k in LibrarySong.__dataclass_fields__}) for s in library.songs}
    return Library(usb.values(), [replace(p, songs=tuple(usb[s.id] for s in p.songs)) for p in library.playlists])
