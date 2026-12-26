"""Whose looks the cube plays, and in what order.

A profile is a folder, ``profiles/<name>``, that can be copied to any computer:

    profile.json   the looks chosen for each genre and song, in order
    saved.json     looks saved with B
    programs/      this person's own programs. One with a SONG also loads for its song.

"default" has no folder: it's what everyone gets, and what fills in whatever a profile leaves out.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .presets import ELSE, GENRE_LOOKS, LOOK_ORDERS, PRESET_ORDER, SPEEDS, VAGUE
from .songmatch import SongPrograms
from .track_controls import TrackSignature, score_genre_match, score_track_match

DEFAULT = "default"
ROOT = Path(__file__).resolve().parents[1] / "profiles"
GENRES = ("Drum & Bass", "Jungle", "Breakbeat", "House", "Tech House", "Disco", "UK Garage", "Techno", "Minimal", "Trance",
          "Psy Trance", "Dubstep", "Trap", "Electro House", "Hip-Hop", "R&B", "Pop", "Dance", "Rock", "Indie",
          "A Cappella", "Soundtrack", ELSE)


def closest_genre(genre: str, among) -> str | None:
    best = max(among, key=lambda g: score_genre_match(genre, g), default=None)
    return best if best is not None and score_genre_match(genre, best) >= 0.78 else None


def genre_by_speed(genre: str, bpm: float | None) -> str:
    """The genre a song most likely is if its own tag says nothing, or else the tag as it was."""
    if genre.strip().lower() in map(str.lower, VAGUE) and bpm:
        electronic = genre.strip().lower().startswith("electronic")  # that's only surely wrong for drum & bass
        for low, high, likely in SPEEDS:
            if low <= bpm < high and (not electronic or likely == "Drum & Bass"):
                return likely
    return genre


def usual_order(genre: str) -> tuple[str, ...]:
    """The built-in looks for a genre, best first."""
    match = closest_genre(genre, GENRE_LOOKS)
    return LOOK_ORDERS[GENRE_LOOKS[match]] if match else LOOK_ORDERS[ELSE]


class Profile:
    def __init__(self, name: str = DEFAULT, folder: Path | None = None):
        self.name, self.folder = name, folder
        self.looks: dict[str, list[str]] = {}  # by genre
        self.songs: list[dict] = []  # {"title", "artist", "looks"}
        self.problems: list[str] = []
        self.files: dict[str, Path] = {}  # its own programs by name
        self.programs = SongPrograms(built_in=False)
        self._turns: dict[tuple, int] = {}  # how far through each order we are
        if folder is None:
            return
        own = folder / "programs"
        own.mkdir(parents=True, exist_ok=True)
        for path in sorted(own.glob("*.py")):
            if path.stem in PRESET_ORDER:
                self.problems.append(f"{path.name} has the name of a built-in look: rename it")
            else:
                self.files[path.stem] = path
        self.programs = SongPrograms(own, built_in=False)
        self.programs.drop(set(PRESET_ORDER))
        self.problems += self.programs.problems
        self._load()

    @property
    def editable(self) -> bool:
        return self.folder is not None

    def _load(self) -> None:
        path = self.folder / "profile.json"
        if not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            names = lambda looks: list(dict.fromkeys(str(n) for n in looks))
            self.looks = {str(g): names(looks) for g, looks in data.get("looks", {}).items() if looks}
            self.songs = [{"title": str(s["title"]), "artist": str(s.get("artist", "")), "looks": names(s["looks"])}
                          for s in data.get("songs", []) if s["looks"]]
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            self.looks, self.songs = {}, []
            path.replace(path.with_name("profile.broken.json"))  # keep it, as the next change writes a new one
            self.problems.append(f"profile.json couldn't be read ({exc}), so it's now profile.broken.json")

    def save(self) -> None:
        path = self.folder / "profile.json"
        text = json.dumps({"looks": self.looks, "songs": self.songs}, indent=2, ensure_ascii=False)
        part = path.with_suffix(".tmp")
        part.write_text(text, encoding="utf-8")
        part.replace(path)

    # --- What it says ---
    def _song(self, title: str, artist: str = "") -> dict | None:
        asked = TrackSignature(title=title, artist=artist)
        score = lambda s: score_track_match(asked, TrackSignature(title=s["title"], artist=s["artist"]))
        best = max(self.songs, key=score, default=None) if title else None
        return best if best is not None and score(best) >= 0.72 else None

    def song_looks(self, title: str, artist: str = "") -> list[str]:
        song = self._song(title, artist)
        return song["looks"] if song else []

    def genre_looks(self, genre: str) -> list[str]:
        """This profile's own order for a genre. Empty if it leaves that to the usual one."""
        own = closest_genre(genre, [g for g in self.looks if g != ELSE])
        if own is None and (genre == ELSE or closest_genre(genre, GENRE_LOOKS) is None):
            own = ELSE
        return self.looks.get(own, [])

    # --- Changing it ---
    def set_genre(self, genre: str, looks: list[str]) -> None:
        self.looks[genre] = list(looks)
        if not looks:
            del self.looks[genre]
        self._turns.clear()
        self.save()

    def set_song(self, title: str, artist: str, looks: list[str]) -> None:
        song = self._song(title, artist)
        if song is not None:
            self.songs.remove(song)
        if looks:
            self.songs.append({"title": title, "artist": artist, "looks": list(looks)})
        self._turns.clear()
        self.save()

    # --- Picking ---
    def _next(self, key, looks, showing, known) -> str | None:
        at = self._turns.get(key, 0)
        for i in range(at, at + len(looks)):
            name = looks[i % len(looks)]
            if name != showing and known(name):
                self._turns[key] = i + 1
                return name
        return None

    def for_song(self, title: str, artist: str, known, showing=None) -> str | None:
        """The next look chosen for this very song. With only one, it's that one even if it's showing."""
        looks = self.song_looks(title, artist)
        key = ("song", title, artist)
        return self._next(key, looks, showing, known) or self._next(key, looks, None, known)

    def for_genre(self, genre: str, showing: str, known, bpm: float | None = None) -> str | None:
        """The next look in this genre's order, and never the one that's showing."""
        likely = genre_by_speed(genre, bpm)
        for own in dict.fromkeys((likely, genre)):  # what this profile chose comes before a guess's usual looks
            look = self._next(("own", own), self.genre_looks(own), showing, known)
            if look:
                return look
        usual = usual_order(likely)
        return self._next(("usual", usual), usual, showing, known)


class Profiles:
    """Every profile on this computer, and the one in use, which is remembered."""

    def __init__(self, root: Path | None = None, name: str | None = None):
        self.root = Path(root) if root is not None else ROOT
        self.problem = ""
        if name:
            self.current = self.create(name) if name.lower() not in map(str.lower, self.names()) else self.use(name)
            return
        try:
            last = (self.root / ".current").read_text(encoding="utf-8").strip()
        except (OSError, ValueError):
            last = DEFAULT
        try:
            self.current = self._open(last)
        except (OSError, ValueError) as exc:  # never stop the show over a profile
            self.current, self.problem = Profile(), f"Couldn't open {last}: {exc}"

    def names(self) -> list[str]:
        try:
            found = sorted((p.name for p in self.root.iterdir() if p.is_dir() and not p.name.startswith(".")), key=str.lower)
        except OSError:
            found = []
        return [DEFAULT, *(n for n in found if n.lower() != DEFAULT)]

    def _open(self, name: str) -> Profile:
        name = next((n for n in self.names() if n.lower() == name.lower()), DEFAULT)
        return Profile() if name == DEFAULT else Profile(name, self.root / name)

    def use(self, name: str) -> Profile:
        self.current = self._open(name)
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            (self.root / ".current").write_text(self.current.name, encoding="utf-8")
        except OSError:
            pass  # it just won't be remembered
        return self.current

    def create(self, name: str) -> Profile:
        name = re.sub(r"\s+", " ", name).strip()
        if not name or len(name) > 24 or not all(ch.isalnum() or ch in " -_" for ch in name):
            raise ValueError("Use letters and numbers, up to 24")
        if name.lower() in map(str.lower, self.names()):
            raise ValueError(f"There's already a profile called {name}")
        (self.root / name / "programs").mkdir(parents=True)
        return self.use(name)
