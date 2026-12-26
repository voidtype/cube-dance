"""Two simple CDJs that play from the rekordbox library, to practise with no players around.

They tell Cube Dance what real ones do: the song, where it's up to, its beat grid, phrases, cues
and waveform, and which deck can be heard. The lights then follow the same path as on the night.
Nothing goes out on the network.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from .audio.file import AudioFile
from .audio.mix import DeckMix, Player
from .dj_link import Deck, Snapshot, TrackInfo
from .dj_link_db import TrackBundle
from .lookahead import TrackLookahead, WaveformEnvelope
from .rekordbox import Library, load_audio
from .song import Track

HEARD = 0.02  # a channel this far up counts as on air


class CdjPlayer(Player):
    """One deck. Unlike the demo mixer's players it stops at the end and has a cue point."""

    def __init__(self, song=None, audio=None, bundle=None):
        self.song = song
        self.bundle = bundle or TrackBundle()
        super().__init__(audio or AudioFile(np.zeros((44100, 2), "f4"), 44100), song.title if song else "Press L to load a song")
        self.cue_at = 0.
        structure, grid = self.bundle.structure, self.bundle.grid
        self.phrases = structure.phrases(grid) if structure else ()
        self.envelope = None
        for cue in self.bundle.cues:
            frame = min(cue.time * self.track.sr, len(self.track.samples) - 1)
            if cue.hot:
                self.cues["ABCDEFGH".index(cue.hot)] = frame
            elif not self.cue_at:
                self.cue_at = frame
        self.frame = self.cue_at

    @property
    def seconds(self) -> float:
        return self.frame / self.track.sr

    @property
    def track_bpm(self) -> float | None:
        """The song's own BPM here, from its grid, as some songs change speed."""
        grid = self.bundle.grid
        if grid is not None:
            i = int(np.clip(np.searchsorted(grid.times, self.seconds) - 1, 0, len(grid.times) - 2))
            near = grid.times[max(0, i - 2):i + 4]
            if near[-1] > near[0]:
                return 60 * (len(near) - 1) / float(near[-1] - near[0])
        return self.song.bpm if self.song else None

    @property
    def bpm(self) -> float | None:
        own = self.track_bpm
        return own * self.rate if own else None

    def beat(self) -> tuple[int, float] | None:
        """``(beat of the bar 1-4, place in the beat 0-1)``, or ``None`` outside the grid."""
        grid = self.bundle.grid
        if grid is None:
            return None
        i = int(np.searchsorted(grid.times, self.seconds, "right")) - 1
        if not 0 <= i < len(grid.times) - 1:
            return None
        length = float(grid.times[i + 1] - grid.times[i])
        return int(grid.beats[i]), min(1., (self.seconds - float(grid.times[i])) / length) if length > 0 else 0.

    def move(self, seconds: float) -> None:
        self.frame = float(np.clip(seconds * self.track.sr, 0, len(self.track.samples) - 1))
        self.gain = 0.
        self.filter_state.fill(0.)

    def read(self, frames, sr, weight):
        before, scratching = self.frame, self.scratch_target is not None
        block = super().read(frames, sr, weight)
        if not scratching and self.frame < before:  # past the end: a CDJ stops there
            left = int(np.ceil((len(self.track.samples) - before) / (self.rate * self.track.sr / sr)))
            block[max(0, left):] = 0
            self.playing, self.frame, self.gain = False, float(len(self.track.samples) - 1), 0.
        return block


class CdjMix(DeckMix):
    def __init__(self, library: Library, load=load_audio):
        super().__init__(CdjPlayer(), CdjPlayer())
        self.library = library
        self.link = CdjLink(self)
        self.loading = [None, None]  # the song on its way to each deck
        self.problem = ""
        self.version = 0  # goes up when a deck gets a new song
        self.selected = 0
        self._load_audio = load

    def spare_deck(self) -> int:
        """The deck to load next: an empty one, or the one nobody can hear."""
        empty = [i for i, d in enumerate(self.decks) if d.song is None]
        return empty[0] if empty else min((0, 1), key=lambda i: (self.on_air(i), self.decks[i].playing, self.volume(i)))

    def volume(self, i: int) -> float:
        return self.decks[i].level * (self.crossfade if i else 1 - self.crossfade)

    def on_air(self, i: int) -> bool:
        return self.volume(i) > HEARD

    def load(self, i: int, song) -> threading.Thread:
        """Fetch a song in the background, as a slow disk must not stop the lights."""
        self.loading[i], self.problem, self.selected = song, "", i

        def work():
            try:
                deck = CdjPlayer(song, self._load_audio(song.path), song.bundle())
                wave = deck.bundle.detail or deck.bundle.preview
                if wave:  # worked out here, as it would hold up the lights later
                    deck.envelope = WaveformEnvelope.from_waveform(wave, duration_s=deck.track.duration)
            except Exception as exc:  # a missing drive or a broken file
                if self.loading[i] is song:
                    self.loading[i], self.problem = None, f"Couldn't load {song.title}: {exc}"
                return
            with self._lock:
                if self.loading[i] is not song:
                    return  # another one was picked meanwhile
                old, self.decks[i], self.loading[i] = self.decks[i], deck, None
                deck.level, deck.rate, deck.low_cut = old.level, old.rate, old.low_cut  # the knobs stay put
                self.version += 1

        thread = threading.Thread(target=work, name="cdj-load", daemon=True)
        thread.start()
        return thread

    def control(self, index, action, value=0.):
        d = self.decks[index]
        if action != "crossfade":
            self.selected, self.problem = index, ""
        if d.song is None and action not in ("level", "tempo", "cut", "crossfade"):
            return
        if action == "cue":
            with self._lock:
                if d.playing:  # back to the cue point and wait there
                    d.playing = False
                    d.move(d.cue_at / d.track.sr)
                else:
                    d.cue_at = d.frame
        elif action == "play" and not d.playing and d.frame >= len(d.track.samples) - 1:
            return
        elif action == "jump":
            self._jump(d, int(value))
        elif action == "sync":
            self._sync(d, self.decks[1 - index])
        else:
            super().control(index, action, value)

    def _jump(self, d, beats: int) -> None:
        with self._lock:
            grid, now = d.bundle.grid, d.seconds
            if grid is None:
                return d.move(now + beats * .5)
            # Keep the place in the beat, so a jump while playing stays in time
            i = int(np.clip(np.searchsorted(grid.times, now, "right") - 1, 0, len(grid.times) - 1))
            d.move(float(grid.times[int(np.clip(i + beats, 0, len(grid.times) - 1))]) + now - float(grid.times[i]))

    def _sync(self, d, other) -> None:
        """Match the other deck's tempo, then line up the beats and the bar."""
        with self._lock:
            own, theirs = d.track_bpm, other.bpm
            if not own or not theirs or other.song is None:
                return
            rate = min((theirs / own * k for k in (1, 2, .5)), key=lambda r: abs(r - 1))
            if not .88 <= rate <= 1.12:
                self.problem = f"Too far apart to sync: {own:.0f} and {theirs:.0f} BPM"
                return
            d.rate, self.problem = rate, ""
            mine, heard = d.beat(), other.beat()
            if d.playing and other.playing and mine and heard:
                shift = (sum(heard) - sum(mine) + 2) % 4 - 2  # the short way round the bar
                d.move(d.seconds + shift * 60 / own)


class CdjLink:
    """What Cube Dance asks a CDJ network for, answered by the two decks."""

    def __init__(self, mix):
        self.mix = mix
        self._following = None
        self._seen = Snapshot()
        self._until = 0.

    def current(self, zoomed=frozenset()) -> Snapshot:
        now = time.monotonic()
        if now >= self._until:
            self._until = now + 1 / 30
            self._seen = Snapshot(tuple(self._deck(i) for i, d in enumerate(self.mix.decks) if d.song))
        return self._seen

    def _deck(self, i) -> Deck:
        d, song = self.mix.decks[i], self.mix.decks[i].song
        at = d.seconds
        here = next((p for p in reversed(d.phrases) if p.time <= at), None)
        after = next((p for p in d.phrases if p.time > at), None)
        info = TrackInfo(song.genre, song.key, song.album, song.label, str(song.year or ""),
                         d.bundle.structure.mood if d.bundle.structure else "", here.name if here else "",
                         after.name if after else "", round(after.time * 1000) if after else None,
                         round(here.time * 1000) if here else None)
        beat = d.beat()
        return Deck(i + 1, song.title, song.artist, "PLAYING" if d.playing else "CUED", self.mix.on_air(i), d.bpm, at,
                    max(0., d.track.duration - at), beat=beat[0] if beat else None, source=("rekordbox", song.id), info=info)

    def on_air_deck(self, prefer=None):
        live = [i + 1 for i, d in enumerate(self.mix.decks) if d.song and d.playing and self.mix.on_air(i)]
        if not live:
            return None
        n = prefer if prefer in live else live[0]
        return self._deck(n - 1), self.mix.decks[n - 1].bundle

    def _heard(self):
        found = self.on_air_deck(self._following)
        self._following = found[0].number if found else None
        return self.mix.decks[self._following - 1] if found else None

    def active_tempo(self):
        d = self._heard()
        if d is None or not d.bpm:
            return None
        beat = d.beat()
        return d.bpm, beat[1] if beat else None, d.track_bpm

    def active_track(self) -> Track | None:
        d = self._heard()
        if d is None:
            return None
        s, b = d.song, d.bundle
        return Track(id=s.id, title=s.title, artist=s.artist, album=s.album, genre=s.genre, key=s.key, label=s.label,
                     comment=s.comment, year=s.year, bpm=d.bpm, duration=d.track.duration, elapsed=d.seconds, rate=d.rate,
                     grid=b.grid, cues=b.cues, phrases=d.phrases, mood=b.structure.mood if b.structure else "")

    def active_lookahead(self):
        d = self._heard()
        if d is None or d.envelope is None:
            return None
        return TrackLookahead(lambda: d.envelope, playhead_s=d.seconds, bpm=d.bpm or 0., rate=d.rate)

    def close(self) -> None:
        pass
