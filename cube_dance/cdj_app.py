"""Simple CDJ: two decks that play from the rekordbox library, in a window of their own.

Run it beside ``cube-dance --cdj``, which follows it as it would real players.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import monotonic, sleep

import moderngl_window as mglw
import numpy as np

from .automix import AutoMix
from .awake import screen_on
from .cdj import CdjMix
from .cdj_link import CdjSender, way_to
from .render.browser import SongBrowser
from .render.hud import HudOverlay
from .render.mixer import CdjPanel
from .window import true_size

HINT = "Drag a song to a deck, or double-click it.   * has its own look"
KEYS = "1 / 2 play    Space play or pause    Left/Right 4 beats (Shift 16)    Y sync    K key lock    A automix    L search    Enter load"
MARGIN = 12


class CdjWindow(mglw.WindowConfig):
    gl_version = (3, 3)
    title = "Simple CDJ"
    window_size = (1280, 800)
    aspect_ratio = None
    resizable = True
    vsync = True
    mix: CdjMix
    sender: CdjSender | None = None
    mute = False
    looks = ()  # songs that have a look of their own, shown until something is typed
    stars = frozenset()  # the ids of those songs, every copy
    automix = None  # a playlist to start mixing, or False for the songs with a look
    have = {}  # how many of those each playlist has

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        true_size(self.wnd)
        self.wnd.exit_key = None  # Esc leaves the search box
        self.panel = CdjPanel(self.ctx, self.mix)
        self.panel.hud.grow = True
        self.list_hud = HudOverlay(self.ctx)
        self.held_hud = HudOverlay(self.ctx, font_size=round(16 * self.wnd.buffer_size[0] / max(1, self.wnd.size[0])))
        self.left = getattr(getattr(self.wnd, "mouse", None), "left", 1)
        self.next_frame = 0.
        self.owed = 0.  # blocks of sound still to make when there's no sound card
        self.shown = None
        self.begin()
        self.mix.auto = AutoMix(self.mix, self.pool, self.stars)
        if self.automix is not None:
            self.playlist = self.automix or None
            self.mix.auto.toggle()
        if not self.mute:
            self.mix.start()

    def begin(self) -> None:
        self.browser = SongBrowser()
        self.search = ""
        self.typing = False
        self.skip = False  # the key that opened the search arrives as text too
        self.pick = None  # the selected song's place in the list
        self.hover = None
        self.load_to = None  # the deck asked for, or None for the free one
        self.shift = False
        self.pressed = None  # (song, x, y) while the button is down on one
        self.held = None  # the song being dragged
        self.mouse = (0, 0)
        self.clicked = (None, 0.)  # for double-clicks
        self.rolled = 0.  # part of a row still to scroll
        self.playlist = None  # the one being shown, or None for the songs with a look
        self.opened = set()  # folders

    def pool(self):
        """What Automix picks from: the open playlist, or every song with a look."""
        return self.playlist.songs if self.playlist else self.looks

    # --- The list ---
    def songs(self):
        if self.search.strip():
            return self.mix.library.search(self.search, 200)
        return self.playlist.songs if self.playlist else self.looks

    def side(self) -> list:
        """The lines beside the songs: ``None`` for the songs with a look, then the playlists."""
        every = self.mix.library.playlists
        asked = self.search.lower().split()
        named = [p for p in every if not p.is_folder and all(part in p.name.lower() for part in asked)] if asked else []
        return [None, *(named or [p for p in every if self.opened.issuperset(p.folders)])]

    def pick_side(self, line: int) -> None:
        chosen = self.side()[line]
        if chosen is not None and chosen.is_folder:
            self.opened ^= {chosen.id}
        else:
            self.playlist = chosen
            self.type("")
            self.typing = False

    def type(self, text: str) -> None:
        self.search, self.pick, self.browser.top = text, None, 0

    def load(self, song, deck: int | None = None) -> None:
        if deck is None:
            deck = self.mix.spare_deck() if self.load_to is None else self.load_to
        self.mix.load(deck, song)
        self.load_to, self.typing = None, False

    def step(self, by: int) -> None:
        songs = self.songs()
        if songs:
            self.pick = (0 if by > 0 else len(songs) - 1) if self.pick is None else (self.pick + by) % len(songs)
            self.browser.show(self.pick, len(songs))

    def load_picked(self) -> None:
        songs = self.songs()
        if songs and (self.pick is not None or self.search.strip()):
            self.load(songs[self.pick or 0])

    # --- Drawing ---
    def on_render(self, time: float, frame_time: float) -> None:
        spare = self.next_frame - monotonic()  # a hidden window isn't held to the screen's rate
        if spare > 0:
            sleep(spare)
        self.next_frame = monotonic() + 1 / 60
        if self.mute or self.mix.error:  # no sound card to keep time
            self.owed += min(.25, frame_time) * self.mix.sr / 512
            while self.owed >= 1:
                self.owed -= 1
                self.mix.render(np.empty((512, 2), "f4"))
        wanted, self.panel.wants = self.panel.wants, None
        if wanted is not None:  # a deck's Load button
            songs = self.songs()
            if self.pick is not None and self.pick < len(songs):
                self.load(songs[self.pick], wanted)
            else:
                self.load_to, self.typing = wanted, True
        self.panel.target = self.deck_at(*self.mouse) if self.held else None
        self.wnd.use()
        self.ctx.clear(.02, .03, .05)
        w, h = self.wnd.buffer_size
        self.panel.render(time, w, h)
        self.draw_list(w, h)
        if self.held:
            x, y = self.pixels(*self.mouse)
            self.held_hud.render(w, h, at=(x + 12, y + 8))

    def draw_list(self, w: int, h: int) -> None:
        panel_top = self.panel.hud._placement(w, h, MARGIN, True)[1]
        size = w - 2 * MARGIN, int(panel_top) - 2 * MARGIN
        if min(size) < 60:
            return
        songs = self.songs()
        hint = f"Loading on deck {'AB'[self.load_to]}: type, then Enter" if self.load_to is not None else KEYS if self.typing else HINT
        note = f"No sound: {self.mix.error}" if self.mix.error and not self.mute else ""
        decks = tuple(d.song.id if d.song else None for d in self.mix.decks)
        side = self.side()
        showing = (size, self.search, self.typing, self.pick, self.hover, self.browser.top, hint, note, decks,
                   self.browser.side_top, self.playlist and self.playlist.id, frozenset(self.opened))
        if showing != self.shown:
            self.list_hud.set_image(self.browser.image(
                *size, typed=self.search, typing=self.typing, songs=songs, picked=self.pick, hover=self.hover, stars=self.stars,
                decks=decks, hint=hint, note=note,
                side=[("Songs with their own look", 0, (len(self.looks), len(self.looks)), None) if p is None else
                      (p.name, len(p.folders), (self.have.get(p.id, 0), len(p.songs)), p.id in self.opened if p.is_folder else None) for p in side],
                source=None if self.search.strip() else next(
                    (i for i, p in enumerate(side) if (p and p.id) == (self.playlist and self.playlist.id)), None)))
            self.shown = showing
        self.list_hud.render(w, h, margin=MARGIN)

    # --- Keys ---
    def on_key_event(self, key, action, modifiers) -> None:
        keys, mix = self.wnd.keys, self.mix
        self.shift = bool(getattr(modifiers, "shift", False))
        if action == keys.ACTION_RELEASE and key == keys.L:
            self.skip = False
        held = action not in (keys.ACTION_PRESS, keys.ACTION_RELEASE) and key in (keys.UP, keys.DOWN, keys.BACKSPACE)
        if action != keys.ACTION_PRESS and not held:
            return
        if key == keys.ESCAPE:
            self.typing, self.load_to, self.held, self.pressed = False, None, None, None
        elif key in (keys.UP, keys.DOWN):
            self.step(1 if key == keys.DOWN else -1)
        elif key == keys.ENTER:
            self.load_picked()
        elif self.typing:
            if key == keys.BACKSPACE:
                self.type(self.search[:-1])
        elif key == keys.L:
            self.type("")
            self.typing = self.skip = True
        elif key in (keys.NUMBER_1, keys.NUMBER_2):
            mix.control(int(key == keys.NUMBER_2), "play")
        elif key == keys.SPACE:
            mix.control(mix.selected, "play")
        elif key == keys.Y:
            mix.control(mix.selected, "sync")
        elif key == keys.A:
            self.mix.auto.toggle()
        elif key == keys.K:
            mix.control(mix.selected, "key")
        elif key in (keys.LEFT, keys.RIGHT):
            mix.control(mix.selected, "jump", (4 if key == keys.RIGHT else -4) * (4 if self.shift else 1))

    def on_unicode_char_entered(self, char: str) -> None:
        if not self.typing:
            return
        if self.skip:
            self.skip = False
            if char.lower() == "l":
                return
        if char.isprintable() and len(self.search) < 40:
            self.type(self.search + char)

    # --- Mouse ---
    def pixels(self, x, y):
        return x * self.wnd.buffer_size[0] / self.wnd.size[0], y * self.wnd.buffer_size[1] / self.wnd.size[1]

    def deck_at(self, x, y) -> int | None:
        point = self.panel.hud.image_point(x, y, self.wnd.size, self.wnd.buffer_size, bottom=True)
        return int(point[0] > 750) if point else None

    def row_at(self, x, y):
        point = self.list_hud.image_point(x, y, self.wnd.size, self.wnd.buffer_size, margin=MARGIN)
        return self.browser.hit(*point, len(self.songs()), len(self.side())) if point else None

    def on_mouse_position_event(self, x, y, dx, dy) -> None:
        self.mouse = x, y
        row = self.row_at(x, y)
        self.hover = row if isinstance(row, int) else None

    def on_mouse_press_event(self, x, y, button) -> None:
        if button != self.left:
            return
        self.mouse = x, y
        row = self.row_at(x, y)
        if row in ("search", "clear"):
            self.typing = True
            if row == "clear":
                self.type("")
        elif isinstance(row, tuple):
            self.pick_side(row[1])
        elif row is not None:
            song, now = self.songs()[row], monotonic()
            self.pick = row
            if self.clicked[0] is song and now - self.clicked[1] < .4:
                self.clicked = (None, 0.)
                self.load(song)
            else:
                self.clicked = song, now
                self.pressed = song, x, y
        else:
            self.typing = False
            point = self.panel.hud.image_point(x, y, self.wnd.size, self.wnd.buffer_size, bottom=True)
            if point:
                self.panel.press(*point, shift=self.shift)

    def on_mouse_drag_event(self, x, y, dx, dy) -> None:
        self.mouse = x, y
        if self.pressed and not self.held and abs(x - self.pressed[1]) + abs(y - self.pressed[2]) > 6:
            self.held = self.pressed[0]
            self.clicked = (None, 0.)
            self.held_hud.set_text([self.held.title[:48]])
        if self.panel.drag:  # it may leave the panel while held
            self.panel.move(self.panel.hud.image_x(x, self.wnd.size, self.wnd.buffer_size))

    def on_mouse_release_event(self, x, y, button) -> None:
        if button != self.left:
            return
        held, self.held, self.pressed = self.held, None, None
        if held is not None and (deck := self.deck_at(x, y)) is not None:
            self.load(held, deck)
        self.panel.release()

    def on_mouse_scroll_event(self, x_offset: float, y_offset: float) -> None:
        self.rolled -= y_offset * 2  # a trackpad sends many small moves
        rows = int(self.rolled)
        self.rolled -= rows
        point = self.list_hud.image_point(*self.mouse, self.wnd.size, self.wnd.buffer_size, margin=MARGIN)
        if point and self.browser.on_side(*point):
            self.browser.scroll_side(rows, len(self.side()))
        else:
            self.browser.scroll(rows, len(self.songs()))
        self.hover = None

    def on_close(self) -> None:
        self.mix.close()
        if self.sender is not None:
            self.sender.close()


def songs_with_looks(library, programs) -> tuple[list, frozenset]:
    """The best copy in the library of each song with a program of its own, and the ids of every copy."""
    from .songmatch import plain, typed

    wanted = {i: set(typed(plain(p.title, p.artist))) for i, p in enumerate(programs.programs)}
    by_word = {}
    for i, names in wanted.items():
        if names:  # the longest word is the rarest, near enough
            by_word.setdefault(max(names, key=len), []).append(i)
    found, copies = {}, set()
    for song in library.songs:
        if not song.bpm or (song.seconds or 0) < 60:
            continue
        names = set(song.words.split())
        for i in {i for word in names & by_word.keys() for i in by_word[word]}:
            if wanted[i] <= names:
                score = programs.score(i, song.title, song.artist, song.bpm, song.seconds)
                if score >= programs.enough:
                    copies.add(song.id)
                    if score > found.get(i, (0,))[0]:
                        found[i] = score, song
    songs = {song.id: song for _, song in found.values()}
    return sorted(songs.values(), key=lambda s: (not s.artist, s.artist.lower(), s.title.lower())), frozenset(copies)


def main(argv: list[str] | None = None) -> int:
    from .rekordbox import Library
    from .songmatch import SongPrograms

    parser = argparse.ArgumentParser(prog="simple-cdj", description="Two simple CDJs for Cube Dance, playing from your rekordbox library.")
    parser.add_argument("--mute", action="store_true", help="Play no sound here. Cube Dance still gets it.")
    parser.add_argument("--automix", nargs="?", const="", metavar="PLAYLIST",
                        help="Start mixing by itself, from this playlist or from every song with a look.")
    parser.add_argument("--network", nargs="?", const="", default=None, metavar="ADDRESS",
                        help="Be real players on the network, for a Cube Dance on another computer. ADDRESS is this computer's own, "
                             "if it's on several networks. Not with real players there: the numbers would clash.")
    parser.add_argument("--usb", nargs="?", const="", metavar="DRIVE",
                        help="Play from the USB stick or SD card you made for CDJs, instead of this computer's library. "
                             "DRIVE is where it is, such as D:, if there's more than one.")
    ns, extra = parser.parse_known_args(argv)
    try:
        network = "" if ns.network is None else ns.network or way_to()[1]
    except ValueError as exc:
        parser.error(f"--network: {exc}")
    sys.setswitchinterval(.0005)  # so the sound never waits long for the window
    try:
        if ns.usb is None:
            library = Library.open()
        else:
            from . import rekordbox_usb

            root = Path(ns.usb.rstrip("/\\") + "/") if ns.usb else rekordbox_usb.find()
            if root is None:
                parser.error("No USB with a rekordbox export is plugged in")
            library = rekordbox_usb.open_usb(root)
        mix = CdjMix(library)
    except RuntimeError as exc:
        parser.error(str(exc))
    if ns.automix is not None:
        named = [p for p in mix.library.playlists if not p.is_folder and p.name.lower() == ns.automix.lower()]
        if ns.automix and not named:
            parser.error(f"There's no playlist called {ns.automix!r}")
        CdjWindow.automix = max(named, key=lambda p: len(p.songs)) if named else False
    folder = Path(__file__).resolve().parents[1] / "songs"
    looks, copies = songs_with_looks(mix.library, SongPrograms(folder if folder.is_dir() else None))
    print(f"{len(mix.library.songs)} songs in your rekordbox library{"" if ns.usb is None else f" on {root}"}, {len(looks)} with a look of their own.")
    try:
        sender = CdjSender(mix, network=network)
    except OSError as exc:
        parser.error(f"Couldn't start the decks ({exc}). Is another Simple CDJ open" + (", or rekordbox?" if network else "?"))
    if network:
        print(f"On the network as players 1 and 2, at {network}. On the other computer: cube-dance --cdj {network}")
    CdjWindow.mix, CdjWindow.sender, CdjWindow.mute, CdjWindow.looks, CdjWindow.stars = mix, sender, ns.mute, tuple(looks), copies
    CdjWindow.have = {p.id: sum(s.id in copies for s in p.songs) for p in mix.library.playlists}
    if not any(a in ("-wnd", "--window") for a in extra):
        extra += ["--window", "glfw"]
    with screen_on():
        mglw.run_window_config(CdjWindow, args=extra)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
