"""The playlists and song list at the top of the Simple CDJ window."""

from functools import lru_cache

from PIL import Image, ImageDraw

from .hud import _load_font
from .mixer import COLOURS, DIM, INK

ACCENT = "#ffda91"
HEAD, NAMES, ROW = 46, 26, 28  # heights at the design width of 1500
# Heading, left edge, width
COLUMNS = (("", 312, 44), ("Title", 360, 446), ("Artist", 822, 256), ("Genre", 1094, 128), ("BPM", 1236, 48), ("Key", 1296, 50),
           ("Time", 1358, 56), ("", 1424, 60))
SIDE = 290  # the playlists' width


def clock(seconds) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02}" if seconds else ""


class SongBrowser:
    def __init__(self):
        self.scale = 1.
        self.rows = 0  # how many songs fit
        self.top = 0  # the first one shown
        self.side_rows = 0
        self.side_top = 0
        self._fit = None

    def scroll(self, by: int, count: int) -> None:
        self.top = max(0, min(self.top + by, count - self.rows))

    def scroll_side(self, by: int, count: int) -> None:
        self.side_top = max(0, min(self.side_top + by, count - self.side_rows))

    def show(self, i: int, count: int) -> None:
        """Bring song ``i`` into view."""
        self.top = min(max(self.top, i - self.rows + 1), i)
        self.scroll(0, count)

    def image(self, width, height, *, typed, typing, songs, picked, hover, stars, decks, hint, note,
              side=(), source=None):
        """``side`` has ``(name, depth, (songs with a look, songs), open)`` for each playlist: open is None unless it's a folder."""
        k = self.scale = width / 1500
        self.rows = max(0, int((height / k - HEAD - NAMES - 8) // ROW))
        self.side_rows = max(0, int((height / k - HEAD - 8) // ROW))
        self.scroll(0, len(songs))
        self.scroll_side(0, len(side))
        if self._fit is None or self._fit[0] != k:
            font = _load_font(max(8, round(18 * k)))

            @lru_cache(4096)
            def fit(text, room):
                while text and font.getlength(text) > room:
                    text = text[:-2].rstrip() + "…" if len(text) > 2 else ""
                return text

            self._fit = k, font, fit
        _, font, fit = self._fit
        img = Image.new("RGBA", (max(1, width), max(1, height)), (9, 14, 24, 246))
        p = ImageDraw.Draw(img)

        def text(x, y, words, colour, room=9999, anchor="lm"):
            p.text((x * k, y * k), fit(words, room * k), font=font, fill=colour, anchor=anchor)

        p.rounded_rectangle((14 * k, 7 * k, 620 * k, 41 * k), 7 * k, fill="#050811", outline=ACCENT if typing else "#37404a")
        text(26, 25, f"{typed}|" if typing else typed or "Search: click here or press L", INK if typed or typing else DIM, 550)
        if typed:
            text(604, 25, "x", DIM, anchor="mm")
        text(640, 25, note or hint, "#ff8a70" if note else DIM, 846)
        for name, x, room in COLUMNS:
            text(x, HEAD + 12, name, DIM, room)
        if not songs:
            text(360, HEAD + NAMES + 16, "Nothing like that" if typed else "No songs in here", DIM)
        for n, song in enumerate(songs[self.top:self.top + self.rows]):
            i, y = self.top + n, HEAD + NAMES + n * ROW
            if i in (picked, hover):
                p.rectangle((306 * k, y * k, 1484 * k, (y + ROW - 1) * k), fill="#24405c" if i == picked else "#141d2c")
            on = [d for d, id in enumerate(decks) if id == song.id]
            cells = ("", song.title, song.artist, song.genre, f"{song.bpm:.0f}" if song.bpm else "-", song.key, clock(song.seconds),
                     song.path.suffix[1:])
            for (_, x, room), cell in zip(COLUMNS, cells):
                text(x, y + ROW / 2, cell, INK if x == 360 else DIM, room)
            if on:
                text(312, y + ROW / 2, "AB"[on[0]], COLOURS[on[0]])
            if song.id in stars:
                text(336, y + ROW / 2, "*", ACCENT)
        for n, (name, depth, count, is_open) in enumerate(side[self.side_top:self.side_top + self.side_rows]):
            y, x = HEAD + n * ROW, 20 + 16 * min(depth, 5)
            here = self.side_top + n == source
            if here:
                p.rectangle((8 * k, y * k, SIDE * k, (y + ROW - 1) * k), fill="#24405c")
            if is_open is not None:
                text(x, y + ROW / 2, "v" if is_open else ">", ACCENT)
            text(x + 18, y + ROW / 2, name, INK if here or is_open is not None else "#c6d1dd", (190 if is_open is None and 0 < count[0] < count[1] else 226) - x)
            if is_open is None:  # how many have a look of their own. Green once they all do.
                have, all_ = count
                words = f"{have}/{all_}" if 0 < have < all_ else str(all_)
                text(SIDE - 10, y + ROW / 2, words, "#64edca" if have == all_ > 0 else ACCENT if have else DIM, anchor="rm")
        p.line((299 * k, HEAD * k, 299 * k, height), fill="#1d2938", width=max(1, round(k)))
        for x, top, rows, first, count in ((1489, HEAD + NAMES, self.rows, self.top, len(songs)),
                                           (291, HEAD, self.side_rows, self.side_top, len(side))):
            if count > rows > 0:  # where we are in the list
                tall = rows * ROW
                size = max(24, tall * rows / count)
                at = top + (tall - size) * first / (count - rows)
                p.rounded_rectangle((x * k, at * k, (x + 6) * k, (at + size) * k), 3 * k, fill="#4a5a6c")
        return img

    def on_side(self, x, y) -> bool:
        return x / self.scale < 299 and y / self.scale >= HEAD

    def hit(self, x, y, count: int, side: int = 0):
        """``"search"``, ``"clear"``, the number of the song there, ``("side", line)`` or ``None``."""
        x, y = x / self.scale, y / self.scale
        if y < HEAD:
            return "clear" if 588 <= x <= 620 else "search" if x < 588 else None
        if x < 299:
            i = self.side_top + int((y - HEAD) // ROW)
            return ("side", i) if i < min(side, self.side_top + self.side_rows) else None
        i = self.top + int((y - HEAD - NAMES) // ROW)
        return i if y >= HEAD + NAMES and self.top <= i < min(count, self.top + self.rows) else None
