"""The song list at the top of the Simple CDJ window."""

from functools import lru_cache

from PIL import Image, ImageDraw

from .hud import _load_font
from .mixer import COLOURS, DIM, INK

ACCENT = "#ffda91"
HEAD, NAMES, ROW = 46, 26, 28  # heights at the design width of 1500
# Heading, left edge, width
COLUMNS = (("", 14, 44), ("Title", 62, 560), ("Artist", 640, 340), ("Genre", 996, 180), ("BPM", 1192, 60), ("Key", 1266, 56),
           ("Time", 1336, 60), ("", 1412, 70))


def clock(seconds) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02}" if seconds else ""


class SongBrowser:
    def __init__(self):
        self.scale = 1.
        self.rows = 0  # how many songs fit
        self.top = 0  # the first one shown
        self._fit = None

    def scroll(self, by: int, count: int) -> None:
        self.top = max(0, min(self.top + by, count - self.rows))

    def show(self, i: int, count: int) -> None:
        """Bring song ``i`` into view."""
        self.top = min(max(self.top, i - self.rows + 1), i)
        self.scroll(0, count)

    def image(self, width, height, *, typed, typing, songs, picked, hover, stars, decks, hint, note):
        k = self.scale = width / 1500
        self.rows = max(0, int((height / k - HEAD - NAMES - 8) // ROW))
        self.scroll(0, len(songs))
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
            text(62, HEAD + NAMES + 16, "Nothing like that", DIM)
        for n, song in enumerate(songs[self.top:self.top + self.rows]):
            i, y = self.top + n, HEAD + NAMES + n * ROW
            if i in (picked, hover):
                p.rectangle((8 * k, y * k, 1484 * k, (y + ROW - 1) * k), fill="#24405c" if i == picked else "#141d2c")
            on = [d for d, id in enumerate(decks) if id == song.id]
            cells = ("", song.title, song.artist, song.genre, f"{song.bpm:.0f}" if song.bpm else "-", song.key, clock(song.seconds),
                     song.path.suffix[1:])
            for (_, x, room), cell in zip(COLUMNS, cells):
                text(x, y + ROW / 2, cell, INK if x == 62 else DIM, room)
            if on:
                text(14, y + ROW / 2, "AB"[on[0]], COLOURS[on[0]])
            if song.id in stars:
                text(36, y + ROW / 2, "*", ACCENT)
        if len(songs) > self.rows > 0:  # where we are in the list
            top, tall = HEAD + NAMES, self.rows * ROW
            size = max(24, tall * self.rows / len(songs))
            at = top + (tall - size) * self.top / (len(songs) - self.rows)
            p.rounded_rectangle((1489 * k, at * k, 1495 * k, (at + size) * k), 3 * k, fill="#4a5a6c")
        return img

    def hit(self, x, y, count: int):
        """``"search"``, ``"clear"``, the number of the song there, or ``None``."""
        x, y = x / self.scale, y / self.scale
        if y < HEAD:
            return "clear" if 588 <= x <= 620 else "search" if x < 588 else None
        i = self.top + int((y - HEAD - NAMES) // ROW)
        return i if y >= HEAD + NAMES and self.top <= i < min(count, self.top + self.rows) else None
